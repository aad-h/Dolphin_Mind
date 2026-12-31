"""run_agent_eval: system comparison with a rule-based fake reader (no GPU, no network, no downloads)."""

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

pytest.importorskip("faiss")

from dolphinmind.agent import LLMError, OpenAICompatLLM, ScriptedLLM  # noqa: E402
from dolphinmind.agent.multi import PLANNER_PROMPT, VERIFIER_PROMPT  # noqa: E402
from dolphinmind.agent.tools import Document, Toolbox  # noqa: E402
from dolphinmind.eval import EvalConfig, EvalItem, generate, run_eval, save_jsonl, write_csv  # noqa: E402
from dolphinmind.eval.runner import (ANSWER_SYSTEM, CSV_FIELDS, DocIndex, MeteredLLM,  # noqa: E402
                                     estimate_tokens, format_comparison, load_datasets, main, paired_values)
from dolphinmind.evaluation import make_haystack  # noqa: E402
from dolphinmind.rerank import RERANK_SYSTEM, LLMReranker  # noqa: E402
from dolphinmind.retrieval import HashingEmbedder, SemanticRetriever, fixed_chunks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_CHUNK = re.compile(r"\[chunk (\d+)\] (.*?)(?=\n\n\[chunk \d+\] |\Z)", re.DOTALL)


def _squash(s):
    return " ".join(s.split())


class ReaderLLM:
    """An honest fake model: answers only when every gold evidence sentence is in what it was shown.

    Single-pass prompts: answer gold iff all evidence is in the context, else "not found".
    ReAct prompts: grep for each evidence sentence's opening words, then answer citing the
    chunks that contain the evidence (or "not found" if it never saw it all).
    """

    def __init__(self, items):
        self.by_q = {it.question: it for it in items}
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        question = re.search(r"Question: (.*?)(?:\n|$)", messages[1]["content"]).group(1)
        item = self.by_q[question]
        evidence = [_squash(e) for e in item.evidence]
        if messages[0]["content"] == ANSWER_SYSTEM:
            ctx = _squash(messages[1]["content"])
            return item.answer if evidence and all(e in ctx for e in evidence) else "not found"

        seen = {}
        for m in messages[2:]:
            if m["role"] == "user" and m["content"].startswith("Observation:"):
                for cid, text in _CHUNK.findall(m["content"]):
                    seen[int(cid)] = _squash(text)
        have = [e for e in evidence if any(e in t for t in seen.values())]
        tool_calls = sum(1 for m in messages if m["role"] == "assistant")
        if evidence and len(have) == len(evidence):
            cites = sorted(c for c, t in seen.items() if any(e in t for e in evidence))
            return json.dumps({"thought": "done", "answer": item.answer, "citations": cites})
        if tool_calls < len(evidence):
            pattern = re.escape(" ".join(item.evidence[tool_calls].split()[:4]))
            return json.dumps({"thought": "search", "tool": "grep", "args": {"pattern": pattern, "k": 2}})
        return json.dumps({"thought": "nothing", "answer": "not found", "citations": []})


@pytest.fixture(scope="module")
def bench():
    # facts planted all through a 6k-word doc; truncation sees only the first ~1k words
    return generate(make_haystack(6_000), n_questions=12, seed=3, doc_id="hay")


CFG = EvalConfig(chunk_size=128, overlap=32, top_k=4)


# -- retrieval helpers -------------------------------------------------------------------

def test_fixed_chunks_and_hashing_embedder():
    text = " ".join(f"w{i}" for i in range(10))
    assert fixed_chunks(text, 4) == ["w0 w1 w2 w3", "w4 w5 w6 w7", "w8 w9"]
    assert fixed_chunks("", 4) == []
    with pytest.raises(ValueError):
        fixed_chunks(text, 0)

    emb = HashingEmbedder(dim=64)
    a, b = emb.encode(["The Raven of Tuholm", "raven tuholm"])
    np.testing.assert_allclose(a, b)  # case and stopwords ignored
    assert emb.encode(["x"]).shape == (1, 64) and emb.encode(["x"]).dtype == np.float32


def test_search_returns_scored_ids_best_first():
    chunks = ["apples and pears", "the tuholm raven", "raven raven tuholm mill", "nothing here"]
    r = SemanticRetriever(embedding_model=HashingEmbedder()).build(chunks)
    hits = r.search("raven of tuholm", top_k=2)
    assert {i for i, _ in hits} == {1, 2}
    assert hits[0][1] >= hits[1][1]
    assert r.retrieve("raven of tuholm", top_k=2) == [chunks[1], chunks[2]]  # document order
    assert len(r.search("q", top_k=99)) == 4


def test_toolbox_reuses_built_index_and_resets():
    doc = Document("Ann was born in Tuholm. Bob sells salt. " * 50, chunk_size=20, overlap=5)
    r = SemanticRetriever(embedding_model=HashingEmbedder()).build(doc.chunks)
    index = r.index
    tb = Toolbox(doc, r)
    assert r.index is index  # not rebuilt
    assert "[chunk" in tb.search_doc("Tuholm", k=2) and tb.seen
    tb.reset()
    assert not tb.seen


# -- metering ----------------------------------------------------------------------------

def test_metered_llm_estimates_or_uses_backend_usage():
    m = MeteredLLM(ScriptedLLM(["abcdefgh"]))
    assert m.estimated
    m.chat([{"role": "user", "content": "x" * 40}])
    assert m.snapshot() == (10, 2) and m.calls == 1
    assert estimate_tokens("") == 0

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}],
                                          "usage": {"prompt_tokens": 7, "completion_tokens": 3}})

    api = OpenAICompatLLM(model="m", api_key="", transport=httpx.MockTransport(handler))
    api.usage.prompt_tokens = 100  # earlier, unrelated usage must not be counted
    m = MeteredLLM(api)
    assert not m.estimated
    m.chat([{"role": "user", "content": "hello"}])
    m.chat([{"role": "user", "content": "hello"}])
    assert m.snapshot() == (14, 6) and not m.estimated and m.estimated_calls == 0


def test_metered_llm_flags_estimates_per_call():
    """A backend with ``chat_with_usage`` whose server omits usage is estimated, and flagged as such."""
    replies = [{"usage": {"prompt_tokens": 7, "completion_tokens": 3}}, {}]

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "abcd"}}], **replies.pop(0)})

    m = MeteredLLM(OpenAICompatLLM(model="m", api_key="", transport=httpx.MockTransport(handler)))
    assert not m.estimated  # nothing called yet, and the backend can report usage
    m.chat([{"role": "user", "content": "hello"}])
    assert not m.estimated
    m.chat([{"role": "user", "content": "x" * 40}])
    assert m.estimated and m.estimated_calls == 1 and m.calls == 2 and m.snapshot() == (17, 4)

    outer = MeteredLLM(ScriptedLLM(["abcd"]))
    inner = MeteredLLM(outer)  # metering a metered backend keeps the estimate flag
    inner.chat([{"role": "user", "content": "x" * 8}])
    assert inner.estimated and outer.estimated and inner.snapshot() == outer.snapshot() == (2, 1)


# -- the comparison ----------------------------------------------------------------------

def test_run_eval_compares_all_systems(bench):
    llm = ReaderLLM(bench.items)
    run = run_eval(bench.items, {"hay": bench.text}, llm, cfg=CFG, embedder=HashingEmbedder())
    assert run.systems == ["truncation", "rag", "dolphinmind", "react"]
    assert len(run.rows) == 4 * len(bench.items) and run.tokens_estimated

    def acc(system):
        return np.mean([s.fuzzy for s in run.scores(system)])

    # every reader is honest, so unanswerable questions are always right
    for s in run.scores():
        if s.type == "unanswerable":
            assert s.fuzzy and s.evidence_recall is None
    # truncation only sees the first 512 words: it misses facts planted deeper
    assert acc("truncation") < acc("dolphinmind")
    assert acc("react") == 1.0  # grep finds every planted fact
    react = run.scores("react")
    assert all(s.evidence_recall == 1.0 for s in react if s.type != "unanswerable")
    assert any(s.tool_calls >= 2 for s in react if s.type == "multi_hop")
    single = [s for s in run.scores() if s.system != "react"]
    assert all(s.tool_calls == 0 and s.prompt_tokens > 0 for s in single)
    # a correct single-pass answer needs the evidence in the context; only plain RAG can
    # get it split across two retrieved windows (sentence-blind chunking), so recall < 1 there
    for s in single:
        if s.type != "unanswerable" and s.fuzzy:
            assert s.evidence_recall == 1.0 or (s.system == "rag" and s.evidence_recall > 0)
    assert all(s.citations == [0] for s in run.scores("truncation"))


def test_run_eval_validation(bench):
    llm = ReaderLLM(bench.items)
    with pytest.raises(ValueError, match="unknown system"):
        run_eval(bench.items, {"hay": bench.text}, llm, ["nope"])
    with pytest.raises(ValueError, match="need an embedder"):
        run_eval(bench.items, {"hay": bench.text}, llm, ["rag"])
    with pytest.raises(ValueError, match="no document text"):
        run_eval(bench.items, {}, llm, ["truncation"])
    with pytest.raises(ValueError):
        EvalConfig(chunk_size=64, overlap=64)
    # react without an embedder searches with BM25
    assert DocIndex(bench.text, CFG).toolbox().retriever.name == "bm25"
    run = run_eval(bench.items[:2], {"hay": bench.text}, llm, ["react"], CFG)
    assert len(run.rows) == 2


def test_run_eval_retrieval_variants(bench):
    docs, llm = {"hay": bench.text}, ReaderLLM(bench.items)
    run = run_eval(bench.items, docs, llm, ["hybrid", "bm25", "truncation"], CFG, embedder=HashingEmbedder())
    assert run.systems == ["truncation", "bm25", "hybrid"]  # canonical order
    acc = {s: np.mean([x.fuzzy for x in run.scores(s)]) for s in run.systems}
    assert acc["bm25"] > acc["truncation"] and acc["hybrid"] > acc["truncation"]
    for s in run.scores("bm25") + run.scores("hybrid"):
        assert len(s.citations) <= CFG.top_k and s.citations == sorted(s.citations)  # document order
        assert not s.fuzzy or s.type == "unanswerable" or s.evidence_recall == 1.0

    # bm25 needs no embedder; hybrid does
    assert len(run_eval(bench.items[:2], docs, llm, ["bm25"], CFG).rows) == 2
    with pytest.raises(ValueError, match="hybrid need an embedder"):
        run_eval(bench.items, docs, llm, ["bm25", "hybrid"], CFG)


def test_doc_index_hybrid_shares_single_retriever_indexes(bench):
    idx = DocIndex(bench.text, CFG, HashingEmbedder())
    semantic, bm25 = idx.semantic, idx.bm25
    faiss_index = semantic.index
    assert idx.hybrid is idx.hybrid and idx.hybrid.retrievers == [semantic, bm25]
    assert semantic.index is faiss_index  # not embedded twice


class MultiReaderLLM(ReaderLLM):
    """ReaderLLM plus the multi-agent roles: a one-step planner and an honest verifier."""

    def chat(self, messages):
        system = messages[0]["content"]
        if system == PLANNER_PROMPT.format(max_sub=4):
            self.calls += 1
            return json.dumps({"sub_questions": [messages[1]["content"].removeprefix("Question: ")]})
        if system == VERIFIER_PROMPT:
            self.calls += 1
            question = re.search(r"Question: (.*?)\n", messages[1]["content"]).group(1)
            excerpts = _squash(messages[1]["content"])
            ok = all(_squash(e) in excerpts for e in self.by_q[question].evidence)
            return json.dumps({"supported": ok, "reason": "evidence present" if ok else "missing"})
        return super().chat(messages)


def test_run_eval_multi_agent_system(bench):
    run = run_eval(bench.items, {"hay": bench.text}, MultiReaderLLM(bench.items), ["react", "multi"], CFG,
                   embedder=HashingEmbedder())
    assert run.systems == ["react", "multi"]
    multi = run.scores("multi")
    assert len(multi) == len(bench.items) and all(s.fuzzy for s in multi)
    assert all(s.evidence_recall == 1.0 for s in multi if s.type != "unanswerable")
    # planner + verifier calls cost tokens on top of the worker's
    react = {s.id: s for s in run.scores("react")}
    answerable = [s for s in multi if s.type != "unanswerable"]
    assert all(s.prompt_tokens > react[s.id].prompt_tokens for s in answerable)
    assert format_comparison(run, n_boot=50).count("| multi |") >= 1


class _Flaky:
    def __init__(self, fail_times):
        self.fail_times = fail_times

    def chat(self, messages):
        if self.fail_times:
            self.fail_times -= 1
            raise LLMError("HTTP 503")
        return "not found"


def test_backend_errors_count_as_wrong_then_abort(bench):
    items = [it for it in bench.items if it.type == "unanswerable"][:2]
    run = run_eval(items, {"hay": bench.text}, _Flaky(1), ["truncation"], CFG)
    first, second = run.scores()
    assert first.prediction == "[error]" and not first.fuzzy  # an error is not an abstention
    assert second.fuzzy and run.rows[0].error == "HTTP 503" and not run.rows[1].error
    with pytest.raises(LLMError, match="aborting after 2"):
        run_eval(items, {"hay": bench.text}, _Flaky(9), ["truncation"], EvalConfig(max_errors=1))


def test_backend_error_at_the_step_limit_is_not_scored_as_a_correct_abstention(bench):
    class DiesOnFinalAnswer:
        def chat(self, messages):
            if messages[-1]["content"].startswith("Tool budget used up"):
                raise LLMError("HTTP 503")
            return json.dumps({"tool": "grep", "args": {"pattern": "the"}})

    item = next(it for it in bench.items if it.type == "unanswerable")
    run = run_eval([item], {"hay": bench.text}, DiesOnFinalAnswer(), ["react"], EvalConfig(max_steps=1))
    assert run.rows[0].error == "HTTP 503" and not run.rows[0].score.fuzzy


def test_rows_record_what_the_model_was_shown(bench, tmp_path):
    class ReadsButGivesUp:
        """Finds the evidence, then cites a chunk it never saw and gets the answer wrong."""

        def __init__(self, item):
            self.item = item

        def chat(self, messages):
            if messages[0]["content"] == ANSWER_SYSTEM:
                return "wrong"
            if len(messages) == 2:
                return json.dumps({"tool": "grep", "args": {"pattern": re.escape(self.item.evidence[0])}})
            return json.dumps({"answer": "wrong", "citations": [99999]})

    item = next(it for it in bench.items if it.type == "single_hop")
    run = run_eval([item], {"hay": bench.text}, ReadsButGivesUp(item), ["truncation", "bm25", "react"], CFG)
    by = {s.system: s for s in run.scores()}
    assert by["react"].seen_recall == 1.0 and by["react"].evidence_recall == 0.0  # read it, didn't cite it
    assert by["react"].dropped_citations == [99999] and by["react"].stopped == "answered"
    for name in ("truncation", "bm25"):  # single-pass: shown == cited
        assert by[name].seen_recall == by[name].evidence_recall and by[name].stopped == ""

    write_csv(run, tmp_path / "e.csv")
    row = list(csv.DictReader((tmp_path / "e.csv").open()))[-1]
    assert (row["seen_recall"], row["dropped_citations"], row["stopped"]) == ("1.0", "99999", "answered")

    failed = run_eval([item], {"hay": bench.text}, _Flaky(1), ["truncation"], CFG)
    assert failed.rows[0].score.seen_recall is None


def test_shown_text_is_truncated_like_the_observation():
    tb = Toolbox(Document("alpha beta gamma delta."), max_chars=10)
    assert tb.shown() == []
    tb.read_section(0)
    assert tb.shown() == ["alpha beta"]


def test_csv_and_markdown(bench, tmp_path):
    run = run_eval(bench.items, {"hay": bench.text}, ReaderLLM(bench.items),
                   cfg=EvalConfig(chunk_size=128, overlap=32, top_k=4, prices=(1.0, 2.0)),
                   embedder=HashingEmbedder())
    path = tmp_path / "out" / "eval.csv"
    write_csv(run, path)
    rows = list(csv.DictReader(path.open()))
    assert tuple(rows[0]) == CSV_FIELDS and len(rows) == len(run.rows)
    react = next(r for r in rows if r["system"] == "react" and r["type"] == "multi_hop")
    assert react["citations"] and react["doc_id"] == "hay" and float(react["cost_usd"]) > 0
    unans = next(r for r in rows if r["type"] == "unanswerable")
    assert unans["evidence_recall"] == ""

    md = format_comparison(run, n_boot=200)
    lines = md.splitlines()
    assert lines[0] == ("| system | n | exact | fuzzy | evidence_recall | tool_calls | total_tokens | "
                        "latency_s | cost_usd |")
    assert [ln.split(" | ")[0] for ln in lines[2:6]] == ["| truncation", "| rag", "| dolphinmind", "| react"]
    assert "| system | single_hop | multi_hop | numeric | unanswerable |" in md
    assert "| react | 100.0 [100.0, 100.0] |" in md
    levels = {r["difficulty"] for r in rows}
    assert levels == {"easy", "medium"}  # default generator mix: single_hop easy, the rest medium
    assert "Fuzzy accuracy (%) by difficulty:" in md and "| system | easy (n) | medium (n) |" in md
    assert "| react | 100.0 [100.0, 100.0] (3) | 100.0 [100.0, 100.0] (9) |" in md
    assert "Token counts are estimated" in md


# -- command line ------------------------------------------------------------------------

@pytest.fixture
def dataset(tmp_path, bench):
    (tmp_path / "hay.txt").write_text(bench.text, encoding="utf-8")
    save_jsonl(bench.items, tmp_path / "hay.jsonl")
    return tmp_path / "hay.jsonl"


def _main(argv, **kw):
    out, err = io.StringIO(), io.StringIO()
    return main(argv, stdout=out, stderr=err, **kw), out.getvalue(), err.getvalue()


def test_cli_end_to_end(dataset, bench, tmp_path):
    out_csv = tmp_path / "res" / "eval.csv"
    code, out, err = _main([str(dataset), "--embedder", "hashing", "--chunk-size", "128", "--overlap", "32",
                            "--top-k", "4", "--out", str(out_csv), "--n-boot", "100"],
                           llm=ReaderLLM(bench.items))
    assert code == 0, err
    assert "| dolphinmind |" in out and "[1/48]" in err
    assert out_csv.exists() and out_csv.with_suffix(".md").read_text().startswith("| system |")

    code, out, err = _main([str(dataset), "--systems", "react", "--types", "numeric", "--limit", "2",
                            "--embedder", "hashing", "--quiet", "--out", str(out_csv)],
                           llm=ReaderLLM(bench.items))
    assert code == 0 and err.count("[") == 0
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 2 and {r["type"] for r in rows} == {"numeric"}


def test_cli_bm25_never_loads_an_embedder(dataset, bench, tmp_path, monkeypatch):
    def boom(name):
        raise AssertionError("embedder loaded")

    monkeypatch.setattr("dolphinmind.eval.runner._build_embedder", boom)
    code, out, err = _main([str(dataset), "--systems", "truncation,bm25", "--quiet", "--n-boot", "50",
                            "--out", str(tmp_path / "b.csv")], llm=ReaderLLM(bench.items))
    assert code == 0, err
    assert "| bm25 |" in out


def test_cli_charts(dataset, bench, tmp_path, monkeypatch):
    out_csv = tmp_path / "res" / "eval.csv"
    argv = [str(dataset), "--systems", "truncation,bm25", "--quiet", "--n-boot", "30", "--out", str(out_csv)]
    code, _, err = _main(argv + ["--charts"], llm=ReaderLLM(bench.items))
    assert code == 0, err
    charts = out_csv.parent / "charts"
    with open(charts / "accuracy_vs_tokens.csv", newline="") as f:
        groups = [r["group"] for r in csv.DictReader(f)]
    assert groups == ["truncation", "bm25"] and f"wrote charts to {charts}" in err
    assert (charts / "accuracy_by_type.png").exists()

    monkeypatch.setattr("dolphinmind.eval.charts.matplotlib_available", lambda: False)
    code, _, err = _main(argv + ["--charts", str(tmp_path / "figs"), "--sig-metric", "latency_s"],
                         llm=ReaderLLM(bench.items))
    assert code == 0 and "matplotlib not installed" in err
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == ["accuracy_by_type.csv", "accuracy_vs_tokens.csv"]
    assert (tmp_path / "figs" / "accuracy_vs_tokens.csv").read_text().startswith("group,n,fuzzy,")  # not latency


def test_cli_doc_override_and_missing_doc(tmp_path, bench):
    items = [EvalItem(**{**it.to_dict(), "doc_id": ""}) for it in bench.items[:2]]
    save_jsonl(items, tmp_path / "qs.jsonl")
    code, _, err = _main([str(tmp_path / "qs.jsonl"), "--systems", "truncation"], llm=ReaderLLM(items))
    assert code == 2 and "qs.txt" in err  # doc_id falls back to the file stem
    (tmp_path / "book.txt").write_text(bench.text)
    code, out, err = _main([str(tmp_path / "qs.jsonl"), "--doc", str(tmp_path / "book.txt"),
                            "--systems", "truncation", "--out", str(tmp_path / "r.csv"), "--quiet"],
                           llm=ReaderLLM(items))
    assert code == 0, err
    loaded, docs = load_datasets([str(tmp_path / "qs.jsonl")], str(tmp_path / "book.txt"))
    assert {it.doc_id for it in loaded} == {"qs"} and docs["qs"] == bench.text


def test_cli_bad_usage(dataset, tmp_path):
    with pytest.raises(SystemExit) as e:
        _main([str(dataset), "--systems", "nope"])
    assert e.value.code == 2
    code, _, err = _main([str(dataset), "--prices", "cheap"], llm=ScriptedLLM([]))
    assert code == 2 and "--prices" in err
    code, _, err = _main([str(dataset), "--types", "numeric", "--limit", "0"], llm=ScriptedLLM([]))
    assert code == 2 and "no questions" in err


def test_cli_backend_failure_exit_code(dataset, tmp_path):
    code, _, err = _main([str(dataset), "--systems", "truncation", "--max-errors", "0", "--quiet",
                          "--out", str(tmp_path / "x.csv")], llm=_Flaky(5))
    assert code == 1 and "aborting" in err and not (tmp_path / "x.csv").exists()


def test_openai_backend_through_cli(dataset, tmp_path, monkeypatch):
    """The real backend class over a mocked transport: tokens come from reported usage."""
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "not found"}}],
                                          "usage": {"prompt_tokens": 50, "completion_tokens": 2}})

    monkeypatch.delenv("DOLPHIN_API_KEY", raising=False)
    llm = OpenAICompatLLM(model="m", transport=httpx.MockTransport(handler))
    code, out, err = _main([str(dataset), "--systems", "truncation,rag", "--embedder", "hashing", "--quiet",
                            "--limit", "3", "--out", str(tmp_path / "o.csv")], llm=llm)
    assert code == 0, err
    rows = list(csv.DictReader((tmp_path / "o.csv").open()))
    assert {r["total_tokens"] for r in rows} == {"52"}
    assert "estimated" not in out


def test_script_help():
    res = subprocess.run([sys.executable, str(ROOT / "run_agent_eval.py"), "--help"],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0 and "--systems" in res.stdout


# -- reranking ---------------------------------------------------------------------------

class _Oracle:
    """Fake reranker that knows the gold evidence: score = evidence sentences in the passage."""

    name = "oracle"

    def __init__(self, items):
        self.by_q, self.calls = {it.question: it for it in items}, 0

    def score(self, query, passages):
        self.calls += 1
        ev = [_squash(e) for e in self.by_q[query].evidence]
        return [float(sum(e in _squash(p) for e in ev)) for p in passages]


class RerankReaderLLM(ReaderLLM):
    """ReaderLLM that also answers LLMReranker prompts: 10 if the passage holds gold evidence, else 0."""

    def __init__(self, items):
        super().__init__(items)
        self.rerank_calls = 0

    def chat(self, messages):
        if messages[0]["content"] == RERANK_SYSTEM:
            self.rerank_calls += 1
            body = messages[1]["content"]
            question = re.search(r"Question: (.*?)\n", body).group(1)
            passage = _squash(body.split("Passage:", 1)[1])
            return "10" if any(_squash(e)[:60] in passage for e in self.by_q[question].evidence) else "0"
        return super().chat(messages)


TIGHT = EvalConfig(chunk_size=64, overlap=16, top_k=1, rerank_depth=50)


def test_run_eval_reranks_every_retrieval_system(bench):
    docs = {"hay": bench.text}
    single = [it for it in bench.items if it.type == "single_hop"]
    plain = run_eval(single, docs, ReaderLLM(single), ["bm25"], TIGHT)
    oracle = _Oracle(single)
    run = run_eval(single, docs, ReaderLLM(single), ["truncation", "rag", "dolphinmind", "bm25", "hybrid", "react"],
                   TIGHT, embedder=HashingEmbedder(), reranker=oracle)
    assert run.rerank == "oracle" and run.rerank_depth == 50 and oracle.calls > 0
    for system in ("dolphinmind", "bm25", "hybrid"):
        assert all(s.fuzzy and s.evidence_recall == 1.0 for s in run.scores(system)), system
    md = format_comparison(run, n_boot=50)
    assert "reranked by oracle from the top 50 candidates" in md
    assert "reranked" not in format_comparison(plain, n_boot=50)


def test_doc_index_reranks_toolbox_and_keeps_plain_rankings(bench):
    idx = DocIndex(bench.text, CFG, None, _Oracle(bench.items))
    assert idx.ranked("bm25") is idx.ranked("bm25") and idx.ranked("bm25").base is idx.bm25
    assert idx.toolbox().retriever is idx.ranked("bm25") and idx.toolbox().retriever.name == "bm25+oracle"
    plain = DocIndex(bench.text, CFG)
    assert plain.ranked("bm25") is plain.bm25
    with pytest.raises(ValueError):
        EvalConfig(rerank_depth=0)


def test_llm_reranker_factory_is_metered(bench):
    docs = {"hay": bench.text}
    items = [it for it in bench.items if it.type == "single_hop"][:3]
    llm = RerankReaderLLM(items)
    run = run_eval(items, docs, llm, ["bm25"], EvalConfig(chunk_size=64, overlap=16, top_k=1, rerank_depth=5),
                   reranker=LLMReranker)
    plain = run_eval(items, docs, ReaderLLM(items), ["bm25"], EvalConfig(chunk_size=64, overlap=16, top_k=1))
    assert run.rerank == "llm" and 0 < llm.rerank_calls <= 5 * len(items)
    for r, p in zip(run.scores(), plain.scores()):
        assert r.prompt_tokens > p.prompt_tokens  # judge calls are counted per question
    assert all(s.fuzzy for s in run.scores())


def test_rerank_skipped_when_nothing_retrieves(bench):
    run = run_eval(bench.items[:2], {"hay": bench.text}, ReaderLLM(bench.items), ["truncation"], CFG,
                   reranker=LLMReranker)
    assert run.rerank == "" and "reranked" not in format_comparison(run, n_boot=20)


def test_cli_rerank_flags(dataset, bench, tmp_path, monkeypatch):
    made = {}

    class FakeCE(_Oracle):
        name = "cross-encoder"

        def __init__(self, model_name):
            super().__init__(bench.items)
            made["model"] = model_name

    monkeypatch.setattr("dolphinmind.eval.runner.CrossEncoderReranker", FakeCE)
    code, out, err = _main([str(dataset), "--systems", "bm25", "--rerank", "cross-encoder", "--rerank-model", "m/x",
                            "--rerank-depth", "7", "--quiet", "--n-boot", "20", "--out", str(tmp_path / "c.csv")],
                           llm=ReaderLLM(bench.items))
    assert code == 0, err
    assert made == {"model": "m/x"} and "reranked by cross-encoder from the top 7" in out

    code, out, err = _main([str(dataset), "--systems", "bm25", "--rerank", "llm", "--limit", "2", "--quiet",
                            "--n-boot", "20", "--out", str(tmp_path / "l.csv")], llm=RerankReaderLLM(bench.items))
    assert code == 0, err
    assert "reranked by llm" in out

    code, _, err = _main([str(dataset), "--rerank-depth", "0"], llm=ScriptedLLM([]))
    assert code == 2 and "rerank_depth" in err
    with pytest.raises(SystemExit):
        _main([str(dataset), "--rerank", "magic"])


def test_reranking_recovers_evidence_buried_under_keyword_distractors():
    # BM25's top chunk repeats the question's words; the answer sits in a lower-ranked chunk
    distractor = "The vault code of the old mill was a vault code puzzle, and every vault code guess failed. "
    filler = "Rain fell on the hills while the miller slept. "
    text = distractor * 2 + filler * 20 + "The code that opens the vault is ZX81. " + filler * 20
    item = EvalItem("q1", "What is the vault code?", "ZX81", "single_hop", ["The code that opens the vault is ZX81."],
                    doc_id="d")
    cfg = EvalConfig(chunk_size=24, overlap=4, top_k=1, rerank_depth=10)
    plain = run_eval([item], {"d": text}, ReaderLLM([item]), ["bm25"], cfg).scores()[0]
    reranked = run_eval([item], {"d": text}, ReaderLLM([item]), ["bm25"], cfg, reranker=_Oracle([item])).scores()[0]
    assert not plain.fuzzy and plain.evidence_recall == 0.0
    assert reranked.fuzzy and reranked.evidence_recall == 1.0


# -- shared indexes and the agents' search retriever ---------------------------------------

class _CountingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def encode(self, texts, **kw):
        self.calls += 1
        return super().encode(texts, **kw)


def test_index_store_shares_retrievers_across_configs(bench):
    store = {}
    a = DocIndex(bench.text, CFG, HashingEmbedder(), store=store)
    b = DocIndex(bench.text, EvalConfig(chunk_size=128, overlap=32, top_k=1, max_steps=2), a.embedder, store=store)
    assert a.doc is b.doc and a.semantic is b.semantic and a.bm25 is b.bm25 and a.hybrid is b.hybrid
    assert a.truncated != b.truncated  # truncation budget still follows each config
    with pytest.raises(ValueError, match="different chunking"):
        DocIndex(bench.text, EvalConfig(chunk_size=64, overlap=16), store=store)


def test_run_eval_index_store_avoids_re_embedding(bench):
    docs, emb, store = {"hay": bench.text}, _CountingEmbedder(), {}
    items = bench.items[:3]
    run_eval(items, docs, ReaderLLM(items), ["dolphinmind"], CFG, embedder=emb, index_store=store)
    built = emb.calls  # chunk embedding + one call per query
    run_eval(items, docs, ReaderLLM(items), ["dolphinmind"], EvalConfig(chunk_size=128, overlap=32, top_k=2),
             embedder=emb, index_store=store)
    assert emb.calls - built == len(items)  # only the queries; chunks were not embedded again
    assert set(store) == {("hay", 128, 32)}


def test_search_retriever_choice(bench):
    docs, items = {"hay": bench.text}, bench.items[:4]
    with pytest.raises(ValueError, match="search_retriever"):
        EvalConfig(search_retriever="tfidf")
    assert DocIndex(bench.text, CFG).search_retriever == "bm25"
    assert DocIndex(bench.text, CFG, HashingEmbedder()).search_retriever == "semantic"
    cfg = EvalConfig(chunk_size=128, overlap=32, top_k=4, search_retriever="hybrid")
    idx = DocIndex(bench.text, cfg, HashingEmbedder())
    assert idx.toolbox().retriever is idx.ranked("hybrid")
    with pytest.raises(ValueError, match="react need an embedder"):
        run_eval(items, docs, ReaderLLM(items), ["react"], cfg)
    run = run_eval(items, docs, ReaderLLM(items), ["react"], cfg, embedder=HashingEmbedder())
    assert run.search_retriever == "hybrid"
    assert "search_doc ranked with hybrid" in format_comparison(run, n_boot=20)
    plain = run_eval(items, docs, ReaderLLM(items), ["truncation"], cfg)
    assert plain.search_retriever == "" and "search_doc" not in format_comparison(plain, n_boot=20)


def test_cli_bm25_search_retriever_skips_embedder(dataset, bench, tmp_path, monkeypatch):
    def boom(name):
        raise AssertionError("embedder loaded")

    monkeypatch.setattr("dolphinmind.eval.runner._build_embedder", boom)
    code, out, err = _main([str(dataset), "--systems", "react", "--search-retriever", "bm25", "--limit", "3",
                            "--quiet", "--n-boot", "20", "--out", str(tmp_path / "s.csv")], llm=ReaderLLM(bench.items))
    assert code == 0, err
    assert "search_doc ranked with bm25" in out


# -- paired significance ---------------------------------------------------------------------

def test_comparison_includes_paired_significance(bench):
    run = run_eval(bench.items, {"hay": bench.text}, ReaderLLM(bench.items),
                   cfg=EvalConfig(chunk_size=128, overlap=32, top_k=4), embedder=HashingEmbedder())
    values = paired_values(run, "fuzzy")
    assert list(values) == run.systems and len(values["react"]) == len(bench.items)
    assert all(key[0] == "hay" for key in values["rag"])

    md = format_comparison(run, n_boot=100)
    assert "Paired significance on fuzzy (%), same questions:" in md
    assert "| a | b | n | mean a | mean b | a - b [95% CI] |" in md and "McNemar" in md
    sig_rows = [ln for ln in md.splitlines() if ln.startswith("| truncation | rag |")
                or ln.startswith("| dolphinmind | react |")]
    assert len(sig_rows) == 2 and f"| {len(bench.items)} |" in sig_rows[0]
    assert md.count("| react |") >= 2  # results table + significance rows

    vs = format_comparison(run, n_boot=100, baseline="truncation", sig_metric="total_tokens")
    assert "Paired significance on total_tokens against truncation" in vs
    assert "| rag | truncation |" in vs and "| react | truncation |" in vs and "| rag | react |" not in vs
    assert "paired bootstrap of the per-question difference" in vs
    with pytest.raises(ValueError, match="unknown metric"):
        format_comparison(run, n_boot=10, sig_metric="vibes")


def test_single_system_has_no_significance_section(bench):
    run = run_eval(bench.items[:4], {"hay": bench.text}, ReaderLLM(bench.items), ["truncation"])
    md = format_comparison(run, n_boot=20)
    assert "Paired significance" not in md and "McNemar" not in md


def test_cli_baseline_and_sig_metric(dataset, bench, tmp_path):
    out_csv = tmp_path / "sig.csv"
    code, out, err = _main([str(dataset), "--systems", "truncation,bm25,react", "--search-retriever", "bm25",
                            "--baseline", "truncation", "--sig-metric", "exact", "--quiet", "--n-boot", "50",
                            "--out", str(out_csv)], llm=ReaderLLM(bench.items))
    assert code == 0, err
    assert "Paired significance on exact (%) against truncation" in out
    assert "| bm25 | truncation |" in out and "| react | truncation |" in out
    assert "against truncation" in out_csv.with_suffix(".md").read_text()
    with pytest.raises(SystemExit) as e:
        _main([str(dataset), "--systems", "rag,react", "--baseline", "truncation"])
    assert e.value.code == 2


def test_difficulty_table_needs_recorded_difficulty(bench):
    plain = [EvalItem(**{**it.to_dict(), "metadata": {}}) for it in bench.items[:4]]
    run = run_eval(plain, {"hay": bench.text}, ReaderLLM(plain), ["truncation", "bm25"], CFG)
    assert all(r.score.difficulty == "" for r in run.rows)
    assert "by difficulty" not in format_comparison(run, n_boot=100)


def test_aggregate_questions_through_the_runner(tmp_path):
    bench = generate(make_haystack(6_000), n_questions=4, types=["aggregate", "single_hop"], seed=2, doc_id="hay",
                     confusers=1)
    run = run_eval(bench.items, {"hay": bench.text}, ReaderLLM(bench.items), ["truncation", "react"], CFG)
    react = run.scores("react")
    # the honest fake reader greps every mention, so the agent finds all of them and is right
    assert all(s.fuzzy and s.evidence_recall == 1.0 for s in react)
    md = format_comparison(run, n_boot=100)
    assert "| system | single_hop | aggregate |" in md and "| system | medium (n) | hard (n) |" in md
