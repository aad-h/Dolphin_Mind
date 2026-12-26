"""CLI tests: scripted and mocked-HTTP backends only (no GPU, no network, no key)."""

import io
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from dolphinmind.agent import OpenAICompatLLM, ScriptedLLM, Toolbox, cli
from dolphinmind.evaluation import NEEDLES, insert_needle, make_haystack

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def book(tmp_path):
    p = tmp_path / "book.txt"
    p.write_text(insert_needle(make_haystack(3_000), NEEDLES[0]["text"], 60), encoding="utf-8")
    return p


def _script(tmp_path, replies):
    p = tmp_path / "replies.json"
    p.write_text(json.dumps(replies), encoding="utf-8")
    return p


def _replies(cid):
    """Grep for the needle, then answer citing its chunk."""
    return [
        {"thought": "look for it", "tool": "grep", "args": {"pattern": "authentication code", "k": 1}},
        {"thought": "found it", "answer": "ALPHA7392BETA", "citations": [cid]},
    ]


def _needle_cid(book_path, chunk_size=256, overlap=64):
    from dolphinmind.agent import Document

    doc = Document(book_path.read_text(), chunk_size, overlap)
    return next(i for i, c in enumerate(doc.chunks) if "ALPHA7392BETA" in c)


def run(argv, stdin=""):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, stdin=io.StringIO(stdin), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_scripted_backend_prints_answer_citations_and_trace(tmp_path, book):
    cid = _needle_cid(book)
    script = _script(tmp_path, _replies(cid))
    code, out, err = run(["What is the authentication code?", "--doc", str(book),
                          "--backend", "scripted", "--script", str(script), "--trace"])
    assert code == 0, err
    assert "Answer: ALPHA7392BETA" in out
    assert f"[chunk {cid}]" in out and "Citations:" in out
    assert "Trace" in out and "grep(" in out and "thought: look for it" in out
    assert "Stopped: answered | tool calls: 1" in out


def test_trace_is_hidden_by_default_and_json_output(tmp_path, book):
    cid = _needle_cid(book)
    argv = ["q", "--doc", str(book), "--backend", "scripted"]
    code, out, _ = run(argv + ["--script", str(_script(tmp_path, _replies(cid)))])
    assert code == 0 and "Trace" not in out

    code, out, _ = run(argv + ["--script", str(_script(tmp_path, _replies(cid))), "--json"])
    data = json.loads(out)
    assert data["answer"] == "ALPHA7392BETA" and data["tool_calls"] == 1
    assert data["citations"][0]["chunk_id"] == cid and "ALPHA7392BETA" in data["citations"][0]["text"]
    assert data["steps"][0]["tool"] == "grep" and "usage" not in data


def test_doc_from_stdin_and_unseen_citation_dropped(tmp_path):
    script = _script(tmp_path, ['{"answer": "blue", "citations": [0]}'])  # chunk 0 never read
    code, out, _ = run(["sky colour?", "--doc", "-", "--backend", "scripted", "--script", str(script)],
                       stdin="The sky is blue. Grass is green.")
    assert code == 0
    assert "Answer: blue" in out and "Citations: none" in out


def test_openai_backend_via_mocked_transport_reports_tokens(tmp_path, book, monkeypatch):
    cid = _needle_cid(book)
    replies = [json.dumps(r) for r in _replies(cid)]
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": replies.pop(0)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        })

    def fake(model=None, base_url=None):
        return OpenAICompatLLM(model=model, base_url=base_url or "http://fake/v1",
                               transport=httpx.MockTransport(handler))

    monkeypatch.setattr(cli, "OpenAICompatLLM", fake)
    monkeypatch.setenv("DOLPHIN_API_KEY", "sk-test-not-real")
    code, out, err = run(["q", "--doc", str(book), "--model", "m1"])
    assert code == 0, err
    assert "tokens: 240 (200 in / 40 out)" in out
    assert json.loads(seen[0].content)["model"] == "m1"
    assert "sk-test-not-real" not in out + err


def test_openai_backend_error_returns_exit_1(book, monkeypatch):
    def fake(model=None, base_url=None):
        return OpenAICompatLLM(base_url="http://fake/v1", max_retries=0,
                               transport=httpx.MockTransport(lambda r: httpx.Response(401, text="bad key")))

    monkeypatch.setattr(cli, "OpenAICompatLLM", fake)
    code, out, err = run(["q", "--doc", str(book)])
    assert code == 1 and "HTTP 401" in err and out == ""


def test_hf_backend_uses_load_qwen(tmp_path, book, monkeypatch):
    import dolphinmind.models as models

    loaded = {}

    def fake_load(name):
        loaded["name"] = name
        return "model", "tokenizer"

    monkeypatch.setattr(models, "load_qwen", fake_load)

    class FakeHF:
        def __init__(self, model, tokenizer):
            self.replies = ['{"answer": "not found", "citations": []}']

        def chat(self, messages):
            return self.replies.pop(0)

    monkeypatch.setattr(cli, "HFChatLLM", FakeHF)
    code, out, _ = run(["q", "--doc", str(book), "--backend", "hf"])
    assert code == 0 and "Answer: not found" in out
    assert loaded["name"] == models.QWEN


def test_search_doc_defaults_to_bm25_without_loading_a_model(tmp_path, book, monkeypatch):
    def no_model(*_, **__):
        raise AssertionError("the default must not load an embedding model")

    monkeypatch.setattr(cli, "SemanticRetriever", no_model)
    llm = ScriptedLLM([
        json.dumps({"tool": "search_doc", "args": {"query": "What is the authentication code?", "k": 1}}),
        json.dumps({"answer": "ALPHA7392BETA", "citations": [_needle_cid(book)]}),
    ])
    monkeypatch.setattr(cli, "build_llm", lambda args: llm)
    code, out, _ = run(["q", "--doc", str(book), "--json"])
    data = json.loads(out)
    assert code == 0 and [c["chunk_id"] for c in data["citations"]] == [_needle_cid(book)]
    assert "keyword search" in llm.calls[0][0]["content"]


def test_semantic_flag_makes_search_doc_hybrid(tmp_path, book, monkeypatch):
    pytest.importorskip("faiss")
    from dolphinmind.retrieval import SemanticRetriever
    from test_core import _BagOfWords

    monkeypatch.setattr(cli, "SemanticRetriever",
                        lambda: SemanticRetriever(embedding_model=_BagOfWords(["authentication", "code", "neural"])))
    script = _script(tmp_path, [
        {"tool": "search_doc", "args": {"query": "authentication code", "k": 2}},
        {"answer": "ALPHA7392BETA", "citations": [_needle_cid(book)]},
    ])
    toolboxes = []
    monkeypatch.setattr(cli, "Toolbox", lambda *a: toolboxes.append(Toolbox(*a)) or toolboxes[-1])
    code, out, _ = run(["q", "--doc", str(book), "--backend", "scripted", "--script", str(script),
                        "--semantic", "--json"])
    data = json.loads(out)
    assert code == 0 and "ALPHA7392BETA" in data["steps"][0]["observation"]
    assert toolboxes[0].retriever.name == "hybrid"
    assert data["citations"][0]["chunk_id"] == _needle_cid(book)


@pytest.mark.parametrize("extra, msg", [
    (["--backend", "scripted"], "needs --script"),
    (["--backend", "scripted", "--script", "/no/such/file.json"], "error:"),
])
def test_bad_backend_config_exits_2(book, extra, msg):
    code, _, err = run(["q", "--doc", str(book)] + extra)
    assert code == 2 and msg in err


def test_bad_inputs_exit_2(tmp_path, book):
    empty = tmp_path / "empty.txt"
    empty.write_text("   ")
    assert run(["q", "--doc", str(tmp_path / "missing.txt")])[0] == 2
    assert "empty" in run(["q", "--doc", str(empty)])[2]
    bad_script = _script(tmp_path, {"not": "a list"})
    assert "non-empty JSON list" in run(["q", "--doc", str(book), "--backend", "scripted",
                                         "--script", str(bad_script)])[2]
    for argv in (["--max-steps", "0"], ["--chunk-size", "10", "--overlap", "10"], ["--backend", "gpt"]):
        with pytest.raises(SystemExit) as e:
            run(["q", "--doc", str(book)] + argv)
        assert e.value.code == 2


def test_script_running_out_returns_exit_1(tmp_path, book):
    script = _script(tmp_path, [{"tool": "grep", "args": {"pattern": "x"}}])
    code, _, err = run(["q", "--doc", str(book), "--backend", "scripted", "--script", str(script)])
    assert code == 1 and "ran out" in err


def test_python_dash_m_entry_point(tmp_path, book):
    script = _script(tmp_path, [{"answer": "not found", "citations": []}])
    proc = subprocess.run(
        [sys.executable, "-m", "dolphinmind.agent", "q", "--doc", str(book), "--backend", "scripted",
         "--script", str(script)],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Answer: not found" in proc.stdout


def test_repeated_doc_searches_a_corpus_and_names_cited_documents(tmp_path, book):
    from dolphinmind.agent import Corpus

    notes = tmp_path / "notes.txt"
    notes.write_text("The meeting moved to Thursday. The vault code of the archive is 5531.", encoding="utf-8")
    corpus = Corpus([("book.txt", book.read_text()), ("notes.txt", notes.read_text())])
    cid = next(i for i, c in enumerate(corpus.chunks) if "5531" in c)
    script = _script(tmp_path, [
        {"thought": "scope", "tool": "grep", "args": {"pattern": "vault code", "doc": "notes.txt"}},
        {"thought": "found", "answer": "5531", "citations": [cid]},
    ])
    argv = ["archive code?", "--doc", str(book), "--doc", str(notes), "--backend", "scripted", "--script", str(script)]
    code, out, err = run(argv)
    assert code == 0, err
    assert "Answer: 5531" in out and f"[chunk {cid} | notes.txt #0]" in out

    code, out, err = run(argv + ["--json"])
    cit = json.loads(out)["citations"][0]
    assert cit["chunk_id"] == cid and cit["doc"] == "notes.txt" and cit["doc_chunk_id"] == 0


def test_doc_names_disambiguate_clashing_file_names():
    assert cli.doc_names(["a/x.txt", "b/y.txt", "-"]) == ["x.txt", "y.txt", "stdin"]
    assert cli.doc_names(["a/x.txt", "b/x.txt"]) == ["a/x.txt", "b/x.txt"]


def test_empty_document_in_corpus_and_double_stdin_are_rejected(tmp_path, book):
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n", encoding="utf-8")
    code, _, err = run(["q", "--doc", str(book), "--doc", str(empty), "--backend", "scripted", "--script", "x"])
    assert code == 2 and "empty.txt" in err and "is empty" in err
    with pytest.raises(SystemExit) as exc:
        run(["q", "--doc", "-", "--doc", "-"])
    assert exc.value.code == 2


GUIDE_MD = """# Station guide

Welcome aboard.

## Vault
The vault code of the archive is 5531.

## Crew
Captain Mira Vance commands the station.
"""


def test_markdown_doc_cites_section_titles(tmp_path):
    from dolphinmind.agent import Document
    from dolphinmind.loaders import load_markdown

    md = tmp_path / "guide.md"
    md.write_text(GUIDE_MD, encoding="utf-8")
    doc = Document.from_sections(load_markdown(GUIDE_MD))
    cid = next(i for i, c in enumerate(doc.chunks) if "5531" in c)
    script = _script(tmp_path, [
        {"thought": "look", "tool": "grep", "args": {"pattern": "vault code"}},
        {"thought": "found", "answer": "5531", "citations": [cid]},
    ])
    argv = ["vault code?", "--doc", str(md), "--backend", "scripted", "--script", str(script), "--trace"]
    code, out, err = run(argv)
    assert code == 0, err
    assert f"[chunk {cid} | Station guide > Vault]" in out  # citation and observation both labelled
    assert f"observation: [chunk {cid} | Station guide > Vault]" in out

    code, out, err = run(argv + ["--json"])
    cit = json.loads(out)["citations"][0]
    assert cit["section"] == "Station guide > Vault" and "page" not in cit and "doc" not in cit

    # --format text reads the same file verbatim: no sections, plain labels
    code, out, err = run(argv[:3] + ["--format", "text", "--backend", "scripted", "--script",
                                     str(_script(tmp_path, ['{"answer": "x", "citations": []}']))])
    assert code == 0, err


def test_html_from_stdin_and_markdown_in_a_corpus(tmp_path, book):
    from dolphinmind.agent import Corpus
    from dolphinmind.loaders import load_markdown

    md = tmp_path / "guide.md"
    md.write_text(GUIDE_MD, encoding="utf-8")
    corpus = Corpus([("book.txt", book.read_text()), ("guide.md", load_markdown(GUIDE_MD))])
    cid = next(i for i, c in enumerate(corpus.chunks) if "Mira" in c)
    script = _script(tmp_path, [
        {"thought": "look", "tool": "grep", "args": {"pattern": "captain", "doc": "guide.md"}},
        {"thought": "found", "answer": "Mira Vance", "citations": [cid]},
    ])
    code, out, err = run(["who?", "--doc", str(book), "--doc", str(md), "--backend", "scripted",
                          "--script", str(script)])
    assert code == 0, err
    assert f"[chunk {cid} | guide.md #2 | Station guide > Crew]" in out

    script = _script(tmp_path, [
        {"thought": "look", "tool": "grep", "args": {"pattern": "code"}},
        {"thought": "found", "answer": "42", "citations": [0]},
    ])
    code, out, err = run(["code?", "--doc", "-", "--format", "html", "--backend", "scripted",
                          "--script", str(script), "--json"], stdin="<h1>Codes</h1><p>The code is 42.</p>")
    assert code == 0, err
    assert json.loads(out)["citations"][0]["section"] == "Codes"


def test_unloadable_documents_exit_2(tmp_path):
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"not really a pdf")
    script = str(_script(tmp_path, ['{"answer": "x"}']))
    code, _, err = run(["q", "--doc", str(pdf), "--backend", "scripted", "--script", script])
    assert code == 2 and "scan.pdf" in err
    code, _, err = run(["q", "--doc", "-", "--format", "pdf", "--backend", "scripted", "--script", script])
    assert code == 2 and "stdin" in err
    md = tmp_path / "blank.md"
    md.write_text("<!-- nothing -->\n", encoding="utf-8")
    code, _, err = run(["q", "--doc", str(md), "--backend", "scripted", "--script", script])
    assert code == 2 and "empty" in err


def test_index_dir_reuses_loaded_markdown_across_runs(tmp_path, monkeypatch):
    from dolphinmind.agent import Document
    from dolphinmind.loaders import load_markdown

    monkeypatch.delenv("DOLPHIN_INDEX_DIR", raising=False)
    md = tmp_path / "guide.md"
    md.write_text(GUIDE_MD, encoding="utf-8")
    cid = next(i for i, c in enumerate(Document.from_sections(load_markdown(GUIDE_MD)).chunks) if "5531" in c)
    replies = [{"thought": "look", "tool": "grep", "args": {"pattern": "vault code"}},
               {"thought": "found", "answer": "5531", "citations": [cid]}]
    idx = tmp_path / "idx"
    argv = ["vault code?", "--doc", str(md), "--backend", "scripted", "--index-dir", str(idx), "--json"]
    code, first, err = run(argv + ["--script", str(_script(tmp_path, replies))])
    assert code == 0, err
    assert len(list((idx / "docs").glob("src_*.json"))) == 1

    def no_parse(*a, **k):
        raise AssertionError("loaded content should come from the index")

    monkeypatch.setattr(cli, "parse_document", no_parse)
    code, second, err = run(argv + ["--script", str(_script(tmp_path, replies))])
    assert code == 0, err
    assert json.loads(second)["citations"] == json.loads(first)["citations"]
    assert json.loads(second)["citations"][0]["section"] == "Station guide > Vault"

    md.write_text(GUIDE_MD.replace("5531", "7777"), encoding="utf-8")  # edited file: new key, parsed afresh
    with pytest.raises(AssertionError, match="from the index"):
        run(argv + ["--script", str(_script(tmp_path, replies))])


def test_index_dir_reuses_semantic_embeddings_and_reads_env(tmp_path, book, monkeypatch):
    from dolphinmind.retrieval import HashingEmbedder, SemanticRetriever

    pytest.importorskip("faiss")
    encoded = []

    class Counting(HashingEmbedder):
        def encode(self, texts, **kw):
            encoded.extend(texts)
            return super().encode(texts, **kw)

    monkeypatch.setattr(cli, "SemanticRetriever", lambda **kw: SemanticRetriever(Counting(256), **kw))
    monkeypatch.setenv("DOLPHIN_INDEX_DIR", str(tmp_path / "envidx"))
    cid = _needle_cid(book)
    argv = ["q", "--doc", str(book), "--backend", "scripted", "--semantic", "--trace"]
    code, _, err = run(argv + ["--script", str(_script(tmp_path, _replies(cid)))])
    assert code == 0, err
    from dolphinmind.agent import Document

    n_chunks = len(Document(book.read_text()).chunks)
    assert encoded and len(encoded) == len(set(encoded))  # repeated chunks are embedded once
    assert f"0 chunk embeddings reused, {n_chunks} computed" in err
    assert (tmp_path / "envidx" / "embeddings.sqlite").exists()

    encoded.clear()
    code, out, err = run(argv + ["--script", str(_script(tmp_path, _replies(cid)))])
    assert code == 0, err
    assert encoded == [] and f"{n_chunks} chunk embeddings reused, 0 computed" in err
    assert "Answer: ALPHA7392BETA" in out


def test_unusable_index_dir_exits_2(tmp_path, book, monkeypatch):
    monkeypatch.delenv("DOLPHIN_INDEX_DIR", raising=False)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    code, _, err = run(["q", "--doc", str(book), "--backend", "scripted", "--script",
                        str(_script(tmp_path, ['{"answer": "x"}'])), "--index-dir", str(blocker)])
    assert code == 2 and "--index-dir" in err
