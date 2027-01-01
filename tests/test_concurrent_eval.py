"""Concurrent evaluation (``EvalConfig.workers``): same rows, order and token counts as a sequential run."""

import asyncio
import contextvars
import re
import threading
import time

import pytest

pytest.importorskip("faiss")

from dolphinmind.agent import LLMError  # noqa: E402
from dolphinmind.eval import EvalConfig, generate, run_eval  # noqa: E402
from dolphinmind.eval.runner import MeteredLLM  # noqa: E402
from dolphinmind.evaluation import make_haystack  # noqa: E402
from dolphinmind.retrieval import HashingEmbedder  # noqa: E402
from test_agent_eval import ReaderLLM  # noqa: E402

SYSTEMS = ["truncation", "rag", "dolphinmind", "bm25", "react"]


@pytest.fixture(scope="module")
def bench():
    return generate(make_haystack(6_000), n_questions=10, seed=5, doc_id="hay")


def _cfg(**kw):
    return EvalConfig(chunk_size=128, overlap=32, top_k=4, **kw)


class _SlowReader(ReaderLLM):
    """ReaderLLM that sleeps a little per call and records how many calls overlap."""

    def __init__(self, items, delay=0.01):
        super().__init__(items)
        self.delay, self.active, self.peak = delay, 0, 0
        self._lock = threading.Lock()

    def chat(self, messages):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(self.delay)
            return super().chat(messages)
        finally:
            with self._lock:
                self.active -= 1


class _UsageReader(ReaderLLM):
    """Reports exact usage that depends only on the prompt, so per-question tokens are checkable."""

    def chat_with_usage(self, messages):
        time.sleep(0.002)
        return self.chat(messages), (sum(len(m["content"]) for m in messages), 1)


def _comparable(run):
    return [{k: v for k, v in r.to_dict().items() if k != "latency_s"} for r in run.rows]


def test_workers_reproduce_the_sequential_run(bench):
    docs = {"hay": bench.text}
    emb = HashingEmbedder()
    seq = run_eval(bench.items, docs, _UsageReader(bench.items), SYSTEMS, _cfg(), emb)
    slow = _SlowReader(bench.items)
    seen = []
    par = run_eval(bench.items, docs, slow, SYSTEMS, _cfg(workers=4), emb,
                   progress=lambda i, n, row: seen.append((i, n, row.score.system, row.score.id)))
    assert slow.peak > 1  # calls really overlapped
    # identical answers, citations and scores, in the sequential order
    drop = {"prompt_tokens", "completion_tokens", "total_tokens", "cost_usd"}
    assert [{k: v for k, v in r.items() if k not in drop} for r in _comparable(par)] == \
        [{k: v for k, v in r.items() if k not in drop} for r in _comparable(seq)]
    total = len(bench.items) * len(SYSTEMS)
    assert seen == [(i + 1, total, s, it.id) for i, (it, s) in
                    enumerate((it, s) for it in bench.items for s in SYSTEMS)]
    assert any(r.score.tool_calls for r in par.rows)  # the agent ran, with its own per-question toolbox


def test_per_question_tokens_are_exact_under_concurrency(bench):
    docs = {"hay": bench.text}
    seq = run_eval(bench.items, docs, _UsageReader(bench.items), ["truncation", "react"], _cfg())
    meter = MeteredLLM(_UsageReader(bench.items))
    par = run_eval(bench.items, docs, meter, ["truncation", "react"], _cfg(workers=6))
    assert _comparable(par) == _comparable(seq)
    assert not par.tokens_estimated
    # the per-question counts add up to everything the shared backend was charged
    assert sum(r.score.prompt_tokens for r in par.rows) == meter.prompt_tokens
    assert sum(r.score.completion_tokens for r in par.rows) == meter.completion_tokens == meter.calls


class _FailOn:
    """Raises a backend error for the given questions, answers "not found" otherwise."""

    def __init__(self, bad):
        self.bad = set(bad)

    def chat(self, messages):
        question = re.search(r"Question: (.*?)(?:\n|$)", messages[1]["content"]).group(1)
        time.sleep(0.005)
        if question in self.bad:
            raise LLMError("HTTP 503")
        return "not found"


def test_backend_errors_are_rows_and_the_limit_still_aborts(bench):
    items = bench.items
    docs = {"hay": bench.text}
    flaky = _FailOn([items[1].question])
    run = run_eval(items, docs, flaky, ["truncation"], _cfg(workers=3, max_errors=1))
    assert [r.error for r in run.rows] == ["" if i != 1 else "HTTP 503" for i in range(len(items))]
    assert run.rows[1].score.prediction == "[error]"

    seen = []
    with pytest.raises(LLMError, match="aborting after 2"):
        run_eval(items, docs, _FailOn([items[2].question, items[5].question]), ["truncation"],
                 _cfg(workers=3, max_errors=1), progress=lambda i, n, row: seen.append(row.score.id))
    # what was recorded is an in-order prefix that ends before the aborting question
    assert seen == [it.id for it in items[: len(seen)]] and len(seen) <= 5  # question 5 aborts


def test_workers_must_be_positive():
    with pytest.raises(ValueError, match="workers"):
        EvalConfig(workers=0)


def test_tallies_follow_the_context_and_stay_per_meter():
    class Fixed:
        def chat_with_usage(self, messages):
            return "ok", (10, 2)

    outer = MeteredLLM(Fixed())
    inner = MeteredLLM(outer)
    msg = [{"role": "user", "content": "hi"}]

    def work():
        mine, theirs = inner.tally(), outer.tally()
        inner.chat(msg)

        async def fan_out():  # worker threads started like MultiAgent's copy the context
            await asyncio.gather(*(asyncio.to_thread(inner.chat, msg) for _ in range(3)))

        asyncio.run(fan_out())
        return mine, theirs

    mine, theirs = contextvars.copy_context().run(work)
    assert mine == [40, 8] and theirs == [40, 8]  # each meter counted the calls once
    outer.chat(msg)  # outside the context: no tally grows
    assert theirs == [40, 8] and outer.calls == 5


# -- command line: run_agent_eval.py and run_ablation.py ---------------------------------

import csv  # noqa: E402
import io  # noqa: E402

from dolphinmind.eval import save_jsonl  # noqa: E402
from dolphinmind.eval.ablation import AblationGrid, read_results, run_ablation  # noqa: E402
from dolphinmind.eval.ablation import main as ablation_main  # noqa: E402
from dolphinmind.eval.manifest import read_manifest  # noqa: E402
from dolphinmind.eval.runner import main as eval_main  # noqa: E402


@pytest.fixture
def dataset(tmp_path, bench):
    (tmp_path / "hay.txt").write_text(bench.text, encoding="utf-8")
    save_jsonl(bench.items, tmp_path / "hay.jsonl")
    return tmp_path / "hay.jsonl"


def _run(main, argv, **kw):
    out, err = io.StringIO(), io.StringIO()
    return main(argv, stdout=out, stderr=err, **kw), out.getvalue(), err.getvalue()


def _csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: v for k, v in r.items() if k != "latency_s"} for r in csv.DictReader(f)]


def test_eval_cli_workers_match_a_sequential_run(dataset, bench, tmp_path):
    argv = [str(dataset), "--systems", "truncation,bm25,react", "--chunk-size", "128", "--overlap", "32",
            "--top-k", "4", "--n-boot", "20", "--quiet", "--embedder", "hashing"]
    one, many = tmp_path / "one.csv", tmp_path / "many.csv"
    assert _run(eval_main, argv + ["--out", str(one)], llm=_UsageReader(bench.items))[0] == 0
    code, _, err = _run(eval_main, argv + ["--out", str(many), "--workers", "4"], llm=_SlowReader(bench.items))
    assert code == 0, err
    drop = {"prompt_tokens", "completion_tokens", "total_tokens"}  # _SlowReader's tokens are estimated
    strip = lambda rows: [{k: v for k, v in r.items() if k not in drop} for r in rows]  # noqa: E731
    assert strip(_csv_rows(many)) == strip(_csv_rows(one))
    assert read_manifest(many).runs[-1].settings["workers"] == 4


def test_ablation_workers_match_and_resume(dataset, bench, tmp_path):
    grid = AblationGrid(chunk_sizes=(64, 128), top_ks=(2,), max_steps=(4,), retrievers=("bm25",),
                        systems=("truncation", "retrieve", "react"))
    docs = {"hay": bench.text}
    seq = run_ablation(bench.items, docs, _UsageReader(bench.items), grid, tmp_path / "seq.csv")

    out, seen = tmp_path / "par.csv", []

    def stop_after_seven(cell, row):
        seen.append(row)
        if len(seen) == 7:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_ablation(bench.items, docs, _UsageReader(bench.items), grid, out, progress=stop_after_seven, workers=3)
    assert len(read_results(out)) == 7  # rows reach the CSV in order as they finish
    res = run_ablation(bench.items, docs, _UsageReader(bench.items), grid, out, workers=3)
    assert (res.skipped, res.ran) == (7, len(seq.rows) - 7)
    assert _csv_rows(out) == _csv_rows(tmp_path / "seq.csv")  # same rows, same order, nothing duplicated


def test_ablation_cli_records_workers_and_aborts_on_errors(dataset, bench, tmp_path):
    from test_agent_eval import _Flaky

    out_csv = tmp_path / "abl.csv"
    argv = [str(dataset), "--chunk-sizes", "64", "--top-ks", "2", "--max-steps", "4", "--n-boot", "20",
            "--quiet", "--out", str(out_csv)]
    code, _, err = _run(ablation_main, argv + ["--workers", "3"], llm=_SlowReader(bench.items))
    assert code == 0, err
    assert read_manifest(out_csv).runs[-1].settings["workers"] == 3
    code, _, err = _run(ablation_main, argv + ["--workers", "3", "--max-errors", "1", "--fresh"], llm=_Flaky(9))
    assert code == 1 and "rerun the same command to resume" in err


@pytest.mark.parametrize("main", [eval_main, ablation_main])
def test_workers_flag_validation(main, dataset):
    code, _, err = _run(main, [str(dataset), "--workers", "0"], llm=ReaderLLM([]))
    assert code == 2 and "workers" in err
    code, _, err = _run(main, [str(dataset), "--workers", "2", "--backend", "hf"])
    assert code == 2 and "HTTP backend" in err
