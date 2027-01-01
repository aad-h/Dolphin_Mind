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
