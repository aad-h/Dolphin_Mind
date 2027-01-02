"""``EvalConfig.repeats`` / ``--repeats``: every question answered N times under per-run seeds.

The model here is a scripted fake whose correctness depends on the seed it is sampled with, so
the run-to-run spread below is made up by the test, not a measurement of any real model.
"""

import csv
import io
import re
import zlib

import pytest

pytest.importorskip("faiss")

from dolphinmind.agent import current_sampling  # noqa: E402
from dolphinmind.eval import EvalConfig, format_comparison, generate, run_eval, save_jsonl  # noqa: E402
from dolphinmind.eval.runner import main, paired_values, run_spread, write_csv  # noqa: E402
from dolphinmind.evaluation import make_haystack  # noqa: E402
from test_agent_eval import ReaderLLM  # noqa: E402

SYSTEMS = ["truncation", "bm25", "react"]


@pytest.fixture(scope="module")
def bench():
    return generate(make_haystack(4_000), n_questions=8, seed=9, doc_id="hay")


def _cfg(**kw):
    return EvalConfig(chunk_size=128, overlap=32, top_k=4, **kw)


class SeededReader(ReaderLLM):
    """ReaderLLM that fumbles about a third of single-pass answers, depending on (question, seed).

    Records the sampling overrides of every call, so tests can check what reached the backend.
    """

    def __init__(self, items):
        super().__init__(items)
        self.sampled = []

    def chat(self, messages):
        s = current_sampling()
        self.sampled.append((s.temperature, s.seed))
        reply = super().chat(messages)
        question = re.search(r"Question: (.*?)(?:\n|$)", messages[1]["content"]).group(1)
        if s.seed is not None and zlib.crc32(f"{question}|{s.seed}".encode()) % 3 == 0 \
                and not reply.startswith("{"):
            return "a wrong guess"
        return reply


def test_each_question_runs_once_per_repeat_with_its_own_seed(bench):
    llm = SeededReader(bench.items)
    run = run_eval(bench.items, {"hay": bench.text}, llm, SYSTEMS, _cfg(repeats=3, temperature=0.7, sample_seed=10))
    n = len(bench.items) * len(SYSTEMS)
    assert len(run.rows) == 3 * n and run.repeats == 3
    assert [r.repeat for r in run.rows] == [0] * n + [1] * n + [2] * n  # all of run 0 first
    assert {seed for _, seed in llm.sampled} == {10, 11, 12}
    assert {t for t, _ in llm.sampled} == {0.7}
    first = run.rows[0]
    assert all(r.repeat == 0 for r in run.rows[:n]) and first.to_dict()["repeat"] == 0


def test_a_single_run_is_unseeded_unless_asked(bench):
    llm = SeededReader(bench.items)
    run = run_eval(bench.items, {"hay": bench.text}, llm, ["truncation"], _cfg())
    assert run.repeats == 1 and {s for s in llm.sampled} == {(None, None)}
    llm = SeededReader(bench.items)
    run_eval(bench.items, {"hay": bench.text}, llm, ["truncation"], _cfg(sample_seed=5))
    assert {seed for _, seed in llm.sampled} == {5}


def test_config_validates_repeats_and_temperature():
    with pytest.raises(ValueError):
        EvalConfig(repeats=0)
    with pytest.raises(ValueError):
        EvalConfig(temperature=-1.0)
    assert EvalConfig(repeats=3).run_seed(2) == 2 and EvalConfig().run_seed(0) is None


def test_workers_keep_repeated_rows_in_order(bench):
    docs = {"hay": bench.text}
    seq = run_eval(bench.items, docs, SeededReader(bench.items), SYSTEMS, _cfg(repeats=2))
    par = run_eval(bench.items, docs, SeededReader(bench.items), SYSTEMS, _cfg(repeats=2, workers=4))

    def strip(run):
        return [{k: v for k, v in r.to_dict().items() if k != "latency_s"} for r in run.rows]

    assert strip(par) == strip(seq)


def test_summary_counts_questions_and_shows_run_spread(bench):
    run = run_eval(bench.items, {"hay": bench.text}, SeededReader(bench.items), SYSTEMS, _cfg(repeats=3))
    md = format_comparison(run, n_boot=100)
    header = md.splitlines()[0]
    assert "fuzzy run sd (min-max)" in header
    bm25 = next(line for line in md.splitlines() if line.startswith("| bm25 |"))
    assert bm25.split("|")[2].strip() == str(len(bench.items))  # n = questions, not question-runs
    spread = run_spread(run, "bm25")
    assert spread.runs == 3 and spread.sd > 0  # the seeded fumbles differ between runs
    assert spread.fmt(1, pct=True) in bm25
    assert "3 runs per question" in md and "difference of means over the runs" in md
    assert "McNemar" not in md


def test_paired_values_average_a_questions_runs(bench):
    run = run_eval(bench.items, {"hay": bench.text}, SeededReader(bench.items), ["bm25"], _cfg(repeats=3))
    vals = paired_values(run, "fuzzy")["bm25"]
    assert len(vals) == len(bench.items)
    for (_doc, qid), v in vals.items():
        runs = [float(r.score.fuzzy) for r in run.rows if r.score.id == qid]
        assert len(runs) == 3 and v == pytest.approx(sum(runs) / 3)


def test_a_single_run_summary_is_unchanged(bench):
    run = run_eval(bench.items, {"hay": bench.text}, SeededReader(bench.items), SYSTEMS, _cfg())
    md = format_comparison(run, n_boot=100)
    assert "run sd" not in md and "runs per question" not in md and "McNemar" in md


def test_csv_has_a_repeat_column(bench, tmp_path):
    run = run_eval(bench.items, {"hay": bench.text}, SeededReader(bench.items), ["truncation"], _cfg(repeats=2))
    write_csv(run, tmp_path / "r.csv")
    rows = list(csv.DictReader((tmp_path / "r.csv").open()))
    assert [r["repeat"] for r in rows] == ["0"] * len(bench.items) + ["1"] * len(bench.items)


def test_cli_repeats(bench, tmp_path):
    (tmp_path / "hay.txt").write_text(bench.text, encoding="utf-8")
    save_jsonl(bench.items, tmp_path / "hay.jsonl")
    out, err = io.StringIO(), io.StringIO()
    llm = SeededReader(bench.items)
    code = main([str(tmp_path / "hay.jsonl"), "--systems", "truncation,bm25", "--repeats", "2", "--temperature",
                 "0.9", "--sample-seed", "4", "--n-boot", "50", "--out", str(tmp_path / "e.csv")],
                llm=llm, stdout=out, stderr=err)
    assert code == 0, err.getvalue()
    assert "(run 2)" in err.getvalue() and "run sd" in out.getvalue()
    assert {s for s in llm.sampled} == {(0.9, 4), (0.9, 5)}
    manifest = (tmp_path / "e.run.json").read_text()
    assert '"repeats": 2' in manifest and '"sample_seed": 4' in manifest
    code = main([str(tmp_path / "hay.jsonl"), "--repeats", "0"], llm=llm, stdout=out, stderr=io.StringIO())
    assert code == 2
