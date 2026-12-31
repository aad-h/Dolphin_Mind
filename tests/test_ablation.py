"""run_ablation: grid expansion, resumable CSV and the summary table (scripted fake reader, no network)."""

import csv
import io
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("faiss")

from dolphinmind.agent import LLMError  # noqa: E402
from dolphinmind.eval import generate, save_jsonl  # noqa: E402
from dolphinmind.eval.ablation import (ABLATION_CSV_FIELDS, AblationGrid, AblationResult, Cell,  # noqa: E402
                                       best_cell, cell_label, format_ablation, main, read_results,
                                       run_ablation)
from dolphinmind.evaluation import make_haystack  # noqa: E402
from dolphinmind.retrieval import HashingEmbedder  # noqa: E402
from test_agent_eval import ReaderLLM, _Flaky  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bench():
    return generate(make_haystack(3_000), n_questions=6, seed=5, doc_id="hay")


SMALL = AblationGrid(chunk_sizes=(64, 128), top_ks=(2,), max_steps=(4,), retrievers=("bm25",),
                     systems=("truncation", "retrieve", "react"))


# -- the grid ----------------------------------------------------------------------------

def test_grid_deduplicates_axes_a_system_ignores():
    grid = AblationGrid(chunk_sizes=(64, 128), top_ks=(1, 2), max_steps=(2, 4), retrievers=("bm25", "hybrid"),
                        rerankers=("none", "llm"), systems=("truncation", "rag", "retrieve", "react"))
    cells = grid.cells()
    by_system = {s: [c for c in cells if c.system == s] for s in grid.systems}
    assert [len(by_system[s]) for s in grid.systems] == [4, 8, 16, 16]
    assert len(set(cells)) == len(cells)
    t = by_system["truncation"][0]
    assert t.max_steps is None and t.retriever is None and t.rerank is None
    assert t.params() == {"system": "truncation", "chunk_size": "64", "top_k": "1", "max_steps": "",
                          "retriever": "", "rerank": ""}
    assert {c.retriever for c in by_system["rag"]} == {None} and {c.max_steps for c in by_system["retrieve"]} == {None}
    assert {c.top_k for c in by_system["react"]} == {None}  # the agent picks k per search_doc call
    assert cells[0].system == "truncation" and cells[-1].system == "react"  # systems in the order given


def test_cell_config_and_runner_system():
    cell = Cell("react", 128, None, 4, "hybrid", "none")
    cfg = cell.config(0.25, rerank_depth=9)
    assert (cfg.chunk_size, cfg.overlap, cfg.max_steps) == (128, 32, 4)
    assert cfg.search_retriever == "hybrid" and cfg.rerank_depth == 9 and cell.needs_embedder
    retrieve = Cell("retrieve", 64, 2, None, "semantic", "none")
    assert retrieve.runner_system == "dolphinmind" and retrieve.config(0.0).search_retriever is None
    assert Cell("retrieve", 64, 2, None, "bm25").runner_system == "bm25"
    assert Cell("rag", 64, 2).needs_embedder and not Cell("react", 64, None, 4, "bm25").needs_embedder


@pytest.mark.parametrize("kwargs, match", [
    ({"chunk_sizes": ()}, "empty axis: chunk_sizes"),
    ({"top_ks": (0,)}, ">= 1"),
    ({"systems": ("dolphinmind",)}, "unknown system"),
    ({"retrievers": ("tfidf",)}, "unknown retriever"),
    ({"rerankers": ("magic",)}, "unknown reranker"),
    ({"overlap_ratio": 1.0}, "overlap_ratio"),
])
def test_grid_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        AblationGrid(**kwargs)


# -- running and resuming ----------------------------------------------------------------

def test_run_ablation_writes_one_row_per_cell_and_question(bench, tmp_path):
    out = tmp_path / "abl.csv"
    res = run_ablation(bench.items, {"hay": bench.text}, ReaderLLM(bench.items), SMALL, out)
    n_cells = len(SMALL.cells())
    assert n_cells == 2 + 2 + 2 and res.ran == n_cells * len(bench.items) and res.skipped == 0
    rows = read_results(out)
    assert len(rows) == res.ran and rows == res.rows
    assert {r["system"] for r in rows} == {"truncation", "retrieve", "react"}
    assert {r["max_steps"] for r in rows if r["system"] == "react"} == {"4"}
    assert {r["max_steps"] for r in rows if r["system"] != "react"} == {""}

    md = format_ablation(res, n_boot=50)
    header = md.splitlines()[0]
    assert header.startswith("| system | chunk_size | top_k | max_steps | retriever | rerank | n | exact |")
    assert "| truncation | 64 | 2 | - | - | - | 6 |" in md
    assert "| react | 128 | - | 4 | bm25 | none | 6 |" in md
    assert "Token counts are estimated" in md and "incomplete" not in md


def test_server_without_usage_marks_tokens_estimated(bench, tmp_path):
    import httpx

    from dolphinmind.agent import OpenAICompatLLM

    def handler(request):  # a local server that answers but reports no usage
        return httpx.Response(200, json={"choices": [{"message": {"content": "not found"}}]})

    api = OpenAICompatLLM(model="m", api_key="", transport=httpx.MockTransport(handler))
    grid = AblationGrid(chunk_sizes=(64,), top_ks=(2,), systems=("truncation",))
    res = run_ablation(bench.items[:2], {"hay": bench.text}, api, grid, tmp_path / "abl.csv")
    assert res.ran == 2 and res.tokens_estimated
    assert all(int(r["total_tokens"]) > 0 for r in res.rows)  # estimated, not silently zero
    assert "Token counts are estimated" in format_ablation(res, n_boot=20)


def test_resume_after_interruption_skips_finished_questions(bench, tmp_path):
    out, docs = tmp_path / "abl.csv", {"hay": bench.text}
    seen = []

    def stop_after_eight(cell, row):
        seen.append(row)
        if len(seen) == 8:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_ablation(bench.items, docs, ReaderLLM(bench.items), SMALL, out, progress=stop_after_eight)
    assert len(read_results(out)) == 8  # flushed as they finished

    llm = ReaderLLM(bench.items)
    res = run_ablation(bench.items, docs, llm, SMALL, out)
    total = len(SMALL.cells()) * len(bench.items)
    assert (res.skipped, res.ran) == (8, total - 8)
    rows = read_results(out)
    keys = [(tuple(r[f] for f in ("system", "chunk_size", "top_k", "max_steps", "retriever", "rerank")),
             r["id"]) for r in rows]
    assert len(rows) == total and len(set(keys)) == total  # nothing duplicated

    again = run_ablation(bench.items, docs, llm, SMALL, out)
    assert (again.ran, again.skipped) == (0, total)
    fresh = run_ablation(bench.items, docs, llm, SMALL, out, fresh=True)
    assert fresh.ran == total and len(read_results(out)) == total


def test_failed_questions_are_retried_on_resume(bench, tmp_path):
    out, docs = tmp_path / "abl.csv", {"hay": bench.text}
    grid = AblationGrid(chunk_sizes=(64,), top_ks=(2,), systems=("truncation",))
    res = run_ablation(bench.items, docs, _Flaky(2), grid, out)
    assert len(res.errors) == 2 and sum(1 for r in read_results(out) if r["error"]) == 2
    assert "2 backend error(s)" in format_ablation(res, n_boot=20)

    res = run_ablation(bench.items, docs, ReaderLLM(bench.items), grid, out)
    assert (res.ran, res.skipped) == (2, len(bench.items) - 2)
    assert not any(r["error"] for r in read_results(out)) and len(read_results(out)) == len(bench.items)


def test_abort_keeps_finished_rows_and_counts_errors_across_cells(bench, tmp_path):
    out = tmp_path / "abl.csv"
    grid = AblationGrid(chunk_sizes=(64, 128), top_ks=(2,), systems=("truncation",))
    with pytest.raises(LLMError, match="aborting"):
        run_ablation(bench.items, {"hay": bench.text}, _Flaky(99), grid, out, max_errors=3)
    assert len(read_results(out)) == 3  # the 4th failure aborts, wherever the cell boundary falls

    partial = AblationResult(grid.cells(), read_results(out), n_items=len(bench.items))
    md = format_ablation(partial, n_boot=20)
    assert "| truncation | 64 | 2 | - | - | - | 3* |" in md and "| 128 | 2 | - | - | - | 0 | n/a" in md
    assert "2 cell(s) marked * or n/a are incomplete" in md


@pytest.mark.parametrize("missing", [("seen_recall", "dropped_citations", "stopped", "difficulty"),  # first release
                                     ("difficulty",)])  # before difficulty was recorded
def test_resumes_a_file_written_before_the_diagnostic_columns(bench, tmp_path, missing):
    out, docs = tmp_path / "abl.csv", {"hay": bench.text}
    grid = AblationGrid(chunk_sizes=(64,), top_ks=(2,), systems=("truncation",))
    run_ablation(bench.items[:4], docs, ReaderLLM(bench.items), grid, out)
    old = [f for f in ABLATION_CSV_FIELDS if f not in missing]
    rows = read_results(out)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    assert all(read_results(out)[0][f] == "" for f in missing)
    res = run_ablation(bench.items, docs, ReaderLLM(bench.items), grid, out)
    assert (res.skipped, res.ran) == (4, len(bench.items) - 4)
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == ABLATION_CSV_FIELDS and len(rows) == len(bench.items)
    assert all(None not in r and None not in r.values() for r in rows)  # no misaligned columns
    assert {r["difficulty"] for r in rows[4:]} == {"easy", "medium"}  # new rows carry it


def test_reordered_or_extra_columns_are_still_foreign(bench, tmp_path):
    out = tmp_path / "abl.csv"
    for header in (ABLATION_CSV_FIELDS[::-1], ABLATION_CSV_FIELDS + ("extra",),
                   tuple(f for f in ABLATION_CSV_FIELDS if f != "fuzzy")):
        out.write_text(",".join(header) + "\n")
        with pytest.raises(ValueError, match="not an ablation results file"):
            read_results(out)


def test_foreign_csv_and_missing_embedder(bench, tmp_path):
    out = tmp_path / "other.csv"
    out.write_text("system,id\nx,1\n")
    with pytest.raises(ValueError, match="not an ablation results file"):
        run_ablation(bench.items, {"hay": bench.text}, ReaderLLM(bench.items), SMALL, out)
    res = run_ablation(bench.items[:1], {"hay": bench.text}, ReaderLLM(bench.items), SMALL, out, fresh=True)
    assert res.ran == len(SMALL.cells())
    with pytest.raises(ValueError, match="rag need an embedder"):
        run_ablation(bench.items, {"hay": bench.text}, ReaderLLM(bench.items),
                     AblationGrid(systems=("rag", "react")), tmp_path / "e.csv")


def test_rerankers_and_semantic_cells_share_one_index(bench, tmp_path):
    class Oracle:
        name = "oracle"

        def score(self, query, passages):
            return [float(len(p)) for p in passages]

    asked = []

    def rerankers(name):
        asked.append(name)
        return Oracle() if name == "llm" else None

    class Counting(HashingEmbedder):
        chunk_batches = 0

        def encode(self, texts, **kw):
            Counting.chunk_batches += len(texts) > 1
            return super().encode(texts, **kw)

    grid = AblationGrid(chunk_sizes=(64,), top_ks=(1, 2), retrievers=("semantic",), rerankers=("none", "llm"),
                        systems=("retrieve",))
    res = run_ablation(bench.items, {"hay": bench.text}, ReaderLLM(bench.items), grid, tmp_path / "r.csv",
                       embedder=Counting(), rerankers=rerankers)
    assert res.ran == 4 * len(bench.items) and set(asked) == {"none", "llm"}
    assert Counting.chunk_batches == 1  # chunks embedded once for all four cells
    assert {r["rerank"] for r in res.rows} == {"none", "llm"}


# -- command line ------------------------------------------------------------------------

@pytest.fixture
def dataset(tmp_path, bench):
    (tmp_path / "hay.txt").write_text(bench.text, encoding="utf-8")
    save_jsonl(bench.items, tmp_path / "hay.jsonl")
    return tmp_path / "hay.jsonl"


def _main(argv, **kw):
    out, err = io.StringIO(), io.StringIO()
    return main(argv, stdout=out, stderr=err, **kw), out.getvalue(), err.getvalue()


def test_cli_dry_run_lists_cells(dataset):
    code, out, _ = _main([str(dataset), "--chunk-sizes", "64,128", "--top-ks", "1,2", "--max-steps", "2,4",
                          "--systems", "truncation,react", "--dry-run"], llm=ReaderLLM([]))
    assert code == 0
    assert "system=truncation chunk_size=64 top_k=1 max_steps=- retriever=- rerank=-" in out
    assert "system=react chunk_size=64 top_k=- max_steps=2 retriever=bm25 rerank=none" in out
    assert "8 cells x 6 questions = 48 evaluations" in out


def test_cli_end_to_end_resume_and_limit(dataset, bench, tmp_path, monkeypatch):
    def boom(name):
        raise AssertionError("embedder loaded")

    monkeypatch.setattr("dolphinmind.eval.ablation._build_embedder", boom)  # bm25-only grid needs none
    out_csv = tmp_path / "res" / "abl.csv"
    argv = [str(dataset), "--chunk-sizes", "64", "--top-ks", "2", "--max-steps", "4", "--n-boot", "30",
            "--out", str(out_csv)]
    code, out, err = _main(argv, llm=ReaderLLM(bench.items))
    assert code == 0, err
    assert "| retrieve | 64 | 2 | - | bm25 | none | 6 |" in out and "[1] " in err
    assert "12 evaluated, 0 resumed of 12" in err
    assert out_csv.with_suffix(".md").read_text().startswith("| system |")

    code, out, err = _main(argv + ["--quiet"], llm=ReaderLLM(bench.items))
    assert code == 0 and "0 evaluated, 12 resumed" in err and "[1]" not in err

    code, out, err = _main(argv + ["--limit", "2", "--quiet"], llm=ReaderLLM(bench.items))
    assert code == 0 and "| react | 64 | - | 4 | bm25 | none | 2 |" in out  # summary follows the question set
    with open(out_csv, newline="") as f:
        assert tuple(next(csv.reader(f))) == ABLATION_CSV_FIELDS


def test_cli_charts_follow_the_summary(dataset, bench, tmp_path):
    out_csv = tmp_path / "abl.csv"
    base = [str(dataset), "--systems", "truncation", "--top-ks", "1", "--n-boot", "20", "--quiet",
            "--out", str(out_csv)]
    code, _, err = _main(base + ["--chunk-sizes", "64,128"], llm=ReaderLLM(bench.items))
    assert code == 0, err
    code, _, err = _main(base + ["--chunk-sizes", "64", "--limit", "3", "--charts", str(tmp_path / "c"),
                                 "--chart-format", "svg", "--sig-metric", "exact"], llm=ReaderLLM(bench.items))
    assert code == 0, err
    with open(tmp_path / "c" / "accuracy_vs_tokens.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    # only this grid's cell on this run's questions, though the CSV holds more
    assert [(r["group"], r["n"]) for r in rows] == [("truncation cs=64 k=1", "3")] and "exact" in rows[0]
    assert (tmp_path / "c" / "accuracy_vs_tokens.svg").exists()


def test_cli_errors(dataset, tmp_path):
    code, _, err = _main([str(dataset), "--systems", "dolphinmind"], llm=ReaderLLM([]))
    assert code == 2 and "unknown system" in err
    code, _, err = _main([str(dataset), "--top-ks", "x"], llm=ReaderLLM([]))
    assert code == 2
    code, _, err = _main([str(dataset), "--types", "numeric", "--limit", "0"], llm=ReaderLLM([]))
    assert code == 2 and "no questions" in err
    out_csv = tmp_path / "f.csv"
    code, out, err = _main([str(dataset), "--systems", "truncation", "--chunk-sizes", "64", "--top-ks", "1",
                            "--max-errors", "1", "--quiet", "--n-boot", "20", "--out", str(out_csv)], llm=_Flaky(9))
    assert code == 1 and "rerun the same command to resume" in err
    assert len(read_results(out_csv)) == 1 and "incomplete" in out_csv.with_suffix(".md").read_text()


def test_script_help():
    res = subprocess.run([sys.executable, str(ROOT / "run_ablation.py"), "--help"],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0 and "--chunk-sizes" in res.stdout and "--fresh" in res.stdout


# -- paired significance against the best cell -------------------------------------------

def test_cell_label_and_best_cell():
    assert cell_label(("react", "128", "", "4", "bm25", "none")) == "react cs=128 steps=4 bm25"
    assert cell_label(("retrieve", "64", "3", "", "hybrid", "llm")) == "retrieve cs=64 k=3 hybrid rerank=llm"
    assert cell_label(("truncation", "64", "2", "", "", "")) == "truncation cs=64 k=2"
    vals = {"a": {1: 1.0, 2: 0.0}, "b": {1: 1.0, 2: 1.0}, "c": {1: None}}
    assert best_cell(vals, "fuzzy") == "b"
    assert best_cell({"a": {1: 300.0}, "b": {1: 100.0}}, "total_tokens") == "b"  # fewer tokens is better
    assert best_cell({"a": {1: None}}, "fuzzy") is None


def test_format_ablation_tests_cells_against_the_best(bench, tmp_path):
    res = run_ablation(bench.items, {"hay": bench.text}, ReaderLLM(bench.items), SMALL, tmp_path / "abl.csv")
    md = format_ablation(res, n_boot=50)
    head = next(ln for ln in md.splitlines() if ln.startswith("Paired significance"))
    assert head.startswith("Paired significance on fuzzy (%) against the best cell (")
    best = head.split("best cell (", 1)[1].split("), same", 1)[0]
    sig_rows = [ln for ln in md.splitlines() if f"| {best} | 6 |" in ln]  # "| <cell> | <best> | n |"
    assert len(sig_rows) == len(SMALL.cells()) - 1  # every other cell vs the best
    tokens = format_ablation(res, n_boot=50, sig_metric="total_tokens")
    assert "Paired significance on total_tokens against the best cell (" in tokens
    with pytest.raises(ValueError, match="unknown metric"):
        format_ablation(res, n_boot=10, sig_metric="vibes")

    one = AblationGrid(chunk_sizes=(64,), top_ks=(2,), systems=("truncation",))
    single = run_ablation(bench.items, {"hay": bench.text}, ReaderLLM(bench.items), one, tmp_path / "one.csv")
    assert "Paired significance" not in format_ablation(single, n_boot=20)


def test_significance_cli_on_saved_csvs(bench, tmp_path, dataset):
    from dolphinmind.eval.runner import main as eval_main
    from dolphinmind.eval.significance import main as sig_main

    abl = tmp_path / "abl.csv"
    run_ablation(bench.items, {"hay": bench.text}, ReaderLLM(bench.items), SMALL, abl)
    out, err = io.StringIO(), io.StringIO()
    assert sig_main([str(abl), "--n-boot", "100"], stdout=out, stderr=err) == 0, err.getvalue()
    assert "cells):" in out.getvalue() and "against" in out.getvalue() and "McNemar" in out.getvalue()

    ev = tmp_path / "eval.csv"
    eval_main([str(dataset), "--systems", "truncation,bm25", "--quiet", "--n-boot", "20", "--out", str(ev)],
              llm=ReaderLLM(bench.items), stdout=io.StringIO(), stderr=io.StringIO())
    out = io.StringIO()
    assert sig_main([str(ev), "--metric", "evidence_recall", "--n-boot", "100"], stdout=out) == 0
    text = out.getvalue()
    assert "on evidence_recall (2 systems)" in text and "| truncation | bm25 |" in text and "McNemar" not in text

    for argv, msg in [([str(ev), "--baseline", "react"], "baseline"),
                      ([str(tmp_path / "missing.csv")], "error"),
                      ([str(ev), "--alpha", "2"], "--alpha")]:
        err = io.StringIO()
        assert sig_main(argv, stdout=io.StringIO(), stderr=err) == 2 and msg in err.getvalue()
    lone = tmp_path / "lone.csv"
    lone.write_text("system,doc_id,id,fuzzy\nrag,d,q1,True\n")
    err = io.StringIO()
    assert sig_main([str(lone)], stdout=io.StringIO(), stderr=err) == 2 and "at least two" in err.getvalue()


def test_significance_script_help():
    res = subprocess.run([sys.executable, str(ROOT / "run_significance.py"), "--help"],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0 and "--baseline" in res.stdout and "--metric" in res.stdout
