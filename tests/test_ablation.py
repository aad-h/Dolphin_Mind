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
                                       format_ablation, main, read_results, run_ablation)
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
