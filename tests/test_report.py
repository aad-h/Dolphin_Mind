"""REPORT.md generation from eval / ablation CSVs: real vs placeholder marking, tables, figures, CLI.

The rows here are hand-made fixtures, not results of any model.
"""

import csv
import io
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from dolphinmind.eval import report
from dolphinmind.eval.ablation import ABLATION_CSV_FIELDS
from dolphinmind.eval.manifest import RunRecord, TokenUsage, manifest_path, write_manifest
from dolphinmind.eval.report import (PENDING, breakdown_table, build_report, load_results, main, rerun_command,
                                     summary_table)
from dolphinmind.eval.runner import CSV_FIELDS

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 1, 2)


def row(system, qid, type_, fuzzy, tokens=100, fields=CSV_FIELDS, **kw):
    base = {f: "" for f in fields}
    base.update(system=system, doc_id="d", id=qid, type=type_, gold="blue", prediction="blue" if fuzzy else "red",
                exact=str(fuzzy), fuzzy=str(fuzzy), f1="1.0" if fuzzy else "0.0", evidence_recall="1.0",
                seen_recall="1.0", total_tokens=str(tokens), tool_calls="0", latency_s="0.1", difficulty="easy")
    base.update(kw)
    return base


EVAL_ROWS = [
    row("truncation", "q1", "single_hop", True), row("truncation", "q2", "multi_hop", False, seen_recall="0.0",
                                                     evidence_recall="0.0"),
    row("truncation", "q3", "unanswerable", False, difficulty="medium"),
    row("bm25", "q1", "single_hop", True, 50), row("bm25", "q2", "multi_hop", True, 50),
    row("bm25", "q3", "unanswerable", True, 50, difficulty="medium"),
]


def ablation_row(chunk, qid, fuzzy):
    return row("retrieve", qid, "single_hop", fuzzy, fields=ABLATION_CSV_FIELDS, chunk_size=str(chunk), top_k="2",
               retriever="bm25", rerank="none")


ABLATION_ROWS = [ablation_row(c, q, ok) for c, q, ok in
                 [(64, "q1", True), (64, "q2", True), (128, "q1", True), (128, "q2", False)]]


def write_csv(path, rows, fields=CSV_FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture
def eval_csv(tmp_path):
    return write_csv(tmp_path / "results" / "agent_eval.csv", EVAL_ROWS)


@pytest.fixture
def ablation_csv(tmp_path):
    return write_csv(tmp_path / "results" / "ablation.csv", ABLATION_ROWS, ABLATION_CSV_FIELDS)


def real(path, model="gpt-4o-mini", **settings):
    write_manifest(path, "eval", RunRecord("openai", model, True, datasets=["data/h.jsonl"], settings=settings))


def fake(path, kind="eval", **settings):
    write_manifest(path, kind, RunRecord("ScriptedLLM", datasets=["data/h.jsonl"], settings=settings))


# -- loading and real-model detection ----------------------------------------------------

def test_load_detects_kind_and_provenance(eval_csv, ablation_csv):
    ev = load_results(eval_csv)
    assert not ev.ablation and ev.groups == ["truncation", "bm25"] and ev.n_questions == 3
    assert not ev.real and ev.source == "not recorded" and ev.status.startswith(PENDING)
    ab = load_results(ablation_csv)
    assert ab.ablation and ab.key == "cell" and ab.groups == ["retrieve cs=64 k=2 bm25", "retrieve cs=128 k=2 bm25"]

    real(eval_csv)
    ev = load_results(eval_csv)
    assert ev.real and ev.source == "openai:gpt-4o-mini" and ev.status == "real model" and ev.reason == ""
    fake(eval_csv)
    ev = load_results(eval_csv)
    assert not ev.real and "ScriptedLLM, which is not a real model" in ev.reason

    stated = load_results(ablation_csv, stated_model="llama-3-8b")  # no manifest: the --model claim counts
    assert stated.real and "stated with --model" in stated.source
    real(eval_csv)
    assert load_results(eval_csv, stated_model="other").source == "openai:gpt-4o-mini"  # a manifest wins

    manifest_path(eval_csv).write_text("{broken")
    broken = load_results(eval_csv, stated_model="m")
    assert not broken.real and broken.manifest_error and "unreadable" in broken.reason


def test_load_rejects_unusable_csvs(tmp_path):
    with pytest.raises(ValueError, match="lacks column"):
        load_results(write_csv(tmp_path / "x.csv", [{"system": "a"}], ["system"]))
    with pytest.raises(ValueError, match="no rows"):
        load_results(write_csv(tmp_path / "y.csv", []))
    with pytest.raises(ValueError):
        load_results(tmp_path / "missing.csv")


# -- tables ------------------------------------------------------------------------------

def test_summary_and_breakdown_tables():
    table = summary_table(EVAL_ROWS, n_boot=50)
    assert table.splitlines()[0].startswith("| system | n | exact | fuzzy |")
    assert "| bm25 | 3 | 100.0 [100.0, 100.0] |" in table and "cost_usd" not in table
    assert "cost_usd" in summary_table([{**r, "cost_usd": "0.001"} for r in EVAL_ROWS], n_boot=50)

    by_type = breakdown_table(EVAL_ROWS, "type", report.QUESTION_TYPES, n_boot=50)
    assert by_type.splitlines()[0] == "| system | single_hop | multi_hop | unanswerable |"
    assert "| truncation | 100.0 [100.0, 100.0] (1) | 0.0 [0.0, 0.0] (1) | 0.0 [0.0, 0.0] (1) |" in by_type
    assert breakdown_table([{**r, "difficulty": ""} for r in EVAL_ROWS], "difficulty", report.DIFFICULTIES) == ""


# -- the report --------------------------------------------------------------------------

def test_template_without_results_marks_everything_pending(tmp_path):
    text = build_report([], tmp_path / "REPORT.md", today=TODAY)
    assert text.startswith("# DolphinMind evaluation report") and "2026-01-02" in text
    assert "**Status: not final.** No system comparison or ablation results were given." in text
    assert text.count(f"**{PENDING.capitalize()}.** No") == 2
    assert "## Limitations" in text and "## Still to run" in text
    assert "- [ ] `python run_agent_eval.py" in text and "- [ ] `python run_ablation.py" in text
    assert "|---|" not in text  # no numbers at all


def test_scripted_results_are_marked_and_get_rerun_commands(tmp_path, eval_csv, ablation_csv):
    fake(eval_csv, systems=["truncation", "bm25"], search_retriever="bm25")
    fake(ablation_csv, "ablation", systems=["retrieve"], chunk_sizes=[64, 128], top_ks=[2])
    results = [load_results(eval_csv), load_results(ablation_csv)]
    text = build_report(results, tmp_path / "REPORT.md", n_boot=50, today=TODAY)
    assert "2 of 2 result file(s) are not from a recorded real-model run" in text
    assert text.count("This CSV was made with ScriptedLLM, which is not a real model") == 2
    assert "| `results/agent_eval.csv` | eval | ScriptedLLM | 3 | 2 |" in text
    assert "### System comparison: `results/agent_eval.csv`" in text and "### Ablation: `results/ablation.csv`" in text
    assert "**Fuzzy accuracy (%) by question type**" in text and "**Fuzzy accuracy (%) by difficulty**" in text
    assert "| cell | n | wrong |" in text and "| truncation | 3 | 2 |" in text  # errors, labelled per kind
    assert "**Paired significance on fuzzy**" in text
    assert "against the best cell, retrieve cs=64 k=2 bm25" in text
    assert ("`python run_agent_eval.py data/h.jsonl --backend openai --model MODEL --systems truncation,bm25 "
            "--search-retriever bm25 --out ") in text
    assert "run_ablation.py data/h.jsonl --backend openai --model MODEL --systems retrieve --chunk-sizes 64,128 " \
           "--top-ks 2 --out " in text and text.count("--fresh") == 1
    assert "as few as 2 questions per cell" in text and "as few as 3 questions per system" in text


def test_real_results_make_a_final_report(tmp_path, eval_csv, ablation_csv):
    real(eval_csv)
    write_manifest(ablation_csv, "ablation", RunRecord("openai", "gpt-4o-mini", True))
    text = build_report([load_results(eval_csv), load_results(ablation_csv)], tmp_path / "REPORT.md", n_boot=50,
                        baseline="truncation")
    assert "**Status: final numbers.** Every result below comes from a real-model run (openai:gpt-4o-mini)." in text
    assert PENDING not in text and "## Still to run" not in text
    assert "**Paired significance on fuzzy against truncation**" in text


def test_real_eval_alone_still_asks_for_the_ablation(tmp_path, eval_csv):
    real(eval_csv)
    text = build_report([load_results(eval_csv)], tmp_path / "REPORT.md", n_boot=50)
    assert "**Status: not final.** No ablation results were given." in text
    assert "This CSV was made" not in text and "- [ ] `python run_ablation.py" in text
    assert "- [ ] `python run_agent_eval.py" not in text


def test_mixed_models_and_errors_become_limitations(tmp_path, eval_csv):
    rows = EVAL_ROWS + [row("bm25", "q4", "single_hop", False, error="HTTP 500", prediction="[error]")]
    write_csv(eval_csv, rows)
    write_manifest(eval_csv, "eval", RunRecord("openai", "a", True))
    write_manifest(eval_csv, "eval", RunRecord("openai", "b", True), append=True)
    res = load_results(eval_csv)
    assert res.real and res.status == "real model (mixed models)"
    bullets = report.limitations([res])
    assert any("more than one backend or model (openai:a, openai:b)" in b for b in bullets)
    assert any("1 backend error(s)" in b for b in bullets)


def test_setup_shows_spend_and_flags_estimated_tokens(tmp_path, eval_csv, ablation_csv):
    write_manifest(eval_csv, "eval", RunRecord("openai", "m", True, usage=TokenUsage(6, 1200, 34, cost_usd=0.0123)))
    write_manifest(ablation_csv, "ablation", RunRecord("ScriptedLLM", usage=TokenUsage(4, 90, 10, True, 4)))
    ev, ab = load_results(eval_csv), load_results(ablation_csv)
    assert ev.spend == "6 calls, 1,234 tokens, $0.0123"
    assert ab.spend == "4 calls, 100 tokens (estimated)"
    text = build_report([ev, ab], tmp_path / "REPORT.md", n_boot=50, today=TODAY)
    assert "| backend / model | questions | systems or cells | spend | status |" in text
    assert "| 6 calls, 1,234 tokens, $0.0123 | real model |" in text
    assert "Recorded spend across these files: 10 LLM calls, 1,334 tokens (some estimated)." in text  # cost: partial
    bullets = report.limitations([ev, ab])
    assert any("ablation.csv: token counts for 4 of 4 LLM calls are estimated" in b for b in bullets)
    assert not any("agent_eval.csv: token counts" in b for b in bullets)

    write_manifest(ablation_csv, "ablation", RunRecord("openai", "m", True), append=True)  # an older record
    assert load_results(ablation_csv).spend == "4 calls, 100 tokens (estimated); some runs unrecorded"
    manifest_path(ablation_csv).unlink()
    assert load_results(ablation_csv).spend == "not recorded"
    write_manifest(ablation_csv, "ablation", RunRecord("openai", "m", True, usage=TokenUsage(1, 5, 5, cost_usd=1.0)))
    text = build_report([ev, load_results(ablation_csv)], tmp_path / "REPORT.md", n_boot=50, today=TODAY)
    assert "Recorded spend across these files: 7 LLM calls, 1,244 tokens and $1.0123." in text


def test_figures_are_written_and_linked_relative_to_the_report(tmp_path, eval_csv, monkeypatch):
    fake(eval_csv)
    out = tmp_path / "docs" / "REPORT.md"
    res = load_results(eval_csv)
    text = build_report([res], out, fig_dir=tmp_path / "docs" / "figs", n_boot=50)
    if report.matplotlib_available():
        assert "![accuracy vs tokens (needs real-model run: pipeline check only)](figs/agent_eval/" \
               "accuracy_vs_tokens.png)" in text
        assert (tmp_path / "docs" / "figs" / "agent_eval" / "accuracy_by_type.png").exists()
    monkeypatch.setattr("dolphinmind.eval.charts.matplotlib_available", lambda: False)
    text = build_report([res], out, fig_dir=tmp_path / "docs" / "figs", n_boot=50)
    assert "Chart data (matplotlib is not installed, so no images): [accuracy_vs_tokens.csv]" \
           "(figs/agent_eval/accuracy_vs_tokens.csv)" in text

    twin = write_csv(tmp_path / "other" / "agent_eval.csv", EVAL_ROWS)  # same file name: separate folders
    build_report([res, load_results(twin)], out, fig_dir=tmp_path / "docs" / "figs", n_boot=50)
    assert (tmp_path / "docs" / "figs" / "agent_eval_2" / "accuracy_vs_tokens.csv").exists()


def test_rerun_command_without_a_manifest_uses_the_systems_in_the_csv(eval_csv, ablation_csv):
    assert "DATASET.jsonl --backend openai --model MODEL --systems truncation,bm25 --out " in \
           rerun_command(load_results(eval_csv))
    assert rerun_command(load_results(ablation_csv)).endswith("ablation.csv --fresh")


def test_bad_metric_is_refused(tmp_path):
    with pytest.raises(ValueError):
        build_report([], tmp_path / "R.md", metric="f1")


# -- command line ------------------------------------------------------------------------

def _main(argv):
    out, err = io.StringIO(), io.StringIO()
    return main(argv, stdout=out, stderr=err, today=TODAY), out.getvalue(), err.getvalue()


def test_cli_writes_report_and_figures(tmp_path, eval_csv, ablation_csv):
    fake(eval_csv)
    out = tmp_path / "REPORT.md"
    code, stdout, err = _main([str(eval_csv), str(ablation_csv), "--out", str(out), "--n-boot", "30"])
    assert code == 0, err
    assert "2 section(s) marked 'needs real-model run'" in stdout
    text = out.read_text()
    assert "| `results/ablation.csv` | ablation | not recorded |" in text
    assert (tmp_path / "report_figures" / "ablation" / "accuracy_by_type.csv").exists()

    code, stdout, _ = _main([str(ablation_csv), "--out", str(out), "--model", "llama-3-8b", "--no-figures",
                             "--title", "Week 3"])
    assert code == 0 and out.read_text().startswith("# Week 3") and "![" not in out.read_text()
    assert "llama-3-8b (stated with --model, no manifest)" in out.read_text()

    code, stdout, _ = _main(["--out", str(tmp_path / "t" / "REPORT.md")])
    assert code == 0 and "template (no results given)" in stdout
    assert not (tmp_path / "t" / "report_figures").exists()


def test_cli_bad_input(tmp_path, eval_csv):
    code, _, err = _main([str(tmp_path / "nope.csv")])
    assert code == 2 and "error:" in err
    manifest_path(eval_csv).write_text("not json")
    code, _, err = _main([str(eval_csv), "--out", str(tmp_path / "R.md"), "--no-figures"])
    assert code == 0 and "treating agent_eval.csv as unverified" in err


def test_script_help():
    out = subprocess.run([sys.executable, str(ROOT / "run_report.py"), "--help"], capture_output=True, text=True,
                         cwd=ROOT, timeout=60)
    assert out.returncode == 0 and "usage: run_report.py" in out.stdout and "--model" in out.stdout


def test_committed_report_is_the_current_template():
    """REPORT.md in the repo is ``run_report.py`` with no inputs; regenerate it when the template changes."""
    committed = (ROOT / "REPORT.md").read_text(encoding="utf-8").splitlines()
    fresh = build_report([], ROOT / "REPORT.md").splitlines()
    assert len(committed) == len(fresh)
    for a, b in zip(committed, fresh):
        if not a.startswith("_Generated by `run_report.py` on "):  # the date differs
            assert a == b
    assert not any("|---|" in line for line in committed)  # no numbers until real-model runs exist


# -- repeated runs -------------------------------------------------------------------------

# hand-made: bm25 gets q1 right in both runs and q2 in one of two; truncation never gets q2
REPEAT_ROWS = [row(s, q, "single_hop", ok, repeat=str(r)) for s, q, r, ok in [
    ("truncation", "q1", 0, True), ("truncation", "q2", 0, False), ("bm25", "q1", 0, True), ("bm25", "q2", 0, True),
    ("truncation", "q1", 1, True), ("truncation", "q2", 1, False), ("bm25", "q1", 1, True), ("bm25", "q2", 1, False),
]]


def test_summary_table_counts_questions_and_adds_run_spread_for_repeated_rows():
    table = summary_table(REPEAT_ROWS, n_boot=100)
    assert "fuzzy run sd (min-max)" in table.splitlines()[0]
    bm25 = next(line for line in table.splitlines() if line.startswith("| bm25 |"))
    cells = [c.strip() for c in bm25.split("|")]
    assert cells[2] == "2"  # questions, not 4 question-runs
    assert cells[4].startswith("75.0")  # fuzzy: mean of per-question means (1.0 and 0.5)
    assert cells[-2] == "35.4 (50.0-100.0)"  # run 0: 100%, run 1: 50%
    trunc = next(line for line in table.splitlines() if line.startswith("| truncation |"))
    assert trunc.split("|")[-2].strip() == "0.0 (50.0-50.0)"
    # single-run rows (no repeat column values) keep the old layout
    assert "run sd" not in summary_table(EVAL_ROWS, n_boot=100)


def test_report_section_for_repeated_runs(tmp_path):
    path = write_csv(tmp_path / "rep.csv", REPEAT_ROWS)
    real(path)
    res = load_results(path)
    assert res.repeats == 2 and res.n_questions == 2
    section = report.results_section(res, tmp_path, n_boot=100)
    assert "2 runs per question" in section and "paired bootstrap of per-question means over runs" in section
    assert "McNemar" not in section
    notes = report.limitations([res])
    assert any("run-to-run variation of the model, but" in n for n in notes)
    assert any("as few as 2 questions per system" in n for n in notes)  # counted per question, not per row
    assert load_results(write_csv(tmp_path / "one.csv", EVAL_ROWS)).repeats == 1
