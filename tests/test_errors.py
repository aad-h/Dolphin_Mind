"""Error analysis: classification rules, breakdown table and CLI (scripted models, offline)."""

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from dolphinmind.eval.errors import CATEGORIES, classify, error_breakdown, format_errors, format_examples, main

ROOT = Path(__file__).resolve().parents[1]


def row(**kw):
    base = {"system": "react", "doc_id": "d", "id": "q1", "type": "single_hop", "gold": "Tuholm",
            "prediction": "Varrow", "exact": "False", "fuzzy": "False", "evidence_recall": "0.0", "error": "",
            "seen_recall": "1.0", "dropped_citations": "", "stopped": "answered"}
    return {**base, **kw}


UNANSWERABLE = dict(type="unanswerable", gold="not found", evidence_recall="", seen_recall="")


@pytest.mark.parametrize("kw, category", [
    (dict(fuzzy="True"), None),
    (dict(fuzzy=True), None),  # EvalRow.to_dict() keeps Python types
    (dict(prediction="[error]", error="HTTP 503", seen_recall=""), "backend_error"),
    (dict(UNANSWERABLE, prediction="[error]", error="HTTP 503"), "backend_error"),
    (dict(prediction="not found", stopped="parse_errors", seen_recall="0.0"), "format_error"),
    (dict(dropped_citations="99"), "hallucinated_citation"),
    (dict(dropped_citations="99", seen_recall="0.0"), "hallucinated_citation"),
    (dict(prediction="not found", dropped_citations="99"), "wrong_abstention"),  # claimed nothing
    (dict(UNANSWERABLE), "false_answer"),
    (dict(seen_recall="0.5"), "retrieval_miss"),
    (dict(seen_recall=0.0, prediction="not found"), "retrieval_miss"),  # abstaining was the honest answer
    (dict(prediction="The document does not say."), "wrong_abstention"),
    (dict(), "wrong_answer"),
    # files without seen_recall: single-pass systems cite all they saw, agents may have seen more
    (dict(seen_recall="", system="rag"), "retrieval_miss"),
    (dict(seen_recall="", system="rag", evidence_recall="1.0"), "wrong_answer"),
    (dict(seen_recall="", evidence_recall="1.0"), "wrong_answer"),
    (dict(seen_recall="", evidence_recall="0.5"), "unclassified"),
])
def test_classify(kw, category):
    assert classify(row(**kw)) == category
    assert category is None or category in CATEGORIES


def test_metric_decides_what_is_wrong():
    r = row(fuzzy="True", exact="False")
    assert classify(r) is None and classify(r, "exact") == "wrong_answer"


ROWS = [
    row(id="q1", type="multi_hop", seen_recall="0.5"),
    row(id="q2"),
    row(id="q3", prediction="not found"),
    row(id="q4", fuzzy="True"),
    row(id="q1", system="rag", fuzzy="True"),
]


def test_breakdown_and_table():
    b = error_breakdown(ROWS)
    assert list(b) == [("react",), ("rag",)]
    assert (b[("react",)].n, b[("react",)].wrong) == (4, 3) and (b[("rag",)].n, b[("rag",)].wrong) == (1, 0)
    lines = format_errors(b).splitlines()
    assert lines[0].startswith("| system | n | wrong | backend_error |") and "unclassified" not in lines[0]
    assert lines[2] == "| react | 4 | 3 | 0 | 0 | 0 | 0 | 1 (33%) | 1 (33%) | 1 (33%) |"
    assert lines[3] == "| rag | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |"

    typed = error_breakdown(ROWS, by_type=True)
    assert list(typed) == [("react", "single_hop"), ("react", "multi_hop"), ("rag", "single_hop")]
    assert format_errors(typed).startswith("| system | type | n |")
    assert "unclassified" in format_errors(error_breakdown([row(seen_recall="")]))
    assert format_errors({}) == ""


def test_examples_are_capped_per_category():
    text = format_examples([row(id=f"q{i}") for i in range(5)] + [row(id="e", error="HTTP 503")], 2)
    assert text.splitlines()[:2] == ["backend_error:", "- react d/e (single_hop): gold 'Tuholm', error: HTTP 503"]
    assert text.count("got 'Varrow'") == 2
    assert format_examples([row(fuzzy="True")], 2) == ""


# -- on real eval output -----------------------------------------------------------------

def test_categories_from_an_actual_agent_run():
    """A scripted agent that fails in a different, known way on each question."""
    pytest.importorskip("faiss")
    from dolphinmind.eval import EvalConfig, generate, run_eval
    from dolphinmind.evaluation import make_haystack

    bench = generate(make_haystack(3_000), n_questions=5, types=["single_hop"], seed=1, doc_id="hay")
    want = ["retrieval_miss", "wrong_abstention", "wrong_answer", "hallucinated_citation", "format_error"]
    mode = {it.question: (w, it) for it, w in zip(bench.items, want)}

    class Clumsy:
        def chat(self, messages):
            how, item = mode[messages[1]["content"].removeprefix("Question: ")]
            if how == "format_error":
                return "no JSON here"
            if len(messages) == 2:
                pattern = "zzz-no-match" if how == "retrieval_miss" else re.escape(item.evidence[0])
                return json.dumps({"tool": "grep", "args": {"pattern": pattern}})
            return json.dumps({"answer": "not found" if how in want[:2] else "Nobody",
                               "citations": [99999] if how == "hallucinated_citation" else []})

    run = run_eval(bench.items, {"hay": bench.text}, Clumsy(), ["react"], EvalConfig(chunk_size=128, overlap=32))
    assert [classify(r.to_dict()) for r in run.rows] == want


def test_eval_summary_breaks_down_wrong_answers():
    from dolphinmind.eval import EvalRun, format_comparison
    from dolphinmind.eval.dataset import EvalItem
    from dolphinmind.eval.metrics import score_question
    from dolphinmind.eval.runner import EvalRow

    item = EvalItem("q1", "Where?", "Tuholm", "single_hop", ["Ann was born in Tuholm."])

    def scored(system, prediction, shown):
        return EvalRow(score_question(item, prediction, shown, system=system, seen_chunks=shown))

    run = EvalRun([scored("react", "Varrow", item.evidence), scored("truncation", "not found", ["Bob sells salt."])])
    md = format_comparison(run, n_boot=20)
    table = md.split("Wrong answers (fuzzy) by cause")[1].splitlines()[2:]
    assert table[2] == "| truncation | 1 | 1 | 0 | 0 | 0 | 0 | 1 (100%) | 0 | 0 |"  # canonical system order
    assert table[3] == "| react | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 (100%) |"
    assert "Wrong answers (exact)" in format_comparison(run, n_boot=20, sig_metric="exact")

    perfect = EvalRun([scored("react", "Tuholm", item.evidence)])
    assert "Wrong answers" not in format_comparison(perfect, n_boot=20)


# -- command line ------------------------------------------------------------------------

def _write(path, rows, fields=None):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return str(path)


def _main(*argv):
    out, err = io.StringIO(), io.StringIO()
    return main(list(argv), stdout=out, stderr=err), out.getvalue(), err.getvalue()


def test_cli_table_examples_and_labelled_csv(tmp_path):
    path, labelled = _write(tmp_path / "e.csv", ROWS), tmp_path / "new" / "errors.csv"
    code, out, err = _main(path, "--by-type", "--examples", "1", "--out", str(labelled))
    assert code == 0 and "| react | multi_hop | 1 | 1 |" in out and "wrong_abstention:\n- react d/q3" in out
    assert "wrote 3 wrong answers" in err
    with open(labelled, newline="") as f:
        assert [(r["id"], r["error_type"]) for r in csv.DictReader(f)] == [
            ("q1", "retrieval_miss"), ("q2", "wrong_answer"), ("q3", "wrong_abstention")]


def test_cli_groups_ablation_files_by_cell(tmp_path):
    cells = [{**row(), "chunk_size": cs, "top_k": "", "max_steps": "4", "retriever": "bm25", "rerank": "none"}
             for cs in ("64", "128")]
    code, out, _ = _main(_write(tmp_path / "a.csv", cells))
    assert code == 0 and "| react cs=64 steps=4 bm25 | 1 | 1 |" in out and "| react cs=128 steps=4 bm25 |" in out


def test_cli_bad_input(tmp_path):
    assert _main(str(tmp_path / "missing.csv"))[0] == 2
    code, _, err = _main(_write(tmp_path / "x.csv", ROWS, fields=["system", "id", "fuzzy"]))
    assert code == 2 and "lacks column(s): doc_id" in err
    code, _, err = _main(_write(tmp_path / "empty.csv", [], fields=list(ROWS[0])))
    assert code == 2 and "no rows" in err


def test_script_entry_point(tmp_path):
    path = _write(tmp_path / "e.csv", ROWS)
    r = subprocess.run([sys.executable, "run_error_analysis.py", path], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "| react | 4 | 3 |" in r.stdout
