"""Charts from eval / ablation CSVs: aggregation, Pareto front, data CSVs, plots and CLI (offline).

The rows here are hand-made fixtures, not results of any model.
"""

import csv
import io
import subprocess
import sys
from pathlib import Path

import pytest

from dolphinmind.eval import charts
from dolphinmind.eval.ablation import ABLATION_CSV_FIELDS
from dolphinmind.eval.charts import (TradeoffPoint, accuracy_by_type, accuracy_vs_tokens, chart_rows, main,
                                     pareto_front, write_charts)
from dolphinmind.eval.metrics import Estimate
from dolphinmind.eval.runner import CSV_FIELDS

ROOT = Path(__file__).resolve().parents[1]


def row(system, qid, type_, fuzzy, tokens, **kw):
    base = {f: "" for f in CSV_FIELDS}
    base.update(system=system, doc_id="d", id=qid, type=type_, gold="g", prediction="p", exact=str(fuzzy),
                fuzzy=str(fuzzy), f1="1.0" if fuzzy else "0.0", total_tokens=str(tokens))
    base.update(kw)
    return base


ROWS = [
    # truncation: cheap, 1/4 right
    row("truncation", "q1", "single_hop", True, 100), row("truncation", "q2", "single_hop", False, 100),
    row("truncation", "q3", "multi_hop", False, 100), row("truncation", "q4", "unanswerable", False, 100),
    # rag: same cost, 3/4 right -> dominates truncation
    row("rag", "q1", "single_hop", True, 100), row("rag", "q2", "single_hop", True, 100),
    row("rag", "q3", "multi_hop", False, 100), row("rag", "q4", "unanswerable", True, 100),
    # react: expensive, all right
    row("react", "q1", "single_hop", True, 900), row("react", "q2", "single_hop", True, 1100),
    row("react", "q3", "multi_hop", True, 1000), row("react", "q4", "unanswerable", True, 1000),
]


def est(mean, n=4):
    return Estimate(mean, mean, mean, n)


def test_accuracy_vs_tokens_means_cis_and_pareto():
    points = {p.group: p for p in accuracy_vs_tokens(ROWS, n_boot=200)}
    assert list(points) == ["truncation", "rag", "react"]
    assert points["rag"].accuracy.mean == pytest.approx(0.75)
    assert points["react"].tokens.mean == pytest.approx(1000)
    assert points["react"].tokens.lo < 1000 < points["react"].tokens.hi
    assert points["truncation"].tokens.lo == points["truncation"].tokens.hi == 100
    assert {g for g, p in points.items() if p.pareto} == {"rag", "react"}


def test_pareto_front_rules():
    a, b, c = TradeoffPoint("a", est(0.5), est(10)), TradeoffPoint("b", est(0.5), est(20)), \
        TradeoffPoint("c", est(0.9), est(20))
    tie = TradeoffPoint("tie", est(0.5), est(10))
    empty = TradeoffPoint("e", Estimate(float("nan"), float("nan"), float("nan"), 0), est(1))
    assert [p.group for p in pareto_front([c, b, a, empty])] == ["a", "c"]  # b dominated, cheapest first
    assert {p.group for p in pareto_front([a, tie])} == {"a", "tie"}  # equal points don't dominate each other
    assert pareto_front([]) == []


def test_accuracy_by_type_orders_types_and_skips_empty_metric():
    rows = ROWS + [row("react", "q5", "custom_type", True, 10), row("rag", "q5", "single_hop", True, 10,
                                                                   evidence_recall="")]
    table = accuracy_by_type(rows, n_boot=200)
    assert list(table["react"]) == ["single_hop", "multi_hop", "unanswerable", "custom_type"]
    assert table["truncation"]["single_hop"].mean == pytest.approx(0.5)
    er = accuracy_by_type(rows, metric="evidence_recall", n_boot=200)
    assert er["rag"]["single_hop"].n == 0  # all evidence_recall cells empty -> undefined, not zero


def test_python_bool_rows_from_eval_rows():
    rows = [{**r, "fuzzy": r["fuzzy"] == "True", "total_tokens": int(r["total_tokens"])} for r in ROWS]
    assert accuracy_vs_tokens(rows, n_boot=50)[1].accuracy.mean == pytest.approx(0.75)


def test_unknown_metric_rejected():
    with pytest.raises(ValueError):
        accuracy_vs_tokens(ROWS, metric="latency_s")
    with pytest.raises(ValueError):
        accuracy_by_type(ROWS, metric="tool_calls")


def test_write_charts_data_only(tmp_path):
    written = write_charts(ROWS, tmp_path / "c", plot=False, n_boot=100)
    assert [p.name for p in written] == ["accuracy_vs_tokens.csv", "accuracy_by_type.csv"]
    with open(written[0], newline="") as f:
        tradeoff = {r["group"]: r for r in csv.DictReader(f)}
    assert tradeoff["rag"]["fuzzy"] == "0.75" and tradeoff["rag"]["pareto"] == "True"
    assert tradeoff["truncation"]["pareto"] == "False" and tradeoff["react"]["tokens"] == "1000"
    with open(written[1], newline="") as f:
        by_type = list(csv.DictReader(f))
    assert {"group": "react", "type": "multi_hop", "n": "1", "fuzzy": "1", "fuzzy_lo": "1", "fuzzy_hi": "1"} \
        in by_type
    with pytest.raises(ValueError):
        write_charts(ROWS, tmp_path, fmt="gif", plot=False)


def test_write_charts_without_matplotlib(tmp_path, monkeypatch):
    monkeypatch.setattr(charts, "matplotlib_available", lambda: False)
    assert len(write_charts(ROWS, tmp_path, n_boot=50)) == 2  # default: data only, no error

    def missing():
        raise ImportError("charts need matplotlib: pip install matplotlib")

    monkeypatch.setattr(charts, "_pyplot", missing)
    with pytest.raises(ImportError, match="pip install matplotlib"):
        write_charts(ROWS, tmp_path, plot=True)


def _ablation_rows():
    out = []
    for cs, right in (("128", True), ("256", False)):
        for q in ("q1", "q2"):
            r = row("retrieve", q, "single_hop", right, int(cs))
            r.update(chunk_size=cs, top_k="3", max_steps="", retriever="bm25", rerank="none")
            out.append({f: r.get(f, "") for f in ABLATION_CSV_FIELDS})
    return out


def test_chart_rows_groups_ablation_by_cell():
    rows, key = chart_rows(_ablation_rows(), ABLATION_CSV_FIELDS)
    assert key == "cell"
    points = accuracy_vs_tokens(rows, key=key, n_boot=50)
    assert [p.group for p in points] == ["retrieve cs=128 k=3 bm25", "retrieve cs=256 k=3 bm25"]
    assert [p.pareto for p in points] == [True, False]
    assert chart_rows(ROWS, CSV_FIELDS)[1] == "system"


def _write(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@pytest.mark.parametrize("fmt", ["png", "svg"])
def test_plots(tmp_path, fmt):
    pytest.importorskip("matplotlib")
    written = write_charts(ROWS, tmp_path, fmt=fmt, n_boot=100)
    images = [p for p in written if p.suffix == f".{fmt}"]
    assert [p.name for p in images] == [f"accuracy_vs_tokens.{fmt}", f"accuracy_by_type.{fmt}"]
    for p in images:
        data = p.read_bytes()
        assert len(data) > 1000
        assert data.startswith(b"\x89PNG") if fmt == "png" else b"<svg" in data
    svg = (tmp_path / "accuracy_vs_tokens.svg").read_text() if fmt == "svg" else ""
    assert fmt != "svg" or ("react" in svg and "Pareto" in svg)


def test_plot_single_point_and_zero_tokens(tmp_path):
    pytest.importorskip("matplotlib")
    rows = [row("rag", "q1", "single_hop", True, 0)]  # zero tokens: linear x axis, not log
    assert (tmp_path / "accuracy_vs_tokens.png") in write_charts(rows, tmp_path, n_boot=10)


def test_cli_eval_csv(tmp_path):
    src = tmp_path / "res" / "agent_eval.csv"
    src.parent.mkdir()
    _write(src, ROWS, CSV_FIELDS)
    out, err = io.StringIO(), io.StringIO()
    assert main([str(src), "--n-boot", "50"], stdout=out, stderr=err) == 0
    listed = out.getvalue().split()
    assert str(tmp_path / "res" / "charts" / "accuracy_vs_tokens.csv") in listed
    assert all(Path(p).exists() for p in listed)


def test_cli_ablation_csv_and_metric(tmp_path):
    src = tmp_path / "ablation.csv"
    _write(src, _ablation_rows(), ABLATION_CSV_FIELDS)
    out = io.StringIO()
    assert main([str(src), "--out-dir", str(tmp_path / "figs"), "--metric", "exact", "--n-boot", "20"],
                stdout=out, stderr=io.StringIO()) == 0
    text = (tmp_path / "figs" / "accuracy_vs_tokens.csv").read_text()
    assert text.startswith("group,n,exact,") and "retrieve cs=256 k=3 bm25" in text


def test_cli_notes_missing_matplotlib(tmp_path, monkeypatch):
    src = tmp_path / "r.csv"
    _write(src, ROWS, CSV_FIELDS)
    monkeypatch.setattr(charts, "matplotlib_available", lambda: False)
    out, err = io.StringIO(), io.StringIO()
    assert main([str(src), "--n-boot", "10"], stdout=out, stderr=err) == 0
    assert len(out.getvalue().split()) == 2 and "matplotlib is not installed" in err.getvalue()


def test_cli_bad_input(tmp_path):
    err = io.StringIO()
    assert main([str(tmp_path / "missing.csv")], stdout=io.StringIO(), stderr=err) == 2
    bad = tmp_path / "bad.csv"
    _write(bad, [{"system": "rag", "type": "single_hop"}], ["system", "type"])
    assert main([str(bad)], stdout=io.StringIO(), stderr=err) == 2
    assert "lacks column(s): fuzzy, total_tokens" in err.getvalue()
    empty = tmp_path / "empty.csv"
    _write(empty, [], CSV_FIELDS)
    assert main([str(empty)], stdout=io.StringIO(), stderr=err) == 2
    garbled = tmp_path / "garbled.csv"
    _write(garbled, [row("rag", "q1", "single_hop", True, "lots")], CSV_FIELDS)
    assert main([str(garbled), "--out-dir", str(tmp_path / "g")], stdout=io.StringIO(), stderr=err) == 2


def test_script_entry_point(tmp_path):
    src = tmp_path / "r.csv"
    _write(src, ROWS, CSV_FIELDS)
    proc = subprocess.run([sys.executable, str(ROOT / "run_charts.py"), str(src), "--n-boot", "10"],
                          capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "charts" / "accuracy_by_type.csv").exists()
