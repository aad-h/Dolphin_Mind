"""Charts from saved eval or ablation results: accuracy vs tokens, accuracy by question type.

Both charts are built from a results CSV (``run_agent_eval.py`` or ``run_ablation.py`` output)
without rerunning anything::

    python run_charts.py results/agent_eval.csv                      # -> results/charts/*.png
    python run_charts.py results/ablation.csv --out-dir figs --format svg --metric exact

* ``accuracy_vs_tokens``: one point per system (or ablation cell), mean total tokens per question
  on x (log scale), accuracy on y, both with 95% bootstrap CIs. Points on the Pareto front (no other
  point is both cheaper and at least as accurate) are drawn filled and joined by a step line.
* ``accuracy_by_type``: grouped bars of accuracy per question type with 95% CI error bars.

Next to each chart the plotted numbers are written as a CSV, so the data is there even without
matplotlib, which is an optional dependency (``pip install matplotlib``); without it only the CSVs
are written. The aggregation functions here need nothing beyond numpy.

The charts plot whatever the CSV holds. Results from a scripted or fake model show that the pipeline
works, not how good any system is; say so wherever such a chart is shown.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, TextIO

from .dataset import QUESTION_TYPES
from .metrics import Estimate, bootstrap_ci
from ..scripts import prog

ACCURACY_METRICS = ("fuzzy", "exact", "f1", "evidence_recall")
FORMATS = ("png", "svg", "pdf")
_REQUIRED = frozenset({"system", "type", "total_tokens"})

Row = Mapping[str, Any]  # a CSV row, or EvalRow.to_dict()


def _value(v: Any) -> Optional[float]:
    """CSV cell -> float (``True``/``False`` -> 1/0); ``None`` for an empty cell."""
    if v is None or v == "":
        return None
    if v is True or v == "True":
        return 1.0
    if v is False or v == "False":
        return 0.0
    return float(v)


def group_rows(rows: Sequence[Row], key: str = "system") -> Dict[str, List[Row]]:
    """Rows by ``row[key]``, groups in order of first appearance."""
    out: Dict[str, List[Row]] = {}
    for r in rows:
        out.setdefault(str(r[key]), []).append(r)
    return out


@dataclass
class TradeoffPoint:
    """One system (or ablation cell): accuracy and mean tokens per question, both with CIs."""

    group: str
    accuracy: Estimate
    tokens: Estimate
    pareto: bool = False


def _ci(values: Sequence[Optional[float]], n_boot: int, seed: Optional[int]) -> Estimate:
    return bootstrap_ci([v for v in values if v is not None], n_boot=n_boot, seed=seed)


def pareto_front(points: Sequence[TradeoffPoint]) -> List[TradeoffPoint]:
    """Points no other point dominates (fewer or equal tokens and higher or equal accuracy, one strictly).

    Points without a defined accuracy or token mean are never on the front. Returned cheapest first.
    """
    ok = [p for p in points if p.accuracy.n and p.tokens.n]
    front = [p for p in ok if not any(
        q.tokens.mean <= p.tokens.mean and q.accuracy.mean >= p.accuracy.mean
        and (q.tokens.mean < p.tokens.mean or q.accuracy.mean > p.accuracy.mean) for q in ok)]
    return sorted(front, key=lambda p: (p.tokens.mean, -p.accuracy.mean))


def accuracy_vs_tokens(rows: Sequence[Row], *, metric: str = "fuzzy", key: str = "system", n_boot: int = 2000,
                       seed: Optional[int] = 0) -> List[TradeoffPoint]:
    """One :class:`TradeoffPoint` per group, with ``pareto`` set on the Pareto-optimal ones."""
    if metric not in ACCURACY_METRICS:
        raise ValueError(f"metric must be one of {', '.join(ACCURACY_METRICS)}")
    points = [TradeoffPoint(group, _ci([_value(r[metric]) for r in rs], n_boot, seed),
                            _ci([_value(r["total_tokens"]) for r in rs], n_boot, seed))
              for group, rs in group_rows(rows, key).items()]
    for p in pareto_front(points):
        p.pareto = True
    return points


def accuracy_by_type(rows: Sequence[Row], *, metric: str = "fuzzy", key: str = "system", n_boot: int = 2000,
                     seed: Optional[int] = 0) -> Dict[str, Dict[str, Estimate]]:
    """group -> {question type: accuracy}, types in :data:`QUESTION_TYPES` order (unknown types last)."""
    if metric not in ACCURACY_METRICS:
        raise ValueError(f"metric must be one of {', '.join(ACCURACY_METRICS)}")
    rank = {t: i for i, t in enumerate(QUESTION_TYPES)}
    out: Dict[str, Dict[str, Estimate]] = {}
    for group, rs in group_rows(rows, key).items():
        by_type = group_rows(rs, "type")
        out[group] = {t: _ci([_value(r[metric]) for r in by_type[t]], n_boot, seed)
                      for t in sorted(by_type, key=lambda t: (rank.get(t, len(rank)), t))}
    return out


# -- data files ----------------------------------------------------------------------

def _num(x: float) -> str:
    return "" if math.isnan(x) else f"{x:.6g}"


def write_tradeoff_csv(points: Sequence[TradeoffPoint], path: str | Path, metric: str = "fuzzy") -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", metric, f"{metric}_lo", f"{metric}_hi", "tokens", "tokens_lo", "tokens_hi",
                    "pareto"])
        for p in points:
            a, t = p.accuracy, p.tokens
            w.writerow([p.group, a.n, _num(a.mean), _num(a.lo), _num(a.hi), _num(t.mean), _num(t.lo), _num(t.hi),
                        p.pareto])


def write_by_type_csv(table: Mapping[str, Mapping[str, Estimate]], path: str | Path, metric: str = "fuzzy") -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "type", "n", metric, f"{metric}_lo", f"{metric}_hi"])
        for group, by_type in table.items():
            for t, e in by_type.items():
                w.writerow([group, t, e.n, _num(e.mean), _num(e.lo), _num(e.hi)])


# -- plotting (optional matplotlib) --------------------------------------------------

def _pyplot() -> Any:
    try:
        import matplotlib
    except ImportError as e:
        raise ImportError("charts need matplotlib: pip install matplotlib") from e
    matplotlib.use("Agg")  # files only, never a window
    import matplotlib.pyplot as plt
    return plt


def _label(metric: str) -> str:
    return {"fuzzy": "fuzzy accuracy", "exact": "exact accuracy", "f1": "token F1",
            "evidence_recall": "evidence recall"}.get(metric, metric) + " (%)"


def plot_accuracy_vs_tokens(points: Sequence[TradeoffPoint], path: str | Path, *, metric: str = "fuzzy",
                            title: str = "") -> Path:
    """Scatter with CI error bars on both axes; the Pareto front filled and joined. Returns ``path``."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    try:
        drawn = [p for p in points if p.accuracy.n and p.tokens.n]
        for p in drawn:
            x, y = p.tokens.mean, 100 * p.accuracy.mean
            ax.errorbar(x, y, xerr=[[x - p.tokens.lo], [p.tokens.hi - x]],
                        yerr=[[y - 100 * p.accuracy.lo], [100 * p.accuracy.hi - y]], fmt="o", capsize=3,
                        color="C0" if p.pareto else "C7", mfc="C0" if p.pareto else "white")
            ax.annotate(p.group, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        front = pareto_front(drawn)
        if len(front) > 1:
            ax.step([p.tokens.mean for p in front], [100 * p.accuracy.mean for p in front], where="post",
                    color="C0", alpha=0.4, linewidth=1)
        if drawn and min(p.tokens.lo for p in drawn) > 0:
            ax.set_xscale("log")
        ax.set_xlabel("mean total tokens per question")
        ax.set_ylabel(_label(metric))
        ax.set_ylim(-5, 105)
        ax.grid(True, alpha=0.3)
        ax.set_title(title or f"{_label(metric)} vs tokens (95% CIs; filled = Pareto front)", fontsize=10)
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)
    return Path(path)


def plot_accuracy_by_type(table: Mapping[str, Mapping[str, Estimate]], path: str | Path, *, metric: str = "fuzzy",
                          title: str = "") -> Path:
    """Grouped bars: question types on x, one bar per group, 95% CI error bars. Returns ``path``."""
    plt = _pyplot()
    rank = {t: i for i, t in enumerate(QUESTION_TYPES)}
    types = sorted({t for by_type in table.values() for t in by_type}, key=lambda t: (rank.get(t, len(rank)), t))
    groups = list(table)
    width = 0.8 / max(len(groups), 1)
    fig, ax = plt.subplots(figsize=(max(6.0, 1.2 * len(types) * max(1, len(groups)) ** 0.5), 5))
    try:
        for i, group in enumerate(groups):
            xs, ys, lo, hi = [], [], [], []
            for j, t in enumerate(types):
                e = table[group].get(t)
                if e is None or not e.n:
                    continue
                xs.append(j - 0.4 + width * (i + 0.5))
                ys.append(100 * e.mean)
                lo.append(100 * (e.mean - e.lo))
                hi.append(100 * (e.hi - e.mean))
            bars = ax.bar(xs, ys, width, yerr=[lo, hi], capsize=2, label=group, color=f"C{i % 10}")
            ax.bar_label(bars, labels=[f"{y:.0f}" for y in ys], fontsize=7, padding=2)  # so 0% is visible
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels([t.replace("_", " ") for t in types])
        ax.set_ylabel(_label(metric))
        ax.set_ylim(0, 112)
        ax.grid(True, axis="y", alpha=0.3)
        if groups:
            ax.legend(fontsize=8, ncol=min(len(groups), 4), loc="upper center", bbox_to_anchor=(0.5, -0.1),
                      frameon=False)
        ax.set_title(title or f"{_label(metric)} by question type (95% CIs)", fontsize=10)
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)
    return Path(path)


def write_charts(rows: Sequence[Row], out_dir: str | Path, *, metric: str = "fuzzy", key: str = "system",
                 fmt: str = "png", n_boot: int = 2000, seed: Optional[int] = 0,
                 plot: Optional[bool] = None) -> List[Path]:
    """Write both charts' data CSVs and, if matplotlib is importable (or ``plot`` is True), the charts.

    ``plot=None`` plots when matplotlib is installed, ``True`` raises ``ImportError`` without it, ``False``
    writes the CSVs only. Returns the written paths.
    """
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    points = accuracy_vs_tokens(rows, metric=metric, key=key, n_boot=n_boot, seed=seed)
    table = accuracy_by_type(rows, metric=metric, key=key, n_boot=n_boot, seed=seed)
    written = [out / "accuracy_vs_tokens.csv", out / "accuracy_by_type.csv"]
    write_tradeoff_csv(points, written[0], metric)
    write_by_type_csv(table, written[1], metric)
    if plot is None:
        plot = matplotlib_available()
    if plot:
        written.append(plot_accuracy_vs_tokens(points, out / f"accuracy_vs_tokens.{fmt}", metric=metric))
        written.append(plot_accuracy_by_type(table, out / f"accuracy_by_type.{fmt}", metric=metric))
    return written


def matplotlib_available() -> bool:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def chart_rows(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> tuple[List[Dict[str, Any]], str]:
    """Rows ready for :func:`write_charts` and the key to group them by.

    Ablation results (they have every ablation parameter column) are grouped by cell label, so each
    cell is a point; eval results by system.
    """
    from .ablation import PARAM_FIELDS, cell_label

    if set(PARAM_FIELDS) <= set(fields):
        return [{**r, "cell": cell_label([str(r[f]) for f in PARAM_FIELDS])} for r in rows], "cell"
    return [dict(r) for r in rows], "system"


def charts_for_run(rows: Sequence[Mapping[str, Any]], fields: Sequence[str], out_dir: str | Path, *,
                   metric: str = "fuzzy", fmt: str = "png", n_boot: int = 2000, seed: Optional[int] = 0,
                   stderr: TextIO = sys.stderr) -> List[Path]:
    """``--charts`` of the eval and ablation runners: write the charts, report what was written on
    ``stderr`` (and that only data was written without matplotlib). A metric that is not an accuracy
    falls back to ``fuzzy``. Returns the written paths."""
    metric = metric if metric in ACCURACY_METRICS else "fuzzy"
    rows, key = chart_rows(rows, fields)
    written = write_charts(rows, out_dir, metric=metric, key=key, fmt=fmt, n_boot=n_boot, seed=seed)
    what = "charts" if matplotlib_available() else "chart data (matplotlib not installed, no images)"
    print(f"wrote {what} to {out_dir}: {', '.join(p.name for p in written)}", file=stderr)
    return written


# -- command line --------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog("run_charts.py"),
        description="Accuracy-vs-tokens and accuracy-by-question-type charts (plus their data as CSV) from a "
                    "saved run_agent_eval.py or run_ablation.py CSV. Plotting needs matplotlib.",
    )
    p.add_argument("csv", help="results CSV (system x question, or ablation cell x question)")
    p.add_argument("--out-dir", help="where to write the charts (default: charts/ next to the CSV)")
    p.add_argument("--metric", choices=ACCURACY_METRICS, default="fuzzy", help="accuracy measure (default: fuzzy)")
    p.add_argument("--format", choices=FORMATS, default="png", help="image format (default: png)")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default: 2000)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    return p


def main(argv: Optional[List[str]] = None, *, stdout: TextIO = sys.stdout, stderr: TextIO = sys.stderr) -> int:
    """Write the charts for a results CSV. Returns 0 on success (also when only the CSVs could be
    written for lack of matplotlib), 2 on bad input."""
    args = build_parser().parse_args(argv)
    try:
        with open(args.csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or ())
            rows: List[Dict[str, Any]] = list(reader)
    except (OSError, UnicodeDecodeError) as e:
        print(f"error: {e}", file=stderr)
        return 2
    if missing := (_REQUIRED | {args.metric}) - set(fields):
        print(f"error: {args.csv} lacks column(s): {', '.join(sorted(missing))}", file=stderr)
        return 2
    if not rows:
        print(f"error: {args.csv} has no rows", file=stderr)
        return 2
    rows, key = chart_rows(rows, fields)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.csv).parent / "charts"
    try:
        written = write_charts(rows, out_dir, metric=args.metric, key=key, fmt=args.format, n_boot=args.n_boot,
                               seed=args.seed)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=stderr)
        return 2
    for path in written:
        print(path, file=stdout)
    if not matplotlib_available():
        print("note: matplotlib is not installed, so only the chart data was written (pip install matplotlib)",
              file=stderr)
    return 0
