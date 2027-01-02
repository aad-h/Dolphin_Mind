"""Paired significance tests between systems evaluated on the same questions.

Two systems answering the same questions give *paired* observations, so the right question is
"is the per-question difference reliably non-zero?", not "do the two CIs overlap?" (overlapping
95% CIs can still hide a significant paired difference).

* :func:`paired_bootstrap` resamples questions (keeping each pair together) to get a CI for the
  mean difference ``a - b`` and a two-sided p-value from the null-centred bootstrap
  distribution. Works for any metric (accuracy, F1, tokens, latency).
* :func:`mcnemar_exact` is the exact (binomial) McNemar test on the discordant pairs of a
  binary metric: questions only ``a`` got right vs questions only ``b`` got right.
* :func:`compare_systems` runs both on every pair of systems (or each system against a
  baseline), aligned on a question key, and applies a Holm–Bonferroni correction across the
  comparisons; :func:`format_significance` renders a markdown table.

Questions missing from either system, or where the metric is undefined (``None``) for
either, are dropped from that pair, so ``n`` can differ between comparisons. When a question
was answered several times (repeated runs), :func:`values_by_system` averages its runs, and
McNemar is skipped for a pair whose values are then no longer all 0/1 (the paired bootstrap
of the per-question mean still applies).

Saved results can be re-tested without rerunning anything::

    python run_significance.py results/agent_eval.csv --baseline truncation
    python run_significance.py results/ablation.csv --metric evidence_recall   # cells vs the best cell
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

import numpy as np

from ..scripts import prog
from .metrics import METRICS

BINARY_METRICS = frozenset({"exact", "fuzzy"})
LOWER_IS_BETTER = frozenset({"tool_calls", "total_tokens", "latency_s", "cost_usd"})
_PCT = frozenset({"exact", "fuzzy", "f1", "evidence_recall", "citation_precision"})

Values = Mapping[Any, Optional[float]]  # question key (any hashable) -> metric value


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts.

    Under the null each discordant question is equally likely to favour either system, so
    ``min(a_only, b_only)`` is Binomial(n, 0.5). Returns 1.0 when there are no discordant pairs.
    """
    if a_only < 0 or b_only < 0:
        raise ValueError("discordant counts must be non-negative")
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1))
    return min(1.0, 2 * tail / 2 ** n)  # exact integer arithmetic, then one division


@dataclass
class BootstrapDiff:
    """Mean paired difference ``a - b`` with a percentile-bootstrap CI and two-sided p-value."""

    diff: float
    lo: float
    hi: float
    p: float
    n: int


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10000,
    confidence: float = 0.95,
    seed: Optional[int] = 0,
) -> BootstrapDiff:
    """Paired bootstrap of the mean difference between aligned value lists ``a`` and ``b``.

    The p-value counts resampled means at least as far from the observed mean as the observed
    mean is from zero (the bootstrap distribution shifted to the null), with add-one smoothing
    so it is never exactly 0.
    """
    if len(a) != len(b):
        raise ValueError("a and b must have the same length (paired observations)")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    if n == 0:
        nan = float("nan")
        return BootstrapDiff(nan, nan, nan, nan, 0)
    point = float(d.mean())
    if np.all(d == d[0]):  # no variation: the interval collapses
        return BootstrapDiff(point, point, point, 1.0 if point == 0 else 1.0 / (n_boot + 1), n)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    extreme = int(np.sum(np.abs(means - point) >= abs(point) - 1e-12))
    return BootstrapDiff(point, float(lo), float(hi), (extreme + 1) / (n_boot + 1), n)


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm–Bonferroni adjusted p-values (same order as the input; NaN stays NaN)."""
    idx = [i for i, p in enumerate(pvalues) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvalues[i])
    m = len(order)
    adjusted = [float("nan")] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


@dataclass
class PairedComparison:
    """System ``a`` vs system ``b`` on one metric over the ``n`` questions both have a value for."""

    a: str
    b: str
    metric: str
    n: int
    mean_a: float
    mean_b: float
    diff: float  # mean of a - b
    lo: float
    hi: float
    p_bootstrap: float
    a_only: Optional[int] = None  # binary metrics: questions only a got right
    b_only: Optional[int] = None
    p_mcnemar: Optional[float] = None
    p_adjusted: float = float("nan")  # Holm-corrected primary p-value

    @property
    def p(self) -> float:
        """The primary p-value: McNemar for binary metrics, the paired bootstrap otherwise."""
        return self.p_mcnemar if self.p_mcnemar is not None else self.p_bootstrap

    def significant(self, alpha: float = 0.05) -> bool:
        """Whether the Holm-adjusted primary p-value is below ``alpha``."""
        return not math.isnan(self.p_adjusted) and self.p_adjusted < alpha


def compare_pair(
    a_name: str, a: Values, b_name: str, b: Values, metric: str, *,
    n_boot: int = 10000, confidence: float = 0.95, seed: Optional[int] = 0,
) -> PairedComparison:
    """Compare two systems' per-question values (aligned on the mapping keys)."""
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None
            and not math.isnan(float(a[k])) and not math.isnan(float(b[k]))]  # type: ignore[arg-type]
    xa = [float(a[k]) for k in keys]  # type: ignore[arg-type]
    xb = [float(b[k]) for k in keys]  # type: ignore[arg-type]
    boot = paired_bootstrap(xa, xb, n_boot=n_boot, confidence=confidence, seed=seed)
    nan = float("nan")
    comp = PairedComparison(a_name, b_name, metric, len(keys),
                            float(np.mean(xa)) if keys else nan, float(np.mean(xb)) if keys else nan,
                            boot.diff, boot.lo, boot.hi, boot.p)
    if metric in BINARY_METRICS and all(x in (0.0, 1.0) for x in xa + xb):
        comp.a_only = sum(1 for x, y in zip(xa, xb) if x and not y)
        comp.b_only = sum(1 for x, y in zip(xa, xb) if y and not x)
        comp.p_mcnemar = mcnemar_exact(comp.a_only, comp.b_only) if keys else nan
    return comp


def compare_systems(
    values: Mapping[str, Values],
    metric: str = "fuzzy",
    *,
    baseline: Optional[str] = None,
    n_boot: int = 10000,
    confidence: float = 0.95,
    seed: Optional[int] = 0,
) -> List[PairedComparison]:
    """Paired tests between systems; ``values`` maps system -> {question key: value}.

    With ``baseline`` every other system is compared against it (``a`` = the other system,
    ``b`` = the baseline); otherwise every unordered pair is compared in the mapping's order.
    Holm's correction is applied across all returned comparisons.
    """
    names = list(values)
    if baseline is not None:
        if baseline not in values:
            raise ValueError(f"baseline {baseline!r} is not among the systems: {', '.join(names)}")
        pairs: List[Tuple[str, str]] = [(s, baseline) for s in names if s != baseline]
    else:
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    comps = [compare_pair(x, values[x], y, values[y], metric, n_boot=n_boot, confidence=confidence, seed=seed)
             for x, y in pairs]
    for comp, adj in zip(comps, holm([c.p for c in comps])):
        comp.p_adjusted = adj
    return comps


def _p(p: Optional[float]) -> str:
    if p is None or math.isnan(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def format_significance(comps: Sequence[PairedComparison], *, alpha: float = 0.05) -> str:
    """Markdown table of paired comparisons (empty string when there are none)."""
    if not comps:
        return ""
    metric = comps[0].metric
    pct = metric in _PCT
    k, digits = (100.0, 1) if pct else (1.0, 2)
    binary = metric in BINARY_METRICS and any(c.p_mcnemar is not None for c in comps)  # not for run averages
    head = ["a", "b", "n", "mean a", "mean b", "a - b [95% CI]", "p (bootstrap)"]
    if binary:
        head += ["only a / only b", "p (McNemar)"]
    head += ["p (Holm)", f"sig. at {alpha:g}"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in comps:
        if c.n == 0:
            diff = "n/a"
        else:
            diff = f"{c.diff * k:+.{digits}f} [{c.lo * k:+.{digits}f}, {c.hi * k:+.{digits}f}]"
        cells = [c.a, c.b, str(c.n), f"{c.mean_a * k:.{digits}f}" if c.n else "n/a",
                 f"{c.mean_b * k:.{digits}f}" if c.n else "n/a", diff, _p(c.p_bootstrap)]
        if binary:
            split = "n/a" if c.a_only is None else f"{c.a_only} / {c.b_only}"
            cells += [split, _p(c.p_mcnemar)]
        cells += [_p(c.p_adjusted), "yes" if c.significant(alpha) else "no"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def values_by_system(rows: Sequence[Mapping[str, object]], metric: str, *, system_key: str = "system",
                     key_fields: Sequence[str] = ("doc_id", "id")) -> Dict[str, Dict[Tuple, Optional[float]]]:
    """Group flat result rows (dicts, e.g. CSV rows) into system -> {question key: value}.

    Booleans and the CSV spellings ``"True"``/``"False"`` become 1.0/0.0; empty strings and
    ``None`` become ``None`` (undefined, dropped from comparisons). Several rows with the same
    system and key (repeated runs of a question) become the mean of their defined values.
    """
    runs: Dict[str, Dict[Tuple, List[Optional[float]]]] = {}
    for r in rows:
        v = r.get(metric)
        if v is None or v == "":
            val: Optional[float] = None
        elif v in ("True", "False") or isinstance(v, bool):
            val = float(v in ("True", True))
        else:
            val = float(v)  # type: ignore[arg-type]
        runs.setdefault(str(r[system_key]), {}).setdefault(tuple(r[f] for f in key_fields), []).append(val)
    return {system: {k: mean_defined(vs) for k, vs in per_q.items()} for system, per_q in runs.items()}


def mean_defined(values: Sequence[Optional[float]]) -> Optional[float]:
    """Mean of the values that are not ``None``/NaN; ``None`` when there are none."""
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return sum(vals) / len(vals) if vals else None


# -- command line --------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog("run_significance.py"),
        description="Paired significance tests from a saved run_agent_eval.py or run_ablation.py CSV: systems "
                    "(or ablation cells) compared on the same questions, Holm-corrected.",
    )
    p.add_argument("csv", help="results CSV (system x question, or ablation cell x question)")
    p.add_argument("--metric", choices=METRICS, default="fuzzy", help="metric to test (default: fuzzy)")
    p.add_argument("--baseline", help="compare everything against this system / cell label "
                                      "(default: all pairs for eval CSVs, the best cell for ablation CSVs)")
    p.add_argument("--alpha", type=float, default=0.05, help="significance level for the last column (default: 0.05)")
    p.add_argument("--n-boot", type=int, default=10000, help="bootstrap resamples (default: 10000)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    return p


def main(argv: Optional[List[str]] = None, *, stdout: TextIO = sys.stdout, stderr: TextIO = sys.stderr) -> int:
    """Print the significance table for a results CSV. Returns 0 on success, 2 on bad input."""
    from .ablation import PARAM_FIELDS, best_cell, cell_values

    args = build_parser().parse_args(argv)
    if not 0 < args.alpha < 1:
        print("error: --alpha must be in (0, 1)", file=stderr)
        return 2
    try:
        with open(Path(args.csv), newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or ())
            rows = list(reader)
    except OSError as e:
        print(f"error: {e}", file=stderr)
        return 2
    if not {"system", "doc_id", "id", args.metric} <= fields:
        print(f"error: {args.csv} needs system, doc_id, id and {args.metric} columns", file=stderr)
        return 2
    ablation = set(PARAM_FIELDS) <= fields
    values = cell_values(rows, args.metric) if ablation else values_by_system(rows, args.metric)
    if len(values) < 2:
        print(f"error: need at least two {'cells' if ablation else 'systems'} to compare, found {len(values)}",
              file=stderr)
        return 2
    baseline = args.baseline or (best_cell(values, args.metric) if ablation else None)
    try:
        comps = compare_systems(values, args.metric, baseline=baseline, n_boot=args.n_boot, seed=args.seed)
    except ValueError as e:
        print(f"error: {e}", file=stderr)
        return 2
    vs = f" against {baseline}" if baseline else ""
    print(f"Paired significance on {args.metric}{vs} ({len(values)} {'cells' if ablation else 'systems'}):\n",
          file=stdout)
    print(format_significance(comps, alpha=args.alpha), file=stdout)
    return 0
