"""Error analysis: why was each wrong answer wrong?

Every wrong row of an eval (or ablation) result gets exactly one category, the first that applies:

=========================  ==========================================================================
category                   meaning
=========================  ==========================================================================
``backend_error``          the model call failed, so there was no answer to judge
``format_error``           the agent gave up after repeated replies that were not valid JSON actions
``hallucinated_citation``  it answered citing at least one chunk id it was never shown
``false_answer``           it answered a question the document does not answer
``retrieval_miss``         some gold evidence was never in the text shown to the model
``wrong_abstention``       all the evidence was shown, but it said "not found"
``wrong_answer``           all the evidence was shown, but the answer is wrong (reading, reasoning)
``unclassified``           the row does not record what an agent was shown (older result files)
=========================  ==========================================================================

The rules only use recorded facts, no model judges anything, so the breakdown is reproducible
but coarse. Evidence counts as shown only when a whole evidence sentence is inside one shown chunk:
a sentence split by fixed-window chunking is a ``retrieval_miss``. Single-pass systems cite no ids of
their own, so they can never get ``hallucinated_citation`` or ``format_error``.

Saved results can be analysed without rerunning anything::

    python run_error_analysis.py results/agent_eval.csv --by-type --examples 3
    python run_error_analysis.py results/ablation.csv --out results/errors.csv   # one line per wrong answer
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

from .dataset import QUESTION_TYPES
from .metrics import is_abstention
from ..scripts import prog

CATEGORIES = ("backend_error", "format_error", "hallucinated_citation", "false_answer", "retrieval_miss",
              "wrong_abstention", "wrong_answer", "unclassified")
AGENT_SYSTEMS = frozenset({"react", "multi"})  # what they cite is only part of what they were shown
CORRECTNESS = ("fuzzy", "exact")
_REQUIRED = frozenset({"system", "doc_id", "id", "type", "gold", "prediction", "evidence_recall", "error"})

Row = Mapping[str, Any]  # a CSV row, or EvalRow.to_dict()


def _is_true(value: Any) -> bool:
    return value is True or value == "True"


def _number(value: Any) -> Optional[float]:
    return None if value is None or value == "" else float(value)


def _all_evidence_shown(row: Row) -> Optional[bool]:
    """Whether every gold evidence string was shown to the model; ``None`` if the row can't tell."""
    seen = _number(row.get("seen_recall"))
    if seen is None:
        # not recorded: single-pass systems cite all they are shown, agents possibly less than that
        cited = _number(row.get("evidence_recall"))
        if cited is None or (cited < 1 and row["system"] in AGENT_SYSTEMS):
            return None
        seen = cited
    return seen >= 1


def classify(row: Row, metric: str = "fuzzy") -> Optional[str]:
    """The :data:`CATEGORIES` entry of a wrong answer, or ``None`` if ``metric`` says it is correct."""
    if _is_true(row[metric]):
        return None
    if row.get("error"):
        return "backend_error"
    if row.get("stopped") == "parse_errors":
        return "format_error"
    abstained = is_abstention(str(row["prediction"]))
    if row.get("dropped_citations") and not abstained:
        return "hallucinated_citation"
    if row["type"] == "unanswerable":
        return "false_answer"
    shown = _all_evidence_shown(row)
    if shown is None:
        return "unclassified"
    if not shown:
        return "retrieval_miss"
    return "wrong_abstention" if abstained else "wrong_answer"


@dataclass
class ErrorBreakdown:
    """Error counts for one group of rows (a system, or a system on one question type)."""

    n: int = 0
    counts: Counter = field(default_factory=Counter)

    @property
    def wrong(self) -> int:
        return sum(self.counts.values())


def error_breakdown(rows: Sequence[Row], *, metric: str = "fuzzy", by_type: bool = False,
                    system_key: str = "system") -> Dict[Tuple[str, ...], ErrorBreakdown]:
    """Group rows by system (and question type) and count categories.

    Keys are ``(system,)`` or ``(system, type)``: systems in order of appearance, types in
    :data:`~dolphinmind.eval.dataset.QUESTION_TYPES` order.
    """
    out: Dict[Tuple[str, ...], ErrorBreakdown] = {}
    for row in rows:
        key = (str(row[system_key]),) + ((str(row["type"]),) if by_type else ())
        group = out.setdefault(key, ErrorBreakdown())
        group.n += 1
        if (category := classify(row, metric)) is not None:
            group.counts[category] += 1
    if by_type:
        systems = list(dict.fromkeys(k[0] for k in out))
        rank = {t: i for i, t in enumerate(QUESTION_TYPES)}
        out = dict(sorted(out.items(), key=lambda kv: (systems.index(kv[0][0]), rank.get(kv[0][1], len(rank)))))
    return out


def format_errors(breakdown: Mapping[Tuple[str, ...], ErrorBreakdown]) -> str:
    """Markdown table: one row per group, each category as ``count (% of that group's wrong answers)``."""
    if not breakdown:
        return ""
    used = {c for b in breakdown.values() for c in b.counts}
    columns = [c for c in CATEGORIES if c != "unclassified" or c in used]
    head = ["system", "type"][: len(next(iter(breakdown)))] + ["n", "wrong"] + columns
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, b in breakdown.items():
        cells = [f"{b.counts[c]} ({100 * b.counts[c] / b.wrong:.0f}%)" if b.counts[c] else "0" for c in columns]
        lines.append("| " + " | ".join([*key, str(b.n), str(b.wrong), *cells]) + " |")
    return "\n".join(lines)


def format_examples(rows: Sequence[Row], k: int, *, metric: str = "fuzzy", system_key: str = "system") -> str:
    """Up to ``k`` wrong answers per category, in file order, for reading by hand."""
    found: Dict[str, List[Row]] = {}
    for row in rows:
        if (category := classify(row, metric)) is not None:
            found.setdefault(category, []).append(row)
    lines: List[str] = []
    for category in CATEGORIES:
        if category not in found:
            continue
        lines += ["", f"{category}:"]
        for r in found[category][:k]:
            got = f"error: {r['error']}" if category == "backend_error" else f"got {str(r['prediction'])[:80]!r}"
            lines.append(f"- {r[system_key]} {r['doc_id']}/{r['id']} ({r['type']}): gold {r['gold']!r}, {got}")
    return "\n".join(lines[1:])


# -- command line --------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog("run_error_analysis.py"),
        description="Classify every wrong answer in a saved run_agent_eval.py or run_ablation.py CSV "
                    "and count the categories per system (or ablation cell).",
    )
    p.add_argument("csv", help="results CSV (system x question, or ablation cell x question)")
    p.add_argument("--metric", choices=CORRECTNESS, default="fuzzy", help="what counts as correct (default: fuzzy)")
    p.add_argument("--by-type", action="store_true", help="one row per system and question type")
    p.add_argument("--examples", type=int, default=0, metavar="K", help="also list up to K wrong answers per category")
    p.add_argument("--out", help="write the wrong rows, with an added error_type column, to this CSV")
    return p


def main(argv: Optional[List[str]] = None, *, stdout: TextIO = sys.stdout, stderr: TextIO = sys.stderr) -> int:
    """Print the breakdown for a results CSV. Returns 0 on success, 2 on bad input."""
    from .ablation import PARAM_FIELDS, cell_label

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

    ablation = set(PARAM_FIELDS) <= set(fields)
    key = "cell" if ablation else "system"
    if ablation:
        rows = [{**r, "cell": cell_label([r[f] for f in PARAM_FIELDS])} for r in rows]
    print(format_errors(error_breakdown(rows, metric=args.metric, by_type=args.by_type, system_key=key)), file=stdout)
    if args.examples > 0 and (examples := format_examples(rows, args.examples, metric=args.metric, system_key=key)):
        print("\n" + examples, file=stdout)
    if args.out:
        wrong = [{**r, "error_type": c} for r in rows if (c := classify(r, args.metric)) is not None]
        try:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=[*fields, "error_type"], extrasaction="ignore")
                w.writeheader()
                w.writerows(wrong)
        except OSError as e:
            print(f"error: {e}", file=stderr)
            return 2
        print(f"\nwrote {len(wrong)} wrong answers to {args.out}", file=stderr)
    return 0
