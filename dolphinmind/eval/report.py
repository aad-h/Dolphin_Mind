"""``REPORT.md`` from saved eval and ablation results: tables, charts, errors, significance, limitations.

::

    python run_report.py results/agent_eval.csv results/ablation.csv          # -> REPORT.md + report_figures/
    python run_report.py --out REPORT.md                                       # template: nothing run yet

Every input is a ``run_agent_eval.py`` or ``run_ablation.py`` CSV. The report never runs a model; it
only reshapes what the CSVs hold, with 95% bootstrap CIs.

Whether a section holds model results is decided from the run manifest beside each CSV
(``<results>.run.json``, see :mod:`dolphinmind.eval.manifest`). Unless every run behind a CSV used a
real backend with a model name, its sections are marked **needs real-model run**, the status line at
the top says the report is not final, and the "Still to run" checklist gives the command that would
replace them. A CSV without a manifest counts as unverified unless ``--model`` names the model that
produced it (a claim made on the command line, and the report says so). With no inputs at all every
section is a placeholder, which gives the skeleton of the report before any run.

The setup table also shows what each CSV cost: LLM calls, tokens and USD (when the run had
``--prices``), from the usage recorded in the manifest. Token counts that were estimated (~4 chars per
token, because the backend reported no usage) are marked, and the limitations say so.

CSVs from ``run_agent_eval.py --repeats N`` (a ``repeat`` column with several runs) are summarised
per question: ``n`` counts questions, CIs resample questions and then runs, a ``run sd`` column shows
the spread of per-run accuracy, and paired tests compare per-question means over the runs.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TextIO

from ..scripts import prog
from .ablation import best_cell, cell_values
from .charts import FORMATS, chart_rows, matplotlib_available, write_charts
from .charts import _REQUIRED as _CHART_COLUMNS
from .dataset import DIFFICULTIES, QUESTION_TYPES
from .errors import _REQUIRED as _ERROR_COLUMNS
from .errors import CORRECTNESS, classify, error_breakdown, format_errors
from .manifest import Manifest, TokenUsage, read_manifest
from .metrics import Estimate, bootstrap_ci, cluster_bootstrap_ci, clustered, repeat_spread
from .significance import compare_systems, format_significance, values_by_system

PENDING = "needs real-model run"
SUMMARY_METRICS = ("exact", "fuzzy", "evidence_recall", "tool_calls", "total_tokens", "latency_s")
_PCT = frozenset({"exact", "fuzzy", "f1", "evidence_recall", "citation_precision"})
REQUIRED = _CHART_COLUMNS | _ERROR_COLUMNS
SMALL_N = 100  # fewer questions than this per system: say the CIs are wide

Row = Dict[str, Any]


# -- inputs --------------------------------------------------------------------------

@dataclass
class Results:
    """One results CSV, what kind it is and who produced it."""

    path: Path
    rows: List[Row]
    ablation: bool
    manifest: Optional[Manifest] = None
    manifest_error: str = ""
    stated_model: str = ""  # --model, for a CSV without a manifest

    @property
    def key(self) -> str:
        """Column the rows are grouped by: ``cell`` (ablation, added by :func:`load_results`) or ``system``."""
        return "cell" if self.ablation else "system"

    @property
    def kind(self) -> str:
        return "ablation" if self.ablation else "eval"

    @property
    def groups(self) -> List[str]:
        return list(dict.fromkeys(str(r[self.key]) for r in self.rows))

    @property
    def n_questions(self) -> int:
        return len({(r["doc_id"], r["id"]) for r in self.rows})

    @property
    def repeats(self) -> int:
        """Runs per question (1 unless the CSV came from ``--repeats``)."""
        return n_repeats(self.rows)

    @property
    def real(self) -> bool:
        """Numbers from a real model: a manifest says so, or ``--model`` claims it for a CSV without one."""
        if self.manifest is not None:
            return self.manifest.real
        return bool(self.stated_model) and not self.manifest_error

    @property
    def source(self) -> str:
        """Backend / model label for the setup table."""
        if self.manifest is not None and self.manifest.runs:
            return ", ".join(self.manifest.models)
        if self.manifest_error:
            return "unreadable manifest"
        if self.stated_model:
            return f"{self.stated_model} (stated with --model, no manifest)"
        return "not recorded"

    @property
    def reason(self) -> str:
        """Why the numbers are not model results (empty when they are)."""
        if self.real:
            return ""
        if self.manifest is not None and self.manifest.runs:
            fake = list(dict.fromkeys(r.backend for r in self.manifest.runs if not r.real))
            return f"made with {', '.join(fake)}, which {'is' if len(fake) == 1 else 'are'} not a real model"
        if self.manifest_error:
            return "the run manifest is unreadable"
        return "not recorded by any run manifest"

    @property
    def status(self) -> str:
        if self.real:
            return "real model" + (" (mixed models)" if self.manifest is not None and self.manifest.mixed else "")
        return f"{PENDING}: {self.reason}"

    @property
    def usage(self) -> Optional[TokenUsage]:
        """The recorded LLM spend behind this CSV, ``None`` without a manifest that recorded it."""
        return self.manifest.usage if self.manifest is not None else None

    @property
    def spend(self) -> str:
        """Setup-table cell: calls, tokens (marked when estimated) and cost, or why there is none."""
        u = self.usage
        if u is None:
            return "not recorded"
        tokens = f"{u.total_tokens:,} tokens" + (" (estimated)" if u.estimated else "")
        cost = f", ${u.cost_usd:.4f}" if u.cost_usd is not None else ""
        partial = "; some runs unrecorded" if self.manifest is not None and not self.manifest.usage_complete else ""
        return f"{u.calls:,} calls, {tokens}{cost}{partial}"

    @property
    def datasets(self) -> List[str]:
        if self.manifest is None:
            return []
        return list(dict.fromkeys(d for r in self.manifest.runs for d in r.datasets))


def load_results(path: str | Path, *, stated_model: str = "") -> Results:
    """Read a results CSV and its manifest. Raises ``ValueError`` for a CSV the report cannot use."""
    path = Path(path)
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or ())
            rows: List[Row] = list(reader)
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"{path}: {e}") from e
    if missing := REQUIRED - fields:
        raise ValueError(f"{path} lacks column(s): {', '.join(sorted(missing))}")
    if not rows:
        raise ValueError(f"{path} has no rows")
    rows, key = chart_rows(rows, sorted(fields))
    manifest, error = None, ""
    try:
        manifest = read_manifest(path)
    except ValueError as e:
        error = str(e)
    return Results(path, rows, key == "cell", manifest, error, stated_model)


# -- tables --------------------------------------------------------------------------

def _value(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    if v in (True, "True"):
        return 1.0
    if v in (False, "False"):
        return 0.0
    return float(v)


def n_repeats(rows: Sequence[Row]) -> int:
    """Distinct values of the ``repeat`` column (missing or empty counts as run 0)."""
    return len({str(r.get("repeat") or "0") for r in rows}) or 1


def _ci(rows: Sequence[Row], metric: str, *, repeated: bool, n_boot: int, seed: Optional[int]) -> Estimate:
    """Mean [CI] of ``metric`` over ``rows``; clustered by question when the rows hold repeated runs."""
    values = [_value(r.get(metric)) for r in rows]
    if repeated:
        keys = [(r["doc_id"], r["id"]) for r in rows]
        return cluster_bootstrap_ci(clustered(values, keys), n_boot=n_boot, seed=seed)
    return bootstrap_ci(values, n_boot=n_boot, seed=seed)


def _spread(rows: Sequence[Row], metric: str) -> str:
    by_run: Dict[str, List[Optional[float]]] = {}
    for r in rows:
        by_run.setdefault(str(r.get("repeat") or "0"), []).append(_value(r.get(metric)))
    return repeat_spread({int(k) if k.isdigit() else k: v for k, v in by_run.items()}).fmt(1, pct=metric in _PCT)


def _fmt(est: Estimate, metric: str) -> str:
    if metric == "cost_usd":
        return est.fmt(5)
    return est.fmt(1 if metric in _PCT else 2, pct=metric in _PCT)


def _by(rows: Sequence[Row], key: str) -> Dict[str, List[Row]]:
    out: Dict[str, List[Row]] = {}
    for r in rows:
        out.setdefault(str(r[key]), []).append(r)
    return out


def summary_table(rows: Sequence[Row], key: str = "system", *, n_boot: int = 2000, seed: Optional[int] = 0,
                  metric: str = "fuzzy") -> str:
    """One row per group: n and mean [95% CI] of :data:`SUMMARY_METRICS` (plus cost when recorded).

    With repeated runs ``n`` counts questions, CIs are clustered by question and a last column gives
    the run-to-run spread (sd and range of the per-run mean) of ``metric``.
    """
    metrics = list(SUMMARY_METRICS) + (["cost_usd"] if any(r.get("cost_usd") for r in rows) else [])
    repeated = n_repeats(rows) > 1
    extra = [f"{metric} run sd (min-max)"] if repeated else []
    lines = [f"| {key} | n | " + " | ".join(metrics + extra) + " |", "|" + "---|" * (len(metrics) + len(extra) + 2)]
    for group, rs in _by(rows, key).items():
        cells = [_fmt(_ci(rs, m, repeated=repeated, n_boot=n_boot, seed=seed), m) for m in metrics]
        n = len({(r["doc_id"], r["id"]) for r in rs}) if repeated else len(rs)
        if repeated:
            cells.append(_spread(rs, metric))
        lines.append(f"| {group} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def breakdown_table(rows: Sequence[Row], column: str, levels: Sequence[str], key: str = "system", *,
                    metric: str = "fuzzy", n_boot: int = 2000, seed: Optional[int] = 0) -> str:
    """Accuracy per group and per value of ``column`` (question type, difficulty), as ``mean [CI] (n)``.

    Values are ordered as in ``levels``, unknown ones last; empty string when no row has a value.
    """
    present = {str(r.get(column) or "") for r in rows} - {""}
    if not present:
        return ""
    rank = {v: i for i, v in enumerate(levels)}
    cols = sorted(present, key=lambda v: (rank.get(v, len(rank)), v))
    repeated = n_repeats(rows) > 1
    lines = [f"| {key} | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for group, rs in _by(rows, key).items():
        sub = _by(rs, column)
        cells = []
        for c in cols:
            est = _ci(sub.get(c, []), metric, repeated=repeated, n_boot=n_boot, seed=seed)
            cells.append(f"{_fmt(est, metric)} ({est.n})" if est.n else "n/a")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# -- sections ------------------------------------------------------------------------

def _pending_note(res: Results) -> str:
    return (f"> **{PENDING.capitalize()}.** This CSV was {res.reason}. Its numbers show that the pipeline "
            "runs end to end, not how good any system is; do not quote them as results.")


def _rel(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path, base)).as_posix()


def _figures(res: Results, fig_dir: Path, report_dir: Path, *, metric: str, fmt: str, n_boot: int,
             seed: Optional[int]) -> List[str]:
    written = write_charts(res.rows, fig_dir, metric=metric, key=res.key, fmt=fmt, n_boot=n_boot, seed=seed)
    images = [p for p in written if p.suffix == f".{fmt}"]
    caption = "" if res.real else f" ({PENDING}: pipeline check only)"
    if images:
        return [f"![{p.stem.replace('_', ' ')}{caption}]({_rel(p, report_dir)})" for p in images]
    data = ", ".join(f"[{p.name}]({_rel(p, report_dir)})" for p in written)
    return [f"Chart data (matplotlib is not installed, so no images): {data}."]


def results_section(res: Results, report_dir: Path, *, metric: str = "fuzzy", fig_dir: Optional[Path] = None,
                    fmt: str = "png", baseline: Optional[str] = None, n_boot: int = 2000,
                    seed: Optional[int] = 0) -> str:
    """Markdown for one results CSV: overall table, accuracy by type and difficulty, wrong answers by
    cause, paired significance and (with ``fig_dir``) charts."""
    what = "Ablation" if res.ablation else "System comparison"
    out = [f"### {what}: `{_rel(res.path, report_dir)}`", ""]
    if not res.real:
        out += [_pending_note(res), ""]
    runs = (f", {res.repeats} runs per question (CIs resample questions and then runs; n counts questions)"
            if res.repeats > 1 else "")
    out += [f"{len(res.groups)} {'cells' if res.ablation else 'systems'}, {res.n_questions} questions{runs}. "
            "Cells are mean [95% bootstrap CI].", "",
            summary_table(res.rows, res.key, n_boot=n_boot, seed=seed, metric=metric)]

    for column, levels, title in (("type", QUESTION_TYPES, "question type"),
                                  ("difficulty", DIFFICULTIES, "difficulty")):
        table = breakdown_table(res.rows, column, levels, res.key, metric=metric, n_boot=n_boot, seed=seed)
        if table:
            out += ["", f"**{metric.capitalize()} accuracy (%) by {title}** (n per cell in brackets):", "", table]

    errors = error_breakdown(res.rows, metric=metric, system_key=res.key)
    if any(b.wrong for b in errors.values()):
        table = format_errors(errors)
        if res.ablation:
            table = table.replace("| system |", "| cell |", 1)
        out += ["", f"**Wrong answers ({metric}) by cause**, count (% of that group's wrong answers):", "", table]

    values = cell_values(res.rows, metric) if res.ablation else values_by_system(res.rows, metric)
    if len(values) > 1:
        vs = baseline if baseline in values else (best_cell(values, metric) if res.ablation else None)
        comps = compare_systems(values, metric, baseline=vs, n_boot=n_boot, seed=seed)
        against = f" against {'the best cell, ' if res.ablation and not baseline else ''}{vs}" if vs else ""
        test = "paired bootstrap of per-question means over runs" if res.repeats > 1 else "exact McNemar test"
        out += ["", f"**Paired significance on {metric}{against}** ({test}, Holm-corrected):", "",
                format_significance(comps)]

    if fig_dir is not None:
        out += [""] + _figures(res, fig_dir, report_dir, metric=metric, fmt=fmt, n_boot=n_boot, seed=seed)
    return "\n".join(out)


def _placeholder(what: str, command: str) -> str:
    return "\n".join([f"> **{PENDING.capitalize()}.** No {what} results were given. Run:", ">",
                      f"> `{command}`", ">", "> then regenerate this report with the CSV as an input."])


EVAL_COMMAND = ("python run_agent_eval.py data/haystack20000.jsonl --backend openai --model MODEL "
                "--systems truncation,rag,dolphinmind,bm25,react --out results/agent_eval.csv")
ABLATION_COMMAND = ("python run_ablation.py data/haystack20000.jsonl --backend openai --model MODEL "
                    "--systems retrieve,react --out results/ablation.csv")
DATASET_COMMAND = "python -m dolphinmind.eval --haystack 20000 --out data/ -n 100 --max-hops 3 --confusers 2"


_RERUN_FLAGS = {  # manifest setting -> flag, so the rerun covers the same systems / grid
    "eval": (("systems", "--systems"), ("search_retriever", "--search-retriever")),
    "ablation": (("systems", "--systems"), ("chunk_sizes", "--chunk-sizes"), ("top_ks", "--top-ks"),
                 ("max_steps", "--max-steps"), ("retrievers", "--retrievers"), ("rerankers", "--rerankers")),
}


def rerun_command(res: Results) -> str:
    """The command that would redo ``res`` with a real model: same datasets, systems / grid and output."""
    datasets = " ".join(res.datasets) or "DATASET.jsonl"
    script = "run_ablation.py" if res.ablation else "run_agent_eval.py"
    settings = res.manifest.runs[-1].settings if res.manifest is not None and res.manifest.runs else {}
    flags = []
    for name, flag in _RERUN_FLAGS[res.kind]:
        value = settings.get(name)
        if isinstance(value, list) and value:
            flags.append(f"{flag} {','.join(map(str, value))}")
        elif isinstance(value, (str, int)) and value != "":
            flags.append(f"{flag} {value}")
    if not flags and not res.ablation:
        flags.append(f"--systems {','.join(res.groups)}")
    fresh = " --fresh" if res.ablation else ""
    return (f"python {script} {datasets} --backend openai --model MODEL {' '.join(flags)} "
            f"--out {res.path.as_posix()}{fresh}").replace("  ", " ")


def limitations(results: Sequence[Results], metric: str = "fuzzy") -> List[str]:
    """Bullet points: the standing caveats of this harness plus what the given results show."""
    out = [
        "Questions come from the synthetic generator: facts planted into filler text. That isolates retrieval "
        "and reading but is easier and more uniform than questions people ask about real documents.",
        f"Correctness is automatic ({metric} match against one gold answer); no answer was judged by a person, so "
        "correct paraphrases can count as wrong and lucky partial matches as right.",
        ("Every question was answered several times (--repeats), so CIs cover question sampling and run-to-run "
         "variation of the model, but each comes from one dataset: not variation of the generator."
         if results and all(r.repeats > 1 for r in results) else
         "Each number is one run with one seed and one dataset; CIs cover question sampling, not run-to-run "
         "variation of the model or the generator (run_agent_eval.py --repeats N adds the former)."),
        "Error causes come from fixed rules over recorded facts (see dolphinmind/eval/errors.py), not from "
        "reading the answers.",
    ]
    for res in results:
        name = res.path.name
        sizes = [len({(r["doc_id"], r["id"]) for r in rs}) for rs in _by(res.rows, res.key).values()]
        if sizes and min(sizes) < SMALL_N:
            out.append(f"{name}: as few as {min(sizes)} questions per {'cell' if res.ablation else 'system'}, so "
                       "CIs are wide and small differences are not meaningful.")
        if n_err := sum(1 for r in res.rows if r.get("error")):
            out.append(f"{name}: {n_err} backend error(s) are counted as wrong answers.")
        if n_unc := sum(1 for r in res.rows if classify(r, metric) == "unclassified"):
            out.append(f"{name}: {n_unc} wrong answer(s) could not be classified (older result file).")
        if res.manifest is not None and res.manifest.mixed:
            out.append(f"{name}: rows come from more than one backend or model ({', '.join(res.manifest.models)}).")
        if res.manifest_error:
            out.append(f"{name}: the run manifest could not be read ({res.manifest_error}).")
        if (u := res.usage) is not None and u.estimated:
            share = f"{u.estimated_calls} of {u.calls}" if u.estimated_calls else "some"
            out.append(f"{name}: token counts for {share} LLM calls are estimated (~4 characters per token) because "
                       "the backend reported no usage, so token and cost figures are approximate.")
    return out


def build_report(results: Sequence[Results], report_path: str | Path, *, title: str = "DolphinMind evaluation report",
                 metric: str = "fuzzy", fig_dir: Optional[Path] = None, fmt: str = "png",
                 baseline: Optional[str] = None, n_boot: int = 2000, seed: Optional[int] = 0,
                 today: Optional[date] = None) -> str:
    """The whole report as markdown. Figures (when ``fig_dir`` is set) are written under it, one folder
    per input, and linked relative to ``report_path``'s directory."""
    if metric not in CORRECTNESS:
        raise ValueError(f"metric must be one of {', '.join(CORRECTNESS)}")
    report_dir = Path(report_path).resolve().parent
    evals = [r for r in results if not r.ablation]
    ablations = [r for r in results if r.ablation]
    pending = [r for r in results if not r.real]
    inputs = ", ".join(f"`{_rel(r.path, report_dir)}`" for r in results) or "no result files"
    out = [f"# {title}", "", f"_Generated by `run_report.py` on {(today or date.today()).isoformat()} from "
           f"{inputs}. Edit the prose freely; regenerate to refresh the numbers._", ""]

    if evals and ablations and not pending:
        models = sorted({m for r in results for m in (r.manifest.models if r.manifest else [r.stated_model])})
        out += [f"**Status: final numbers.** Every result below comes from a real-model run ({', '.join(models)}).", ""]
    else:
        missing = [w for w, rs in (("system comparison", evals), ("ablation", ablations)) if not rs]
        why = []
        if pending:
            why.append(f"{len(pending)} of {len(results)} result file(s) are not from a recorded real-model run")
        if missing:
            why.append(f"no {' or '.join(missing)} results were given")
        out += [f"> **Status: not final.** {'; '.join(why).capitalize()}. Sections marked **{PENDING}** hold no "
                "numbers, or numbers that only show the pipeline works. See *Still to run* at the end.", ""]

    out += ["## Setup", ""]
    if results:
        out += ["| results | kind | backend / model | questions | systems or cells | spend | status |",
                "|---|---|---|---|---|---|---|"]
        for r in results:
            out.append(f"| `{_rel(r.path, report_dir)}` | {r.kind} | {r.source} | {r.n_questions} | {len(r.groups)} "
                       f"| {r.spend} | {r.status} |")
        recorded = [u for r in results if (u := r.usage) is not None]
        if len(recorded) > 1:
            total = TokenUsage.total(recorded)
            cost = f" and ${total.cost_usd:.4f}" if total.cost_usd is not None else ""
            est = " (some estimated)" if total.estimated else ""
            out += ["", f"Recorded spend across these files: {total.calls:,} LLM calls, "
                        f"{total.total_tokens:,} tokens{est}{cost}."]
    else:
        out.append(f"_{PENDING.capitalize()}: generate a dataset (`{DATASET_COMMAND}`) and run the commands below._")

    stems: Dict[int, str] = {}
    for r in results:  # one figure folder per input, unique even for same-named CSVs
        stem, k = r.path.stem, 2
        while stem in stems.values():
            stem, k = f"{r.path.stem}_{k}", k + 1
        stems[id(r)] = stem

    def figs(r: Results) -> Optional[Path]:
        return None if fig_dir is None else fig_dir / stems[id(r)]

    out += ["", "## System comparison", ""]
    out += [results_section(r, report_dir, metric=metric, fig_dir=figs(r), fmt=fmt, baseline=baseline,
                            n_boot=n_boot, seed=seed) + "\n" for r in evals] or [_placeholder("eval", EVAL_COMMAND), ""]
    out += ["## Ablations", ""]
    out += [results_section(r, report_dir, metric=metric, fig_dir=figs(r), fmt=fmt, baseline=baseline,
                            n_boot=n_boot, seed=seed) + "\n" for r in ablations] or \
        [_placeholder("ablation", ABLATION_COMMAND), ""]

    out += ["## Limitations", ""] + [f"- {b}" for b in limitations(results, metric)]

    todo = [f"- [ ] `{rerun_command(r)}` (replaces {r.path.name}, {r.reason})" for r in pending]
    if not evals:
        todo.append(f"- [ ] `{EVAL_COMMAND}`")
    if not ablations:
        todo.append(f"- [ ] `{ABLATION_COMMAND}`")
    if todo:
        out += ["", "## Still to run", "", "Real-model runs needed before this report can be quoted "
                "(`MODEL` is any OpenAI-compatible model; the key comes from `DOLPHIN_API_KEY`):", ""] + todo
        out += ["", "Then: `python run_report.py <the CSVs> --out REPORT.md`."]
    return "\n".join(out) + "\n"


# -- command line --------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog("run_report.py"),
        description="Write REPORT.md from saved run_agent_eval.py / run_ablation.py CSVs: tables with CIs, "
                    "charts, error causes, significance and limitations. Sections whose run manifest does not "
                    "show a real model are marked as needing a real-model run; with no CSVs, writes the template.",
    )
    p.add_argument("csv", nargs="*", help="results CSVs (eval or ablation; the kind is detected from the columns)")
    p.add_argument("--out", default="REPORT.md", help="report path (default: REPORT.md)")
    p.add_argument("--title", default="DolphinMind evaluation report", help="report title")
    p.add_argument("--model", default="",
                   help="for CSVs without a run manifest: the model that produced them (your claim, shown as such)")
    p.add_argument("--metric", choices=CORRECTNESS, default="fuzzy", help="what counts as correct (default: fuzzy)")
    p.add_argument("--baseline", help="compare every other system against this one (default: all pairs; ablations: "
                                      "the best cell)")
    p.add_argument("--figures", metavar="DIR",
                   help="where charts go (default: report_figures/ next to --out)")
    p.add_argument("--no-figures", action="store_true", help="tables only, no charts")
    p.add_argument("--chart-format", choices=FORMATS, default="png", help="chart image format (default: png)")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default: 2000)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    return p


def main(argv: Optional[List[str]] = None, *, stdout: TextIO = sys.stdout, stderr: TextIO = sys.stderr,
         today: Optional[date] = None) -> int:
    """Write the report. Returns 0 on success, 2 on bad input."""
    args = build_parser().parse_args(argv)
    try:
        results = [load_results(p, stated_model=args.model) for p in args.csv]
    except ValueError as e:
        print(f"error: {e}", file=stderr)
        return 2
    for r in results:
        if r.manifest_error:
            print(f"warning: {r.manifest_error}; treating {r.path.name} as unverified", file=stderr)
    out = Path(args.out)
    fig_dir = None if args.no_figures or not results else \
        Path(args.figures) if args.figures else out.parent / "report_figures"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        text = build_report(results, out, title=args.title, metric=args.metric, fig_dir=fig_dir,
                            fmt=args.chart_format, baseline=args.baseline, n_boot=args.n_boot, seed=args.seed,
                            today=today)
        out.write_text(text, encoding="utf-8")
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=stderr)
        return 2
    pending = sum(1 for r in results if not r.real)
    state = "template (no results given)" if not results else \
        f"{pending} section(s) marked '{PENDING}'" if pending else "all results from real-model runs"
    print(f"wrote {out}: {state}", file=stdout)
    if fig_dir is not None and not matplotlib_available():
        print("note: matplotlib is not installed, so the report links chart data instead of images", file=stderr)
    return 0

