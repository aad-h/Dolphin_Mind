"""Ablation grid over the eval runner: ``python run_ablation.py data/hay.jsonl --chunk-sizes 128,256``.

Axes: chunk size, top-k, agent step budget, retriever and reranker, crossed with a set of
systems. Each system only varies along the axes that affect it, so the grid is deduplicated
into *cells* before anything runs:

==============  =====================================================
system          axes it varies along
==============  =====================================================
``truncation``  chunk size, top-k (the word budget is their product)
``rag``         chunk size, top-k, reranker
``retrieve``    chunk size, top-k, retriever, reranker (single-pass pipeline: ``dolphinmind``
                for ``semantic``, ``bm25`` or ``hybrid``)
``react``       chunk size, step budget, retriever, reranker (behind ``search_doc``)
``multi``       the same as ``react``
==============  =====================================================

The agents pick ``k`` in each ``search_doc`` call themselves, so top-k does not apply to them.

Chunk overlap is ``overlap_ratio * chunk_size``. Rows are appended to the CSV as each question
finishes, so an interrupted or aborted run resumes where it stopped when started again with
the same ``--out`` (questions whose backend call failed are retried); ``--fresh`` starts over.
The markdown summary is rebuilt from the whole CSV: one row per cell with bootstrap 95% CIs,
then paired significance tests of every cell against the best one on the same questions.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, TextIO, Tuple

from ..agent.budget import reports_usage
from ..agent.llm import LLM, LLMError
from ..rerank import CrossEncoderReranker, LLMReranker
from ..scripts import prog
from .charts import FORMATS, charts_for_run
from .dataset import QUESTION_TYPES, EvalItem, check_evidence
from .manifest import RunRecord, TokenUsage, write_manifest
from .metrics import METRICS, bootstrap_ci
from .runner import (CSV_FIELDS, RERANKERS, SEARCH_RETRIEVERS, EvalConfig, EvalRow, MeteredLLM, RerankerSpec,
                     _build_embedder, _build_llm, _parse_prices, load_datasets, run_eval)
from .significance import LOWER_IS_BETTER, compare_systems, format_significance, values_by_system

ABLATION_SYSTEMS = ("truncation", "rag", "retrieve", "react", "multi")
DEFAULT_ABLATION_SYSTEMS = ("retrieve", "react")
RETRIEVE_SYSTEM = {"semantic": "dolphinmind", "bm25": "bm25", "hybrid": "hybrid"}  # runner system per retriever
AXES = ("chunk_size", "top_k", "max_steps", "retriever", "rerank")
_VARIES: Dict[str, frozenset] = {
    "truncation": frozenset({"chunk_size", "top_k"}),
    "rag": frozenset({"chunk_size", "top_k", "rerank"}),
    "retrieve": frozenset({"chunk_size", "top_k", "retriever", "rerank"}),
    "react": frozenset(AXES) - {"top_k"},  # the agent chooses k per search_doc call
    "multi": frozenset(AXES) - {"top_k"},
}
PARAM_FIELDS = ("system",) + AXES
ABLATION_CSV_FIELDS = PARAM_FIELDS + tuple(f for f in CSV_FIELDS if f != "system")
# columns added after the first release; result files lacking any of them can still be read and resumed
_ADDED_FIELDS = frozenset({"seen_recall", "dropped_citations", "stopped", "difficulty", "repeat"})


@dataclass(frozen=True)
class Cell:
    """One deduplicated point of the grid for one system; axes that don't affect the system are ``None``."""

    system: str
    chunk_size: int
    top_k: Optional[int] = None
    max_steps: Optional[int] = None
    retriever: Optional[str] = None
    rerank: Optional[str] = None

    def params(self) -> Dict[str, str]:
        """CSV values of :data:`PARAM_FIELDS` (empty string for an axis the system ignores)."""
        return {f: "" if getattr(self, f) is None else str(getattr(self, f)) for f in PARAM_FIELDS}

    @property
    def key(self) -> Tuple[str, ...]:
        return tuple(self.params()[f] for f in PARAM_FIELDS)

    @property
    def runner_system(self) -> str:
        """The :mod:`~dolphinmind.eval.runner` system that evaluates this cell."""
        return RETRIEVE_SYSTEM[self.retriever or "bm25"] if self.system == "retrieve" else self.system

    @property
    def needs_embedder(self) -> bool:
        return self.system == "rag" or self.retriever in ("semantic", "hybrid")

    def config(self, overlap_ratio: float, **shared: Any) -> EvalConfig:
        """The :class:`EvalConfig` for this cell; ``shared`` holds the knobs common to the whole grid."""
        overlap = int(self.chunk_size * overlap_ratio)
        return EvalConfig(chunk_size=self.chunk_size, overlap=overlap, top_k=self.top_k or EvalConfig.top_k,
                          max_steps=self.max_steps or EvalConfig.max_steps,
                          search_retriever=self.retriever if self.system in ("react", "multi") else None, **shared)


@dataclass
class AblationGrid:
    """The axes to cross; :meth:`cells` expands and deduplicates them per system."""

    chunk_sizes: Sequence[int] = (128, 256)
    top_ks: Sequence[int] = (3, 5)
    max_steps: Sequence[int] = (6,)
    retrievers: Sequence[str] = ("bm25",)
    rerankers: Sequence[str] = ("none",)
    systems: Sequence[str] = DEFAULT_ABLATION_SYSTEMS
    overlap_ratio: float = 0.25

    def __post_init__(self) -> None:
        axes = {"chunk_sizes": self.chunk_sizes, "top_ks": self.top_ks, "max_steps": self.max_steps,
                "retrievers": self.retrievers, "rerankers": self.rerankers, "systems": self.systems}
        if empty := [name for name, values in axes.items() if not values]:
            raise ValueError(f"empty axis: {', '.join(empty)}")
        if min(*self.chunk_sizes, *self.top_ks, *self.max_steps) < 1:
            raise ValueError("chunk sizes, top-k values and step budgets must be >= 1")
        for name, values, allowed in (("system", self.systems, ABLATION_SYSTEMS),
                                      ("retriever", self.retrievers, SEARCH_RETRIEVERS),
                                      ("reranker", self.rerankers, RERANKERS)):
            if bad := [v for v in values if v not in allowed]:
                raise ValueError(f"unknown {name}(s): {', '.join(bad)}; choose from {', '.join(allowed)}")
        if not 0 <= self.overlap_ratio < 1:
            raise ValueError("overlap_ratio must be in [0, 1)")

    def cells(self) -> List[Cell]:
        """Every distinct cell, systems in the given order, then the axes in grid order."""
        out: List[Cell] = []
        seen: Set[Cell] = set()
        for system in self.systems:
            varies = _VARIES[system]
            for cs, k, steps, ret, rr in itertools.product(self.chunk_sizes, self.top_ks, self.max_steps,
                                                           self.retrievers, self.rerankers):
                cell = Cell(system, cs,
                            k if "top_k" in varies else None,
                            steps if "max_steps" in varies else None,
                            ret if "retriever" in varies else None,
                            rr if "rerank" in varies else None)
                if cell not in seen:
                    seen.add(cell)
                    out.append(cell)
        return out


# -- results file --------------------------------------------------------------------

def _row_key(row: Dict[str, str]) -> Tuple[Tuple[str, ...], str, str]:
    return tuple(row[f] for f in PARAM_FIELDS), row["doc_id"], row["id"]


def read_results(path: str | Path) -> List[Dict[str, str]]:
    """Rows of an ablation CSV (``[]`` if it doesn't exist); raises ``ValueError`` on a foreign header.

    Files written before some or all of the :data:`_ADDED_FIELDS` columns existed get them as empty
    strings: a header is accepted when it is the current one with only added columns missing.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = tuple(reader.fieldnames or ())
        present = set(fields)
        if fields != tuple(f for f in ABLATION_CSV_FIELDS if f in present) or \
                not set(ABLATION_CSV_FIELDS) - present <= _ADDED_FIELDS:
            raise ValueError(f"{path} is not an ablation results file (unexpected columns); use --fresh "
                             "or another --out")
        return [{f: r.get(f, "") for f in ABLATION_CSV_FIELDS} for r in reader]


def _outdated(path: Path) -> bool:
    """Whether the file lacks the current header, so appending current rows would misalign columns."""
    with open(path, newline="", encoding="utf-8") as f:
        return tuple(next(csv.reader(f), ())) != ABLATION_CSV_FIELDS


def _write_rows(path: Path, rows: Iterable[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ABLATION_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


# -- running -------------------------------------------------------------------------

@dataclass
class AblationResult:
    """What :func:`run_ablation` did; ``rows`` holds the whole CSV (earlier runs included)."""

    cells: List[Cell]
    rows: List[Dict[str, str]]
    ran: int = 0  # questions evaluated in this call
    skipped: int = 0  # questions already in the CSV
    tokens_estimated: bool = False
    n_items: int = 0
    errors: List[str] = field(default_factory=list)
    item_keys: Set[Tuple[str, str]] = field(default_factory=set)  # (doc_id, id) the summary is restricted to


def default_rerankers(rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> Callable[[str], RerankerSpec]:
    """Reranker name -> spec; the cross-encoder is loaded once, on first use."""
    cache: Dict[str, RerankerSpec] = {}

    def get(name: str) -> RerankerSpec:
        if name == "llm":
            return LLMReranker  # built by run_eval on its metered backend
        if name == "cross-encoder":
            if name not in cache:
                cache[name] = CrossEncoderReranker(model_name=rerank_model)
            return cache[name]
        return None

    return get


def run_ablation(
    items: Sequence[EvalItem],
    docs: Dict[str, str],
    llm: LLM,
    grid: AblationGrid,
    out: str | Path,
    *,
    embedder: Any = None,
    rerankers: Optional[Callable[[str], RerankerSpec]] = None,
    fresh: bool = False,
    rerank_depth: int = 20,
    prices: Optional[Tuple[float, float]] = None,
    max_errors: int = 5,
    progress: Optional[Callable[[Cell, EvalRow], None]] = None,
    workers: int = 1,
) -> AblationResult:
    """Evaluate every cell of ``grid`` on ``items``, appending one CSV row per (cell, question) to ``out``.

    Questions already in ``out`` (without an error) are skipped unless ``fresh``. Raises
    :class:`~dolphinmind.agent.llm.LLMError` after more than ``max_errors`` backend failures across
    the grid; every row finished before that is already on disk, so a rerun resumes.

    ``workers`` evaluates that many questions of a cell at once (cells still run one after another);
    rows reach the CSV and ``progress`` in the same order as with one worker.
    """
    cells = grid.cells()
    if embedder is None and (need := sorted({c.system for c in cells if c.needs_embedder})):
        raise ValueError(f"system(s) {', '.join(need)} need an embedder with this grid")
    out = Path(out)
    rows = [] if fresh else read_results(out)
    kept = [r for r in rows if not r["error"]]
    if fresh or len(kept) != len(rows) or not out.exists() or _outdated(out):
        _write_rows(out, kept)  # start the file, upgrade its header, or drop failed rows so they are retried
    done = {_row_key(r) for r in kept}
    get_reranker = rerankers or default_rerankers()
    flag = llm.estimated if isinstance(llm, MeteredLLM) else not reports_usage(llm)  # before any call
    result = AblationResult(cells, kept, tokens_estimated=flag, n_items=len(items),
                            item_keys={(it.doc_id, it.id) for it in items})
    store: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    errors = 0

    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATION_CSV_FIELDS)
        for cell in cells:
            todo = [it for it in items if (cell.key, it.doc_id, it.id) not in done]
            result.skipped += len(items) - len(todo)
            if not todo:
                continue
            cfg = cell.config(grid.overlap_ratio, prices=prices, rerank_depth=rerank_depth,
                              max_errors=max_errors - errors, workers=workers)

            def write(i: int, n: int, row: EvalRow, cell: Cell = cell) -> None:
                nonlocal errors
                record = {**row.to_dict(), **cell.params()}
                writer.writerow({k: record[k] for k in ABLATION_CSV_FIELDS})
                f.flush()  # on disk before the next question: an interruption loses nothing finished
                result.rows.append({k: str(record[k]) for k in ABLATION_CSV_FIELDS})
                result.ran += 1
                if row.error:
                    errors += 1
                    result.errors.append(row.error)
                if progress:
                    progress(cell, row)

            reranker = get_reranker(cell.rerank) if cell.rerank else None
            run = run_eval(todo, docs, llm, [cell.runner_system], cfg, embedder, write, reranker, index_store=store)
            result.tokens_estimated = result.tokens_estimated or run.tokens_estimated  # e.g. a server omitting usage
    return result


# -- summary -------------------------------------------------------------------------

SUMMARY_METRICS = ("exact", "fuzzy", "evidence_recall", "tool_calls", "total_tokens", "latency_s")
_PCT = {"exact", "fuzzy", "evidence_recall"}


def _floats(rows: Sequence[Dict[str, str]], metric: str) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for r in rows:
        v = r.get(metric, "")
        out.append(None if v == "" else float(v == "True") if v in ("True", "False") else float(v))
    return out


_ABBREV = {"chunk_size": "cs", "top_k": "k", "max_steps": "steps", "retriever": "", "rerank": "rerank"}


def cell_label(params: Sequence[str]) -> str:
    """Short name for a cell from its :data:`PARAM_FIELDS` values, e.g. ``react cs=128 steps=4 bm25``.

    Axes the system ignores (empty) and ``rerank=none`` are left out.
    """
    system, *axes = params
    parts = [system]
    for name, value in zip(AXES, axes):
        if not value or (name == "rerank" and value == "none"):
            continue
        parts.append(f"{_ABBREV[name]}={value}" if _ABBREV[name] else value)
    return " ".join(parts)


def cell_values(rows: Sequence[Dict[str, str]], metric: str) -> Dict[str, Dict[Tuple, Optional[float]]]:
    """cell label -> {(doc_id, id): value} for ablation CSV rows."""
    labelled = [{**r, "cell": cell_label([r[f] for f in PARAM_FIELDS])} for r in rows]
    return values_by_system(labelled, metric, system_key="cell")


def best_cell(values: Dict[str, Dict[Tuple, Optional[float]]], metric: str) -> Optional[str]:
    """The cell with the best mean ``metric`` (lowest for cost metrics, highest otherwise)."""
    means = {}
    for label, per_q in values.items():
        defined = [v for v in per_q.values() if v is not None]
        if defined:
            means[label] = sum(defined) / len(defined)
    if not means:
        return None
    pick = min if metric in LOWER_IS_BETTER else max
    return pick(means, key=lambda k: means[k])


def format_ablation(result: AblationResult, *, n_boot: int = 2000, seed: Optional[int] = 0,
                    sig_metric: str = "fuzzy") -> str:
    """Markdown: one row per cell (mean [95% bootstrap CI]); ``-`` marks an axis the system ignores.

    With two or more evaluated cells, a second table tests every cell against the best one on
    ``sig_metric`` (paired over the same questions, Holm-corrected).

    Only the grid's cells and, when ``result.item_keys`` is set, only those questions are summarized,
    so rows left in the CSV by a run with a different grid or question set don't leak in.
    """
    metrics = list(SUMMARY_METRICS)
    if any(r.get("cost_usd") for r in result.rows):
        metrics.append("cost_usd")
    by_cell: Dict[Tuple[str, ...], List[Dict[str, str]]] = {}
    for r in result.rows:
        if result.item_keys and (r["doc_id"], r["id"]) not in result.item_keys:
            continue
        by_cell.setdefault(tuple(r[f] for f in PARAM_FIELDS), []).append(r)

    lines = ["| " + " | ".join(PARAM_FIELDS) + " | n | " + " | ".join(metrics) + " |",
             "|" + "---|" * (len(PARAM_FIELDS) + 1 + len(metrics))]
    partial = 0
    for cell in result.cells:
        rows = by_cell.get(cell.key, [])
        params = [v or "-" for v in cell.key]
        if not rows:
            lines.append("| " + " | ".join(params) + " | 0 | " + " | ".join("n/a" for _ in metrics) + " |")
            partial += 1
            continue
        cells = []
        for m in metrics:
            est = bootstrap_ci(_floats(rows, m), n_boot=n_boot, seed=seed)
            cells.append(est.fmt(5) if m == "cost_usd" else est.fmt(1 if m in _PCT else 2, pct=m in _PCT))
        n = f"{len(rows)}" if len(rows) >= result.n_items else f"{len(rows)}*"
        partial += len(rows) < result.n_items
        lines.append("| " + " | ".join(params) + f" | {n} | " + " | ".join(cells) + " |")

    if sig_metric not in METRICS:
        raise ValueError(f"unknown metric {sig_metric!r}; choose from {', '.join(METRICS)}")
    grid_rows = [r for c in result.cells for r in by_cell.get(c.key, [])]
    values = cell_values(grid_rows, sig_metric)
    best = best_cell(values, sig_metric) if len(values) > 1 else None
    if best is not None:
        comps = compare_systems(values, sig_metric, baseline=best, n_boot=n_boot, seed=seed)
        what = f"{sig_metric} (%)" if sig_metric in _PCT else sig_metric
        lines += ["", f"Paired significance on {what} against the best cell ({best}), same questions:", "",
                  format_significance(comps)]

    notes = ["Cells are mean [95% bootstrap CI] over questions; overlap is "
             "overlap_ratio x chunk_size; retrieve = single-pass retrieval with the given retriever."]
    if best is not None:
        notes.append("Significance: exact McNemar test for exact/fuzzy, paired bootstrap otherwise; p (Holm) "
                     "corrects for the number of cells compared. With few questions nothing may reach significance.")
    if partial:
        notes.append(f"{partial} cell(s) marked * or n/a are incomplete; rerun with the same --out to resume.")
    if result.tokens_estimated:
        notes.append("Token counts are estimated (~4 chars/token); the backend reported no usage.")
    if n_err := sum(1 for rows in by_cell.values() for r in rows if r["error"]):
        notes.append(f"{n_err} backend error(s) counted as wrong answers.")
    return "\n".join(lines + [""] + [f"_{n}_" for n in notes])


# -- command line --------------------------------------------------------------------

def _csv_list(text: str, cast: Callable[[str], Any] = str) -> List[Any]:
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog("run_ablation.py"),
        description="Grid over chunk size, top-k, agent step budget, retriever and reranker. Appends one CSV row "
                    "per (cell, question) and writes a markdown table with bootstrap CIs; resumable.",
    )
    p.add_argument("datasets", nargs="+", help="JSONL datasets; each item's document is <dir>/<doc_id>.txt")
    p.add_argument("--doc", help="use this text file for every item instead of <dir>/<doc_id>.txt")
    p.add_argument("--systems", default=",".join(DEFAULT_ABLATION_SYSTEMS),
                   help=f"comma-separated subset of {','.join(ABLATION_SYSTEMS)} (default: "
                        f"{','.join(DEFAULT_ABLATION_SYSTEMS)})")
    p.add_argument("--chunk-sizes", default="128,256", help="words per chunk (default: 128,256)")
    p.add_argument("--top-ks", default="3,5", help="retrieved chunks (default: 3,5)")
    p.add_argument("--max-steps", default="6", help="agent tool-call budgets (default: 6)")
    p.add_argument("--retrievers", default="bm25", help=f"subset of {','.join(SEARCH_RETRIEVERS)} (default: bm25)")
    p.add_argument("--rerankers", default="none", help=f"subset of {','.join(RERANKERS)} (default: none)")
    p.add_argument("--overlap-ratio", type=float, default=0.25, help="chunk overlap as a fraction (default: 0.25)")
    p.add_argument("--rerank-depth", type=int, default=20, help="candidates read before reranking (default: 20)")
    p.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2",
                   help="cross-encoder model for the cross-encoder reranker")
    p.add_argument("--backend", choices=("openai", "hf"), default="openai",
                   help="openai: any OpenAI-compatible endpoint, key from DOLPHIN_API_KEY; hf: local 4-bit Qwen")
    p.add_argument("--model", help="model name (openai: DOLPHIN_MODEL or gpt-4o-mini)")
    p.add_argument("--base-url", help="OpenAI-compatible base URL (default: DOLPHIN_BASE_URL or OpenAI)")
    p.add_argument("--embedder", choices=("minilm", "hashing"), default="minilm",
                   help="for semantic/hybrid retrieval and rag: minilm (downloads once) or hashing (offline)")
    p.add_argument("--types", help="only these question types (comma-separated)")
    p.add_argument("--limit", type=int, help="only the first N questions (after --types)")
    p.add_argument("--prices", help="USD per 1M tokens as IN,OUT (e.g. 0.15,0.60) to report cost")
    p.add_argument("--max-errors", type=int, default=5, help="abort after this many backend errors (default: 5)")
    p.add_argument("--workers", type=int, default=1,
                   help="questions of a cell evaluated concurrently (default: 1; openai backend only)")
    p.add_argument("--sig-metric", choices=METRICS, default="fuzzy",
                   help="metric for the paired tests against the best cell (default: fuzzy)")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default: 2000)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    p.add_argument("--out", default="results/ablation.csv",
                   help="CSV path, resumed if it exists; the table goes next to it as .md "
                        "(default: results/ablation.csv)")
    p.add_argument("--charts", nargs="?", const="", metavar="DIR",
                   help="also write accuracy-vs-tokens and accuracy-by-type charts, one point / bar per cell (data "
                        "CSVs; images need matplotlib) to DIR (default: charts/ next to --out)")
    p.add_argument("--chart-format", choices=FORMATS, default="png", help="chart image format (default: png)")
    p.add_argument("--fresh", action="store_true", help="discard rows already in --out and start over")
    p.add_argument("--dry-run", action="store_true", help="list the cells and question count, run nothing")
    p.add_argument("--quiet", action="store_true", help="no per-question progress on stderr")
    return p


def main(argv: Optional[List[str]] = None, *, llm: Optional[LLM] = None, embedder: Any = None,
         rerankers: Optional[Callable[[str], RerankerSpec]] = None,
         stdout: TextIO = sys.stdout, stderr: TextIO = sys.stderr) -> int:
    """Run the ablation. ``llm``/``embedder``/``rerankers`` override the CLI choices (tests, notebooks).

    Returns 0 on success, 1 on a backend failure (finished rows are kept), 2 on bad usage or input.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        grid = AblationGrid(
            chunk_sizes=_csv_list(args.chunk_sizes, int), top_ks=_csv_list(args.top_ks, int),
            max_steps=_csv_list(args.max_steps, int), retrievers=_csv_list(args.retrievers),
            rerankers=_csv_list(args.rerankers), systems=_csv_list(args.systems), overlap_ratio=args.overlap_ratio,
        )
        prices = _parse_prices(args.prices) if args.prices else None
        EvalConfig(rerank_depth=args.rerank_depth, workers=args.workers)  # validate early
        if args.workers > 1 and args.backend == "hf" and llm is None:
            raise ValueError("--workers > 1 needs an HTTP backend (--backend openai); a local model runs one at a time")
        items, docs = load_datasets(args.datasets, args.doc)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=stderr)
        return 2
    if args.types:
        wanted = {t.strip() for t in args.types.split(",")}
        if bad := wanted - set(QUESTION_TYPES):
            parser.error(f"unknown type(s): {', '.join(sorted(bad))}")
        items = [it for it in items if it.type in wanted]
    if args.limit is not None:
        items = items[: max(args.limit, 0)]
    if not items:
        print("error: no questions to evaluate", file=stderr)
        return 2
    cells = grid.cells()
    if args.dry_run:
        for cell in cells:
            print(" ".join(f"{k}={v or '-'}" for k, v in cell.params().items()), file=stdout)
        print(f"{len(cells)} cells x {len(items)} questions = {len(cells) * len(items)} evaluations", file=stdout)
        return 0
    if problems := check_evidence(items, docs):
        print(f"warning: {len(problems)} evidence problem(s), e.g. {problems[0]}", file=stderr)

    owns_llm = llm is None
    embedder_name = type(embedder).__name__ if embedder is not None else ""
    try:
        llm = llm or _build_llm(args)
        if embedder is None and any(c.needs_embedder for c in cells):
            embedder = _build_embedder(args.embedder)
            embedder_name = args.embedder
    except (OSError, ValueError, ImportError) as e:
        print(f"error: {e}", file=stderr)
        return 2

    total = len(cells) * len(items)
    count = 0

    def progress(cell: Cell, row: EvalRow) -> None:
        nonlocal count
        count += 1  # counted even with --quiet: an aborted run still records how many rows it added
        if args.quiet:
            return
        s = row.score
        mark = "ERR" if row.error else ("ok " if s.fuzzy else "-- ")
        label = " ".join(v for v in cell.key if v)
        print(f"[{count}] {mark} {label}: {s.id} {s.prediction[:50]!r}", file=stderr)

    out = Path(args.out)
    code = 0
    meter = MeteredLLM(llm)  # this invocation's spend, for the manifest (also after an abort)
    try:
        result = run_ablation(items, docs, meter, grid, out, embedder=embedder,
                              rerankers=rerankers or default_rerankers(args.rerank_model), fresh=args.fresh,
                              rerank_depth=args.rerank_depth, prices=prices, max_errors=args.max_errors,
                              progress=progress, workers=args.workers)
    except LLMError as e:
        print(f"error: {e}\nfinished rows are in {out}; rerun the same command to resume", file=stderr)
        code = 1
        result = AblationResult(cells, read_results(out), ran=count, tokens_estimated=meter.estimated,
                                n_items=len(items), item_keys={(it.doc_id, it.id) for it in items})
    except (OSError, ValueError, ImportError) as e:
        print(f"error: {e}", file=stderr)
        return 2
    finally:
        close = getattr(llm, "close", None)
        if owns_llm and callable(close):
            close()

    if result.ran or args.fresh:  # rows were added: record who produced them
        settings = {"systems": list(grid.systems), "chunk_sizes": list(grid.chunk_sizes), "top_ks": list(grid.top_ks),
                    "max_steps": list(grid.max_steps), "retrievers": list(grid.retrievers),
                    "rerankers": list(grid.rerankers), "overlap_ratio": grid.overlap_ratio,
                    "embedder": embedder_name, "workers": args.workers, "evaluated": result.ran,
                    "resumed": result.skipped}
        write_manifest(out, "ablation", RunRecord.for_llm(llm, command=prog("run_ablation.py"),
                                                          datasets=list(args.datasets), questions=len(items),
                                                          settings=settings,
                                                          usage=TokenUsage.from_meter(meter, prices)),
                       append=not args.fresh)
    summary = format_ablation(result, n_boot=args.n_boot, seed=args.seed, sig_metric=args.sig_metric)
    out.with_suffix(".md").write_text(summary + "\n", encoding="utf-8")
    print(summary, file=stdout)
    print(f"\n{result.ran} evaluated, {result.skipped} resumed of {total}; wrote {out} and "
          f"{out.with_suffix('.md')}", file=stderr)
    if args.charts is not None:
        # same rows as the summary: this grid's cells on this run's questions
        keys = {c.key for c in result.cells}
        rows = [r for r in result.rows if _row_key(r)[0] in keys and _row_key(r)[1:] in result.item_keys]
        try:
            if rows:
                charts_for_run(rows, ABLATION_CSV_FIELDS, args.charts or out.parent / "charts",
                               metric=args.sig_metric, fmt=args.chart_format, n_boot=args.n_boot, seed=args.seed,
                               stderr=stderr)
        except (OSError, ValueError) as e:
            print(f"error: charts: {e}", file=stderr)
            return 2
    return code
