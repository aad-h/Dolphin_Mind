"""Compare QA systems on an eval dataset: ``python run_agent_eval.py data/moby.jsonl``.

Systems (all share one chat backend and the same context budget):

* ``truncation``   the first ``context_words`` words of the document in one prompt
* ``rag``          plain RAG: fixed word windows (no overlap, sentence-blind), top-k by
                   embedding similarity, pasted best-first
* ``dolphinmind``  sentence-aware overlapping chunks, top-k, reassembled in document order
* ``bm25``         the ``dolphinmind`` pipeline with BM25 keyword ranking instead of embeddings (opt-in)
* ``hybrid``       the ``dolphinmind`` pipeline with both rankings fused by reciprocal rank (opt-in)
* ``react``        :class:`~dolphinmind.agent.ReActAgent` with ``search_doc`` / ``grep`` /
                   ``read_section`` / ``calculator``, citing the chunks it read
* ``multi``        :class:`~dolphinmind.agent.MultiAgent`: planner -> ReAct workers ->
                   verifier -> synthesis (opt-in via ``--systems``; several calls per question)

Single-pass systems "cite" the context they were given, so for them
``evidence_recall`` measures retrieval recall (did the evidence reach the model?);
for the agents it is citation faithfulness. ``context_words`` defaults to
``top_k * chunk_size`` so truncation gets the same word budget as retrieval.

With a reranker (``--rerank cross-encoder|llm``) every retrieval system (``rag``,
``dolphinmind``, ``bm25``, ``hybrid`` and the agents' ``search_doc``) reads its ranking to
``rerank_depth`` candidates and keeps the top-k the reranker scores highest; an LLM
reranker's calls go through the same metered backend, so they count towards each
question's tokens. ``truncation`` is unaffected.

The agents' ``search_doc`` ranks with embeddings when an embedder is given and with BM25
otherwise; ``EvalConfig.search_retriever`` (``--search-retriever``) picks ``semantic``,
``bm25`` or ``hybrid`` explicitly.

Token counts come from the backend's own usage counter when it has one
(:class:`~dolphinmind.agent.OpenAICompatLLM`); otherwise they are estimated at
~4 characters per token and the summary says so. Questions whose backend call
fails count as wrong (prediction ``"[error]"``).

``EvalConfig.workers`` (``--workers N``) evaluates up to N (question, system) pairs at once in
a thread pool sharing the one backend. Tokens are attributed per question through a context
variable rather than by diffing the shared counter, so the counts stay exact; rows, progress
callbacks and the CSV keep the sequential order, and the backend error limit still applies.
Latency is wall time per question, so it includes any wait for a busy backend.

``EvalConfig.repeats`` (``--repeats N``) answers every question N times, each run under its own
sampling seed (``sample_seed + run``, default seeds 0..N-1) and, if set, ``temperature``; both are
passed to the backend through :func:`~dolphinmind.agent.llm.sampling`. Rows carry their run number
(``repeat``), the summary's CIs resample questions and then runs within each question, a
``run sd`` column gives the spread of per-run accuracy, and paired tests compare per-question
means over the runs. Backends that ignore seeds (scripted ones) give identical runs.
"""

from __future__ import annotations

import argparse
import contextvars
import csv
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO, Tuple, Union, cast

from ..agent.budget import estimate_tokens, metered_chat, reports_usage  # noqa: F401 - estimate_tokens re-exported
from ..agent.llm import LLM, LLMError, Message, sampling
from ..agent.multi import MultiAgent, MultiAgentResult
from ..agent.react import AgentResult, ReActAgent
from ..agent.tools import Document, Toolbox
from ..rerank import CrossEncoderReranker, LLMReranker, Reranker, rerank
from ..retrieval import BM25Retriever, HashingEmbedder, HybridRetriever, Retriever, SemanticRetriever, fixed_chunks
from ..scripts import prog
from .charts import FORMATS, charts_for_run
from .dataset import DIFFICULTIES, QUESTION_TYPES, UNANSWERABLE, EvalItem, check_evidence, load_jsonl
from .errors import AGENT_SYSTEMS as _AGENTS
from .errors import CORRECTNESS, error_breakdown, format_errors
from .manifest import RunRecord, TokenUsage, manifest_path, write_manifest
from .metrics import METRICS, QuestionScore, repeat_spread, score_question, summarize
from .significance import compare_systems, format_significance, mean_defined

SYSTEMS = ("truncation", "rag", "dolphinmind", "bm25", "hybrid", "react", "multi")
# opt-in: the retrieval variants, and "multi", which costs several LLM calls per question
DEFAULT_SYSTEMS = ("truncation", "rag", "dolphinmind", "react")
_NEEDS_EMBEDDER = frozenset({"rag", "dolphinmind", "hybrid"})
ERROR_ANSWER = "[error]"
RERANKERS = ("none", "cross-encoder", "llm")
SEARCH_RETRIEVERS = ("semantic", "bm25", "hybrid")  # what the agents' search_doc can rank with
# a Reranker, or a factory given the run's metered backend (so LLM reranking calls are counted)
RerankerSpec = Union[Reranker, Callable[[LLM], Reranker], None]

ANSWER_SYSTEM = (
    "Answer the question using only the context. Reply with the short answer and nothing else. "
    f'If the context does not contain the answer, reply "{UNANSWERABLE}".'
)
ANSWER_PROMPT = "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"


@dataclass
class EvalConfig:
    """Knobs shared by every system so the comparison is like for like."""

    chunk_size: int = 256
    overlap: int = 64
    top_k: int = 5
    context_words: Optional[int] = None
    max_steps: int = 6
    prices: Optional[Tuple[float, float]] = None  # USD per 1M (input, output) tokens
    max_errors: int = 5
    rerank_depth: int = 20  # candidates read from the base ranking when a reranker is set
    search_retriever: Optional[str] = None  # agents' search_doc: None = semantic with an embedder, else bm25
    workers: int = 1  # (question, system) pairs evaluated concurrently against the shared backend
    repeats: int = 1  # runs per question, each with its own sampling seed
    temperature: Optional[float] = None  # sampling temperature override; None keeps the backend's
    sample_seed: Optional[int] = None  # seed of the first run (run r uses sample_seed + r); None: 0 when repeating

    def __post_init__(self) -> None:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        if min(self.chunk_size, self.top_k, self.max_steps, self.rerank_depth, self.workers, self.repeats) < 1:
            raise ValueError("chunk_size, top_k, max_steps, rerank_depth, workers and repeats must be >= 1")
        if self.temperature is not None and self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.context_words is not None and self.context_words < 1:
            raise ValueError("context_words must be >= 1")
        if self.search_retriever is not None and self.search_retriever not in SEARCH_RETRIEVERS:
            raise ValueError(f"search_retriever must be one of {', '.join(SEARCH_RETRIEVERS)}")

    @property
    def budget_words(self) -> int:
        return self.context_words or self.top_k * self.chunk_size

    def run_seed(self, run: int) -> Optional[int]:
        """The sampling seed of run ``run`` (0-based); ``None`` (backend default) for a single unseeded run."""
        if self.sample_seed is None and self.repeats == 1:
            return None
        return (self.sample_seed or 0) + run


# -- token metering ------------------------------------------------------------------

class MeteredLLM:
    """Wrap an :class:`~dolphinmind.agent.llm.LLM` and count calls and tokens.

    Uses the backend's per-call usage (``chat_with_usage``) when it reports one, otherwise
    estimates tokens from message lengths. Whether a call was estimated is decided per call,
    so a backend that has ``chat_with_usage`` but whose server omits usage is caught too;
    ``estimated_calls`` counts those calls. Counting is thread-safe, so the parallel workers
    of a multi-agent run are metered exactly.

    :meth:`tally` additionally attributes calls to one unit of work (e.g. one question) while
    other threads use the same meter: every call made in the current context, including from
    threads started with ``asyncio.to_thread`` (which copy the context), is added to it.
    """

    def __init__(self, llm: LLM):
        self.llm = llm
        self._may_estimate = not reports_usage(llm)
        self.calls = self.prompt_tokens = self.completion_tokens = self.estimated_calls = 0
        self._lock = threading.Lock()
        # one variable per meter, so nested meters never charge each other's tallies
        self._tally: contextvars.ContextVar[Optional[List[int]]] = contextvars.ContextVar(
            f"metered_llm_tally_{id(self)}", default=None)

    def tally(self) -> List[int]:
        """Start attributing calls in the current context to a new ``[prompt, completion]`` pair and return it.

        Run the work in a fresh context (``contextvars.copy_context().run``) so the tally ends with it.
        """
        counts = [0, 0]
        self._tally.set(counts)
        return counts

    @property
    def estimated(self) -> bool:
        """Some counted tokens are ~4 chars/token estimates (before any call: whether they would be)."""
        return self.estimated_calls > 0 or (self.calls == 0 and self._may_estimate)

    def chat_with_usage(self, messages: List[Message]) -> Tuple[str, Optional[Tuple[int, int]]]:
        reply, (p, c), estimated = metered_chat(self.llm, messages)
        with self._lock:
            self.prompt_tokens += p
            self.completion_tokens += c
            self.calls += 1
            self.estimated_calls += estimated
            if (counts := self._tally.get()) is not None:
                counts[0] += p
                counts[1] += c
        return reply, None if estimated else (p, c)

    def chat(self, messages: List[Message]) -> str:
        return self.chat_with_usage(messages)[0]

    def snapshot(self) -> Tuple[int, int]:
        return self.prompt_tokens, self.completion_tokens


# -- per-document indexes ------------------------------------------------------------

class DocIndex:
    """Chunkings and embedding indexes for one document, built lazily once and shared by all questions.

    The ``semantic`` / ``naive`` / ``bm25`` / ``hybrid`` properties are the plain rankings;
    :meth:`ranked` is what the systems search, i.e. the same ranking behind ``reranker`` if one is set.

    ``store`` lets several indexes over the same text, chunking and embedder share the expensive
    parts (chunks and built retrievers) while differing in ``top_k``, step budget or reranker, as in
    an ablation grid. The caller keys it, e.g. by ``(doc_id, chunk_size, overlap)``.
    """

    def __init__(self, text: str, cfg: EvalConfig, embedder: Any = None, reranker: Optional[Reranker] = None,
                 store: Optional[Dict[str, Any]] = None):
        self.text, self.cfg, self.embedder, self.reranker = text, cfg, embedder, reranker
        self._ranked: Dict[str, Retriever] = {}
        self._store: Dict[str, Any] = {} if store is None else store
        # lazy builds may be requested by several eval workers at once; reentrant because hybrid builds the others
        self._lock: threading.RLock = self._store.setdefault("lock", threading.RLock())
        if "doc" not in self._store:
            self._store["doc"] = Document(text, cfg.chunk_size, cfg.overlap)
            self._store["naive_chunks"] = fixed_chunks(text, cfg.chunk_size) or [text]
        self.doc: Document = self._store["doc"]
        self.naive_chunks: List[str] = self._store["naive_chunks"]
        if (self.doc.chunk_size, self.doc.overlap) != (cfg.chunk_size, cfg.overlap):
            raise ValueError("store was built with a different chunking")
        self._truncated: Optional[str] = None

    def _shared(self, key: str, build: Callable[[], Any]) -> Any:
        with self._lock:
            if key not in self._store:
                self._store[key] = build()
            return self._store[key]

    def _need_embedder(self) -> Any:
        if self.embedder is None:
            raise ValueError("this system needs an embedder")
        return self.embedder

    @property
    def truncated(self) -> str:
        with self._lock:
            if self._truncated is None:
                self._truncated = " ".join(self.text.split()[: self.cfg.budget_words])
            return self._truncated

    @property
    def semantic(self) -> SemanticRetriever:
        return self._shared("semantic", lambda: SemanticRetriever(
            embedding_model=self._need_embedder()).build(self.doc.chunks))

    @property
    def naive(self) -> SemanticRetriever:
        return self._shared("naive", lambda: SemanticRetriever(
            embedding_model=self._need_embedder()).build(self.naive_chunks))

    @property
    def bm25(self) -> BM25Retriever:
        return self._shared("bm25", lambda: BM25Retriever().build(self.doc.chunks))

    @property
    def hybrid(self) -> HybridRetriever:
        """Semantic + BM25 over the same chunks, sharing the two single-retriever indexes."""
        return self._shared("hybrid", lambda: HybridRetriever([self.semantic, self.bm25]).build(self.doc.chunks))

    @property
    def search_retriever(self) -> str:
        """The ranking behind the agents' ``search_doc``."""
        return self.cfg.search_retriever or ("semantic" if self.embedder is not None else "bm25")

    def ranked(self, name: str) -> Retriever:
        """The retriever named ``semantic``, ``naive``, ``bm25`` or ``hybrid``, reranked when a reranker is set."""
        with self._lock:
            if name not in self._ranked:
                self._ranked[name] = rerank(getattr(self, name), self.reranker, self.cfg.rerank_depth)
            return self._ranked[name]

    def toolbox(self) -> Toolbox:
        """A fresh agent toolbox for one question (``search_doc`` ranks with :attr:`search_retriever`).

        Each call returns a new :class:`Toolbox` over the shared, already-built index, so concurrent
        questions never mix up which chunks they were shown.
        """
        return Toolbox(self.doc, self.ranked(self.search_retriever))


# -- systems -------------------------------------------------------------------------

@dataclass
class Prediction:
    answer: str
    citations: List[int] = field(default_factory=list)
    cited_chunks: List[str] = field(default_factory=list)
    tool_calls: int = 0
    seen_chunks: Optional[List[str]] = None  # everything the model was shown; None: exactly the cited chunks
    dropped_citations: List[int] = field(default_factory=list)
    stopped: str = ""


def _ask(llm: LLM, context: str, question: str) -> str:
    messages = [{"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": ANSWER_PROMPT.format(context=context, question=question)}]
    return llm.chat(messages).strip()


def _truncation(llm: LLM, idx: DocIndex, question: str) -> Prediction:
    ctx = idx.truncated
    return Prediction(_ask(llm, ctx, question), [0], [ctx])


def _rag(llm: LLM, idx: DocIndex, question: str) -> Prediction:
    ids = [i for i, _ in idx.ranked("naive").search(question, idx.cfg.top_k)]  # best first
    chunks = [idx.naive_chunks[i] for i in ids]
    return Prediction(_ask(llm, "\n\n".join(chunks), question), ids, chunks)


def _retrieve_and_ask(llm: LLM, idx: DocIndex, retriever: Retriever, question: str) -> Prediction:
    """One prompt over the top-k sentence-aware chunks, reassembled in document order."""
    ids = sorted(i for i, _ in retriever.search(question, idx.cfg.top_k))
    chunks = [idx.doc.chunks[i] for i in ids]
    return Prediction(_ask(llm, "\n\n".join(chunks), question), ids, chunks)


def _dolphinmind(llm: LLM, idx: DocIndex, question: str) -> Prediction:
    return _retrieve_and_ask(llm, idx, idx.ranked("semantic"), question)


def _bm25(llm: LLM, idx: DocIndex, question: str) -> Prediction:
    return _retrieve_and_ask(llm, idx, idx.ranked("bm25"), question)


def _hybrid(llm: LLM, idx: DocIndex, question: str) -> Prediction:
    return _retrieve_and_ask(llm, idx, idx.ranked("hybrid"), question)


def _agent_prediction(res: Union[AgentResult, MultiAgentResult], toolbox: Toolbox) -> Prediction:
    chunks = toolbox.doc.chunks
    cited = [chunks[i] for i in res.citations if 0 <= i < len(chunks)]
    return Prediction(res.answer, list(res.citations), cited, res.tool_calls, seen_chunks=toolbox.shown(),
                      dropped_citations=list(res.dropped_citations), stopped=res.stopped)


def _react(llm: LLM, idx: DocIndex, question: str) -> Prediction:
    toolbox = idx.toolbox()
    return _agent_prediction(ReActAgent(llm, toolbox, max_steps=idx.cfg.max_steps).run(question), toolbox)


def _multi(llm: LLM, idx: DocIndex, question: str) -> Prediction:
    toolbox = idx.toolbox()
    return _agent_prediction(MultiAgent(llm, toolbox, max_steps=idx.cfg.max_steps).run(question), toolbox)


_RUNNERS: Dict[str, Callable[[LLM, DocIndex, str], Prediction]] = {
    "truncation": _truncation, "rag": _rag, "dolphinmind": _dolphinmind, "bm25": _bm25, "hybrid": _hybrid,
    "react": _react, "multi": _multi,
}


# -- evaluation loop -----------------------------------------------------------------

@dataclass
class EvalRow:
    """One (system, question) result: the score plus where it came from and any backend error."""

    score: QuestionScore
    doc_id: str = ""
    error: str = ""
    repeat: int = 0  # which run of the question (0-based), see EvalConfig.repeats

    def to_dict(self) -> Dict[str, Any]:
        d = self.score.to_dict()
        for k in ("citations", "dropped_citations"):
            d[k] = " ".join(map(str, d[k]))
        d["doc_id"], d["error"], d["repeat"] = self.doc_id, self.error, self.repeat
        return {k: ("" if v is None else v) for k, v in d.items()}


@dataclass
class EvalRun:
    rows: List[EvalRow]
    tokens_estimated: bool = False
    rerank: str = ""  # reranker name, empty when retrieval was not reranked
    rerank_depth: int = 0
    search_retriever: str = ""  # set when the agents' search_doc retriever was chosen explicitly

    def scores(self, system: Optional[str] = None) -> List[QuestionScore]:
        return [r.score for r in self.rows if system is None or r.score.system == system]

    def questions(self, system: Optional[str] = None) -> List[Tuple[str, str]]:
        """``(doc_id, question id)`` of each row in :meth:`scores` order, grouping a question's runs."""
        return [(r.doc_id, r.score.id) for r in self.rows if system is None or r.score.system == system]

    @property
    def repeats(self) -> int:
        """Number of distinct runs in the rows (1 for an ordinary run)."""
        return len({r.repeat for r in self.rows}) or 1

    @property
    def systems(self) -> List[str]:
        present = {r.score.system for r in self.rows}
        return [s for s in SYSTEMS if s in present]


def _needs_embedder(systems: Sequence[str], cfg: EvalConfig) -> set:
    """The systems among ``systems`` that cannot run without an embedder under ``cfg``."""
    need = set(_NEEDS_EMBEDDER.intersection(systems))
    if cfg.search_retriever in ("semantic", "hybrid"):
        need |= _AGENTS.intersection(systems)
    return need


def _run_concurrently(
    tasks: Sequence[Tuple[Any, ...]],
    evaluate: Callable[..., Tuple[EvalRow, Optional[LLMError]]],
    check: Callable[[Optional[LLMError]], None],
    record: Callable[[EvalRow], None],
    workers: int,
) -> None:
    """Evaluate ``tasks`` on a thread pool, handing results to ``record`` in task order.

    Results that finish early wait until every earlier task is done, so callers see exactly the
    sequential order (and an ablation CSV stays resumable). Failures are counted by ``check`` as
    they finish; once it raises, queued tasks are cancelled, running ones are waited for, the rows
    finished in order so far have been recorded, and the error propagates. Any other exception
    (e.g. from ``record`` or an interrupt) stops the run without recording anything further.
    """
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dolphin-eval")
    futures: Dict[Future, int] = {}
    done: Dict[int, EvalRow] = {}
    nxt = 0

    def flush() -> None:
        nonlocal nxt
        while nxt in done:
            row = done.pop(nxt)
            nxt += 1
            record(row)

    try:
        for i, task in enumerate(tasks):
            futures[pool.submit(contextvars.copy_context().run, evaluate, *task)] = i
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in sorted(finished, key=futures.__getitem__):  # deterministic error counting
                row, failure = fut.result()
                try:
                    check(failure)  # raises before the aborting row is kept, as in a sequential run
                except LLMError:
                    flush()  # keep everything that finished in order before the abort
                    raise
                done[futures[fut]] = row
            flush()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def run_eval(
    items: Sequence[EvalItem],
    docs: Dict[str, str],
    llm: LLM,
    systems: Sequence[str] = DEFAULT_SYSTEMS,
    cfg: Optional[EvalConfig] = None,
    embedder: Any = None,
    progress: Optional[Callable[[int, int, EvalRow], None]] = None,
    reranker: RerankerSpec = None,
    index_store: Optional[Dict[Tuple[str, int, int], Dict[str, Any]]] = None,
) -> EvalRun:
    """Run every system on every item; ``docs`` maps ``doc_id`` to document text.

    ``reranker`` reranks every retrieval system's candidates (see the module docstring); pass a
    factory taking the metered backend, e.g. ``LLMReranker``, to have its calls counted per question.
    ``index_store`` (an empty dict to start) keeps chunks and built retrievers keyed by
    ``(doc_id, chunk_size, overlap)`` so repeated calls with the same embedder don't re-embed.

    With ``cfg.workers > 1`` the (question, system) pairs run concurrently on a thread pool;
    ``progress`` is still called from the calling thread, in the same order as sequentially.
    With ``cfg.repeats > 1`` every pair is evaluated once per run (all of run 0, then run 1, ...),
    each run under its own sampling seed.

    Raises ``ValueError`` for unknown systems, missing documents or a missing
    embedder, and :class:`~dolphinmind.agent.llm.LLMError` once more than
    ``cfg.max_errors`` backend calls have failed.
    """
    cfg = cfg or EvalConfig()
    if bad := [s for s in systems if s not in _RUNNERS]:
        raise ValueError(f"unknown system(s): {', '.join(bad)}; choose from {', '.join(SYSTEMS)}")
    if embedder is None and (need := _needs_embedder(systems, cfg)):
        raise ValueError(f"system(s) {', '.join(sorted(need))} need an embedder")
    if missing := sorted({it.doc_id for it in items} - set(docs)):
        raise ValueError(f"no document text for doc_id(s): {', '.join(map(repr, missing))}")

    metered = MeteredLLM(llm)
    if not set(systems) - {"truncation"}:
        reranker = None  # nothing retrieves
    resolved: Optional[Reranker]
    if reranker is not None and (isinstance(reranker, type) or not hasattr(reranker, "score")):
        # a factory (e.g. the LLMReranker class) over the metered backend
        resolved = cast(Callable[[LLM], Reranker], reranker)(metered)
    else:
        resolved = cast(Optional[Reranker], reranker)
    indexes: Dict[str, DocIndex] = {}
    for item in items:  # built up front (chunking only; retrievers stay lazy) so workers share them
        if item.doc_id not in indexes:
            store = None if index_store is None else \
                index_store.setdefault((item.doc_id, cfg.chunk_size, cfg.overlap), {})
            indexes[item.doc_id] = DocIndex(docs[item.doc_id], cfg, embedder, resolved, store)
    tasks = [(item, system, r) for r in range(cfg.repeats) for item in items for system in systems]
    rows: List[EvalRow] = []
    errors, total = 0, len(tasks)

    def evaluate(item: EvalItem, system: str, run: int) -> Tuple[EvalRow, Optional[LLMError]]:
        counts = metered.tally()  # this question's tokens, whatever other workers are doing
        t0 = time.perf_counter()
        error, failure = "", None
        try:
            with sampling(cfg.temperature, cfg.run_seed(run)):
                pred = _RUNNERS[system](metered, indexes[item.doc_id], item.question)
        except LLMError as e:
            pred, error, failure = Prediction(ERROR_ANSWER), str(e) or type(e).__name__, e
        latency = time.perf_counter() - t0
        score = score_question(
            item, pred.answer, pred.cited_chunks, pred.citations, tool_calls=pred.tool_calls,
            prompt_tokens=counts[0], completion_tokens=counts[1], latency_s=latency,
            prices=cfg.prices, system=system,
            # what a failed run had already shown the model is lost, so leave it undefined
            seen_chunks=None if error else
            pred.cited_chunks if pred.seen_chunks is None else pred.seen_chunks,
            dropped_citations=pred.dropped_citations, stopped=pred.stopped,
        )
        return EvalRow(score, item.doc_id, error, run), failure

    def record(row: EvalRow) -> None:
        rows.append(row)
        if progress:
            progress(len(rows), total, row)

    def check(failure: Optional[LLMError]) -> None:
        nonlocal errors
        if failure is not None:
            errors += 1
            if errors > cfg.max_errors:
                raise LLMError(f"aborting after {errors} backend errors; last: {failure}") from failure

    if cfg.workers == 1 or total <= 1:
        for task in tasks:
            row, failure = contextvars.copy_context().run(evaluate, *task)
            check(failure)
            record(row)
    else:
        _run_concurrently(tasks, evaluate, check, record, cfg.workers)
    name = getattr(resolved, "name", "rerank") if resolved is not None else ""
    return EvalRun(rows, tokens_estimated=metered.estimated, rerank=name,
                   rerank_depth=cfg.rerank_depth if resolved is not None else 0,
                   search_retriever=(cfg.search_retriever or "") if _AGENTS.intersection(systems) else "")


# -- reporting -----------------------------------------------------------------------

CSV_FIELDS = ("system", "doc_id", "id", "type", "gold", "prediction", "exact", "fuzzy", "f1",
              "evidence_recall", "citation_precision", "citations", "tool_calls", "prompt_tokens",
              "completion_tokens", "total_tokens", "latency_s", "cost_usd", "error", "seen_recall",
              "dropped_citations", "stopped", "difficulty", "repeat")


def write_csv(run: EvalRun, path: str | Path) -> None:
    """One row per (system, question)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for row in run.rows:
            w.writerow({k: row.to_dict()[k] for k in CSV_FIELDS})


_PCT = {"exact", "fuzzy", "f1", "evidence_recall", "citation_precision"}


def paired_values(run: EvalRun, metric: str) -> Dict[str, Dict[Tuple[str, str], Optional[float]]]:
    """system -> {(doc_id, question id): metric value}, systems in :data:`SYSTEMS` order.

    With repeated runs the value is the question's mean over its runs (``None`` if undefined in all).
    """
    runs: Dict[str, Dict[Tuple[str, str], List[Optional[float]]]] = {s: {} for s in run.systems}
    for r in run.rows:
        v = getattr(r.score, metric)
        runs[r.score.system].setdefault((r.doc_id, r.score.id), []).append(None if v is None else float(v))
    return {s: {k: mean_defined(vs) for k, vs in per_q.items()} for s, per_q in runs.items()}


def run_spread(run: EvalRun, system: str, metric: str = "fuzzy") -> Any:
    """:class:`~dolphinmind.eval.metrics.Spread` of ``system``'s per-run mean ``metric``."""
    by_run: Dict[int, List[Optional[float]]] = {}
    for r in run.rows:
        if r.score.system == system:
            v = getattr(r.score, metric)
            by_run.setdefault(r.repeat, []).append(None if v is None else float(v))
    return repeat_spread(by_run)


def format_comparison(run: EvalRun, *, n_boot: int = 2000, seed: Optional[int] = 0, sig_metric: str = "fuzzy",
                      baseline: Optional[str] = None) -> str:
    """Markdown: overall metrics per system, fuzzy accuracy per question type and per difficulty level (when the
    dataset records one; 95% bootstrap CIs), wrong answers by cause, then paired significance tests on
    ``sig_metric`` between systems (all pairs, or each vs ``baseline``).

    With repeated runs ``n`` counts questions, the CIs resample runs as well as questions, and a
    ``run sd`` column shows the spread of the per-run accuracy (``sig_metric`` if it is a correctness
    metric, else fuzzy)."""
    metrics = ["exact", "fuzzy", "evidence_recall", "tool_calls", "total_tokens", "latency_s"]
    if any(s.cost_usd is not None for s in run.scores()):
        metrics.append("cost_usd")
    repeats = run.repeats
    summaries = {s: summarize(run.scores(s), by_difficulty=True, n_boot=n_boot, seed=seed,
                              clusters=run.questions(s) if repeats > 1 else None) for s in run.systems}
    correct_by = sig_metric if sig_metric in CORRECTNESS else "fuzzy"

    def cell(est: Any, m: str) -> str:
        if m == "cost_usd":
            return est.fmt(5)
        return est.fmt(1 if m in _PCT else 2, pct=m in _PCT)

    spread_col = [f"{correct_by} run sd (min-max)"] if repeats > 1 else []
    lines = ["| system | n | " + " | ".join(metrics + spread_col) + " |",
             "|" + "---|" * (len(metrics) + len(spread_col) + 2)]
    for system, summ in summaries.items():
        est = summ["all"]
        cells = [cell(est[m], m) for m in metrics]
        if spread_col:
            cells.append(run_spread(run, system, correct_by).fmt(1, pct=True))
        lines.append(f"| {system} | {est['exact'].n} | " + " | ".join(cells) + " |")

    types = [t for t in QUESTION_TYPES if any(t in summ for summ in summaries.values())]
    if types:
        lines += ["", "Fuzzy accuracy (%) by question type:", "",
                  "| system | " + " | ".join(types) + " |", "|" + "---|" * (len(types) + 1)]
        for system, summ in summaries.items():
            lines.append(f"| {system} | " + " | ".join(
                cell(summ[t]["fuzzy"], "fuzzy") if t in summ else "n/a" for t in types) + " |")

    levels = [d for d in DIFFICULTIES if any(d in summ for summ in summaries.values())]
    if levels:
        lines += ["", "Fuzzy accuracy (%) by difficulty:", "",
                  "| system | " + " | ".join(f"{d} (n)" for d in levels) + " |", "|" + "---|" * (len(levels) + 1)]
        for system, summ in summaries.items():
            lines.append(f"| {system} | " + " | ".join(
                f"{cell(summ[d]['fuzzy'], 'fuzzy')} ({summ[d]['fuzzy'].n})" if d in summ else "n/a"
                for d in levels) + " |")

    errors = error_breakdown([r.to_dict() for r in run.rows], metric=correct_by)
    any_wrong = any(b.wrong for b in errors.values())
    if any_wrong:
        errors = {(s,): errors[(s,)] for s in run.systems}  # same row order as the other tables
        lines += ["", f"Wrong answers ({correct_by}) by cause, count (% of the system's wrong answers):", "",
                  format_errors(errors)]

    if len(run.systems) > 1:
        if sig_metric not in METRICS:
            raise ValueError(f"unknown metric {sig_metric!r}; choose from {', '.join(METRICS)}")
        comps = compare_systems(paired_values(run, sig_metric), sig_metric, baseline=baseline, n_boot=n_boot,
                                seed=seed)
        what = f"{sig_metric} (%)" if sig_metric in _PCT else sig_metric
        vs = f" against {baseline}" if baseline else ""
        lines += ["", f"Paired significance on {what}{vs}, same questions:", "", format_significance(comps)]

    notes = ["Cells are mean [95% bootstrap CI]; evidence_recall is retrieval recall for single-pass systems."]
    if repeats > 1:
        notes.append(f"{repeats} runs per question: n counts questions, CIs resample questions and then runs, "
                     f"run sd is the standard deviation of the per-run {correct_by} accuracy (min-max in brackets); "
                     "wrong-answer counts include every run.")
    if any_wrong:
        notes.append("retrieval_miss: some evidence never reached the model; wrong_abstention / wrong_answer: all of "
                     "it did. Examples: run_error_analysis.py CSV --examples 3.")
    if len(run.systems) > 1:
        if repeats > 1:
            test = "paired bootstrap of the per-question difference of means over the runs"
        elif sig_metric in ("exact", "fuzzy"):
            test = "exact McNemar test on the questions only one system got right"
        else:
            test = "paired bootstrap of the per-question difference"
        notes.append(f"Significance: {test}; p (Holm) corrects for the number of comparisons.")
    if run.search_retriever:
        notes.append(f"Agents' search_doc ranked with {run.search_retriever}.")
    if run.rerank:
        notes.append(f"Retrieval reranked by {run.rerank} from the top {run.rerank_depth} candidates "
                     "(truncation unaffected).")
    if run.tokens_estimated:
        notes.append("Token counts are estimated (~4 chars/token); the backend reported no usage.")
    if n_err := sum(1 for r in run.rows if r.error):
        notes.append(f"{n_err} backend error(s) counted as wrong answers.")
    return "\n".join(lines + [""] + [f"_{n}_" for n in notes])


# -- command line --------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog("run_agent_eval.py"),
        description="Compare truncation, plain RAG, DolphinMind retrieval and the ReAct agent (opt-in: BM25 and "
                    "hybrid retrieval, the multi-agent) on a JSONL benchmark. Writes a per-question CSV and a "
                    "markdown summary with bootstrap CIs.",
    )
    p.add_argument("datasets", nargs="+", help="JSONL datasets; each item's document is <dir>/<doc_id>.txt")
    p.add_argument("--doc", help="use this text file for every item instead of <dir>/<doc_id>.txt")
    p.add_argument("--systems", default=",".join(DEFAULT_SYSTEMS),
                   help=f"comma-separated subset of {','.join(SYSTEMS)} (default: {','.join(DEFAULT_SYSTEMS)})")
    p.add_argument("--backend", choices=("openai", "hf"), default="openai",
                   help="openai: any OpenAI-compatible endpoint, key from DOLPHIN_API_KEY; hf: local 4-bit Qwen")
    p.add_argument("--model", help="model name (openai: DOLPHIN_MODEL or gpt-4o-mini)")
    p.add_argument("--base-url", help="OpenAI-compatible base URL (default: DOLPHIN_BASE_URL or OpenAI)")
    p.add_argument("--embedder", choices=("minilm", "hashing"), default="minilm",
                   help="minilm: all-MiniLM-L6-v2 (downloads once); hashing: offline bag-of-words")
    p.add_argument("--types", help="only these question types (comma-separated)")
    p.add_argument("--limit", type=int, help="only the first N questions (after --types)")
    p.add_argument("--chunk-size", type=int, default=256, help="words per chunk (default: 256)")
    p.add_argument("--overlap", type=int, default=64, help="DolphinMind/agent chunk overlap (default: 64)")
    p.add_argument("--top-k", type=int, default=5, help="retrieved chunks (default: 5)")
    p.add_argument("--context-words", type=int, help="truncation budget (default: top-k * chunk-size)")
    p.add_argument("--rerank", choices=RERANKERS, default="none",
                   help="rerank retrieved candidates: cross-encoder (ms-marco-MiniLM-L-6-v2, downloads once) or "
                        "llm (the chat backend rates each candidate 0-10; one call per candidate)")
    p.add_argument("--rerank-depth", type=int, default=20,
                   help="candidates read from the base ranking before reranking (default: 20)")
    p.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2",
                   help="cross-encoder model for --rerank cross-encoder")
    p.add_argument("--search-retriever", choices=SEARCH_RETRIEVERS,
                   help="ranking behind the agents' search_doc (default: semantic, or bm25 with no embedder needed "
                        "when no other system needs one)")
    p.add_argument("--max-steps", type=int, default=6, help="agent tool-call budget (default: 6)")
    p.add_argument("--prices", help="USD per 1M tokens as IN,OUT (e.g. 0.15,0.60) to report cost")
    p.add_argument("--max-errors", type=int, default=5, help="abort after this many backend errors (default: 5)")
    p.add_argument("--workers", type=int, default=1,
                   help="questions evaluated concurrently against the backend (default: 1; openai backend only)")
    p.add_argument("--repeats", type=int, default=1,
                   help="answer every question this many times, each run with its own sampling seed, so CIs "
                        "cover model variance too (default: 1)")
    p.add_argument("--temperature", type=float,
                   help="sampling temperature for every call (default: the backend's own, 0.2)")
    p.add_argument("--sample-seed", type=int,
                   help="sampling seed of the first run; run r uses SEED + r (default: unseeded for one run, "
                        "0 with --repeats). Not the bootstrap --seed")
    p.add_argument("--baseline", help="compare every other system against this one in the significance table "
                                      "(default: all pairs)")
    p.add_argument("--sig-metric", choices=METRICS, default="fuzzy",
                   help="metric for the paired significance tests (default: fuzzy)")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default: 2000)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    p.add_argument("--out", default="results/agent_eval.csv",
                   help="CSV path; the summary goes next to it as .md (default: results/agent_eval.csv)")
    p.add_argument("--charts", nargs="?", const="", metavar="DIR",
                   help="also write accuracy-vs-tokens and accuracy-by-type charts (data CSVs; images need "
                        "matplotlib) to DIR (default: charts/ next to --out)")
    p.add_argument("--chart-format", choices=FORMATS, default="png", help="chart image format (default: png)")
    p.add_argument("--quiet", action="store_true", help="no per-question progress on stderr")
    return p


def load_datasets(paths: Sequence[str], doc_override: Optional[str] = None) -> Tuple[List[EvalItem], Dict[str, str]]:
    """Load items from JSONL files and the document text each ``doc_id`` refers to."""
    items: List[EvalItem] = []
    docs: Dict[str, str] = {}
    override = Path(doc_override).read_text(encoding="utf-8") if doc_override else None
    seen: set[Tuple[str, str]] = set()
    for path in map(Path, paths):
        for item in load_jsonl(path):
            if not item.doc_id:
                item.doc_id = path.stem
            if (item.doc_id, item.id) in seen:
                raise ValueError(f"{path}: duplicate id {item.id!r} for doc {item.doc_id!r}")
            seen.add((item.doc_id, item.id))
            if item.doc_id not in docs:
                docs[item.doc_id] = override if override is not None else \
                    (path.parent / f"{item.doc_id}.txt").read_text(encoding="utf-8")
            items.append(item)
    return items, docs


def _parse_prices(text: str) -> Tuple[float, float]:
    try:
        a, b = (float(x) for x in text.split(","))
    except ValueError:
        raise ValueError("--prices must be IN,OUT, e.g. 0.15,0.60") from None
    return a, b


def _build_llm(args: argparse.Namespace) -> Any:
    if args.backend == "openai":
        from ..agent.llm import OpenAICompatLLM

        return OpenAICompatLLM(model=args.model, base_url=args.base_url)
    from ..agent.llm import HFChatLLM
    from ..models import QWEN, load_qwen

    model, tokenizer = load_qwen(args.model or QWEN)
    return HFChatLLM(model, tokenizer)


def _build_embedder(name: str) -> Any:
    if name == "hashing":
        return HashingEmbedder()
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def _build_reranker(args: argparse.Namespace) -> RerankerSpec:
    if args.rerank == "llm":
        return LLMReranker  # built on the run's metered backend
    if args.rerank == "cross-encoder":
        return CrossEncoderReranker(model_name=args.rerank_model)
    return None


def main(argv: Optional[List[str]] = None, *, llm: Optional[LLM] = None, embedder: Any = None,
         reranker: RerankerSpec = None, stdout: TextIO = sys.stdout, stderr: TextIO = sys.stderr) -> int:
    """Run the comparison. ``llm``/``embedder``/``reranker`` override the CLI choices (tests, notebooks).

    Returns 0 on success, 1 on a backend failure, 2 on bad usage or input.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    if not systems or any(s not in SYSTEMS for s in systems):
        parser.error(f"--systems must be a subset of {','.join(SYSTEMS)}")
    if args.baseline and args.baseline not in systems:
        parser.error(f"--baseline {args.baseline} is not one of --systems ({','.join(systems)})")
    try:
        cfg = EvalConfig(args.chunk_size, args.overlap, args.top_k, args.context_words, args.max_steps,
                         _parse_prices(args.prices) if args.prices else None, args.max_errors, args.rerank_depth,
                         args.search_retriever, workers=args.workers, repeats=args.repeats,
                         temperature=args.temperature, sample_seed=args.sample_seed)
        if args.workers > 1 and args.backend == "hf" and llm is None:
            raise ValueError("--workers > 1 needs an HTTP backend (--backend openai); a local model runs one at a time")
        items, docs = load_datasets(args.datasets, args.doc)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=stderr)
        return 2
    if args.types:
        wanted = {t.strip() for t in args.types.split(",")}
        if unknown := wanted - set(QUESTION_TYPES):
            parser.error(f"unknown type(s): {', '.join(sorted(unknown))}")
        items = [it for it in items if it.type in wanted]
    if args.limit is not None:
        items = items[: max(args.limit, 0)]
    if not items:
        print("error: no questions to evaluate", file=stderr)
        return 2
    if problems := check_evidence(items, docs):
        print(f"warning: {len(problems)} evidence problem(s), e.g. {problems[0]}", file=stderr)

    owns_llm = llm is None
    embedder_name = type(embedder).__name__ if embedder is not None else ""
    try:
        llm = llm or _build_llm(args)
        agents_need = _AGENTS.intersection(systems) and cfg.search_retriever in (None, "semantic", "hybrid")
        if embedder is None and (_NEEDS_EMBEDDER.intersection(systems) or agents_need):
            embedder = _build_embedder(args.embedder)
            embedder_name = args.embedder
        if reranker is None and set(systems) - {"truncation"}:
            reranker = _build_reranker(args)
    except (OSError, ValueError, ImportError) as e:
        print(f"error: {e}", file=stderr)
        return 2

    def progress(i: int, n: int, row: EvalRow) -> None:
        s = row.score
        mark = "ERR" if row.error else ("ok " if s.fuzzy else "-- ")
        which = f" (run {row.repeat + 1})" if cfg.repeats > 1 else ""
        print(f"[{i}/{n}] {mark} {s.system:<11} {s.id}{which}: {s.prediction[:60]!r}", file=stderr)

    meter = MeteredLLM(llm)  # whole-run totals for the manifest (run_eval meters per question)
    try:
        run = run_eval(items, docs, meter, systems, cfg, embedder, None if args.quiet else progress, reranker)
    except LLMError as e:
        print(f"error: {e}", file=stderr)
        return 1
    finally:
        close = getattr(llm, "close", None)
        if owns_llm and callable(close):
            close()

    out = Path(args.out)
    write_csv(run, out)
    settings = {"systems": systems, **asdict(cfg), "embedder": embedder_name, "rerank": run.rerank}
    write_manifest(out, "eval", RunRecord.for_llm(llm, command=prog("run_agent_eval.py"),
                                                  datasets=list(args.datasets), questions=len(items),
                                                  settings=settings, usage=TokenUsage.from_meter(meter, cfg.prices)))
    summary = format_comparison(run, n_boot=args.n_boot, seed=args.seed, sig_metric=args.sig_metric,
                                baseline=args.baseline)
    out.with_suffix(".md").write_text(summary + "\n", encoding="utf-8")
    print(summary, file=stdout)
    print(f"\nwrote {out}, {out.with_suffix('.md')} and {manifest_path(out)}", file=stderr)
    if args.charts is not None:
        try:
            charts_for_run([r.to_dict() for r in run.rows], CSV_FIELDS, args.charts or out.parent / "charts",
                           metric=args.sig_metric, fmt=args.chart_format, n_boot=args.n_boot, seed=args.seed,
                           stderr=stderr)
        except (OSError, ValueError) as e:
            print(f"error: charts: {e}", file=stderr)
            return 2
    return 0
