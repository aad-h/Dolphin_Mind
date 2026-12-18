"""Second-stage reranking: fetch many candidates with a cheap retriever, re-score them with a stronger model.

* :class:`CrossEncoderReranker` scores (query, passage) pairs jointly with a cross-encoder
  (``sentence-transformers``, imported lazily; the model downloads on first use).
* :class:`LLMReranker` asks a chat model to rate each passage's relevance from 0 to 10.
* :class:`RerankingRetriever` wraps any :class:`~dolphinmind.retrieval.Retriever`: it reads the
  base ranking to ``depth`` and keeps the ``top_k`` best by reranker score.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from .retrieval import Retriever

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


@runtime_checkable
class Reranker(Protocol):
    """Scores passages for a query; higher is more relevant. Scores need only be comparable within one call."""

    name: str

    def score(self, query: str, passages: Sequence[str]) -> List[float]: ...


class CrossEncoderReranker:
    """Cross-encoder relevance scores (default ``cross-encoder/ms-marco-MiniLM-L-6-v2``, CPU).

    ``model`` may be any object with ``predict(pairs, batch_size=...)`` returning one score per
    ``(query, passage)`` pair; when omitted, ``sentence_transformers.CrossEncoder`` is loaded.
    """

    name = "cross-encoder"

    def __init__(self, model: Any = None, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 batch_size: int = 32):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device="cpu")
        self.model, self.batch_size = model, batch_size

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        if not passages:
            return []
        scores = self.model.predict([(query, p) for p in passages], batch_size=self.batch_size)
        return [float(s) for s in scores]


RERANK_SYSTEM = (
    "You judge whether a passage helps answer a question. Rate its relevance from 0 (unrelated) to 10 "
    "(states the answer or a fact needed for it). Reply with the number only."
)
RERANK_PROMPT = "Question: {query}\n\nPassage:\n{passage}\n\nRelevance (0-10):"


class LLMReranker:
    """Pointwise LLM relevance judgments: one chat call per passage, score in ``[0, 10]``.

    Replies are parsed for their first number (clamped to the range); a reply with no number
    scores ``-1`` so it sorts below every judged passage. Backend errors propagate.
    Passages are cut to ``max_chars`` to bound the prompt.
    """

    name = "llm"

    def __init__(self, llm: Any, max_chars: int = 2000):
        if max_chars < 1:
            raise ValueError("max_chars must be >= 1")
        self.llm, self.max_chars = llm, max_chars

    @staticmethod
    def parse(reply: str) -> float:
        """The first number in ``reply`` clamped to ``[0, 10]``, or ``-1.0`` if there is none."""
        m = _NUMBER.search(reply)
        return -1.0 if m is None else min(max(float(m.group()), 0.0), 10.0)

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        out = []
        for passage in passages:
            messages = [{"role": "system", "content": RERANK_SYSTEM},
                        {"role": "user", "content": RERANK_PROMPT.format(query=query,
                                                                         passage=passage[: self.max_chars])}]
            out.append(self.parse(self.llm.chat(messages)))
        return out


class RerankingRetriever(Retriever):
    """Retrieve ``max(depth, top_k)`` candidates with ``base``, return the ``top_k`` the reranker scores highest.

    Ties keep the base ranking's order. Scores returned by :meth:`search` are the reranker's.
    The ``search_doc`` description is the base retriever's, since that decides what can be found.
    """

    def __init__(self, base: Retriever, reranker: Reranker, depth: int = 20):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.base, self.reranker, self.depth = base, reranker, depth
        self.name = f"{base.name}+{getattr(reranker, 'name', 'rerank')}"
        self.description = base.description
        self.chunks: List[str] = base.chunks if getattr(base, "chunks", None) else []

    def build(self, chunks: List[str]) -> "RerankingRetriever":
        """Index ``chunks`` in the base retriever unless it already covers them."""
        if not chunks:
            raise ValueError("no chunks to index")
        if self.base.chunks != chunks:
            self.base.build(chunks)
        self.chunks = chunks
        return self

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """Return ``(chunk_id, reranker score)`` for at most ``top_k`` chunks, best first."""
        if not self.chunks:
            raise RuntimeError("call build() first")
        k = int(top_k)
        if k < 1:
            return []
        ids = [i for i, _ in self.base.search(query, max(self.depth, k))]
        if not ids:
            return []
        scores = self.reranker.score(query, [self.chunks[i] for i in ids])
        if len(scores) != len(ids):
            raise ValueError(f"reranker returned {len(scores)} scores for {len(ids)} passages")
        order = sorted(range(len(ids)), key=lambda r: (-scores[r], r))[:k]
        return [(ids[r], float(scores[r])) for r in order]


def rerank(retriever: Retriever, reranker: Optional[Reranker], depth: int = 20) -> Retriever:
    """``retriever`` wrapped in a :class:`RerankingRetriever`, or unchanged when ``reranker`` is ``None``."""
    return retriever if reranker is None else RerankingRetriever(retriever, reranker, depth)
