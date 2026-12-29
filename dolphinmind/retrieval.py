"""Core DolphinMind pipeline: sentence-aware chunking + embedding, keyword (BM25) and hybrid retrieval."""

from __future__ import annotations

import re
import zlib
from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from .index_store import IndexStore

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[^\W_]+")
_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have he her his how in is it its many much "
    "of on or she that the their they this to was were what when where which who whom why with".split()
)


def chunk_sentences(text: str, chunk_size: int = 512, overlap: int = 128) -> List[str]:
    """Split text into ~chunk_size-word chunks on sentence boundaries.

    Consecutive chunks share roughly `overlap` words so a fact that straddles
    a boundary still appears whole in at least one chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences = [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    chunks: List[str] = []
    current: List[str] = []
    length = 0

    for i, sent in enumerate(sentences):
        current.append(sent)
        length += len(sent.split())

        if length >= chunk_size:
            chunks.append(" ".join(current))
            # carry the last `overlap` words worth of sentences into the next chunk
            carry: List[str] = []
            carry_len = 0
            back = i
            while back >= 0 and carry_len < overlap:
                carry.insert(0, sentences[back])
                carry_len += len(sentences[back].split())
                back -= 1
            current, length = carry, carry_len

    # only emit the tail if it holds something not already in the last chunk
    if current and (not chunks or not chunks[-1].endswith(" ".join(current))):
        chunks.append(" ".join(current))
    return chunks


def fixed_chunks(text: str, chunk_size: int = 512) -> List[str]:
    """Naive chunking: consecutive ``chunk_size``-word windows, no overlap, ignoring sentence boundaries.

    The "plain RAG" baseline; a fact that straddles a window edge is split across two chunks.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    words = text.split()
    return [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]


def keywords(text: str) -> List[str]:
    """Lower-cased word tokens without stopwords (no stemming)."""
    return [w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


class HashingEmbedder:
    """Download-free bag-of-words embedder: hashed unigram counts with sublinear tf, stopwords dropped.

    A deterministic offline stand-in for sentence-transformers (``encode`` has the same shape).
    Strong on exact keyword / name overlap, blind to paraphrase, so it suits synthetic
    benchmarks with invented names, smoke tests and CI, not real semantic search.
    """

    def __init__(self, dim: int = 4096):
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim

    @property
    def cache_id(self) -> str:
        """Names these vectors in an :class:`~dolphinmind.index_store.IndexStore` (bump on algorithm change)."""
        return f"hashing-v1-{self.dim}"

    def encode(self, texts: List[str], **_) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for w in keywords(text):
                out[row, zlib.crc32(w.encode("utf-8")) % self.dim] += 1.0
        return np.log1p(out)


class Retriever:
    """Shared interface: ``build`` an index over chunks, ``search`` it for scored chunk ids.

    Subclasses implement :meth:`build` (which must set ``chunks``) and :meth:`search`.
    ``name`` identifies the method to users; ``description`` tells an agent how to phrase
    queries and is shown to the model as part of the ``search_doc`` tool.
    """

    name: str = "custom"
    description: str = "relevance-ranked search"
    chunks: List[str]

    def build(self, chunks: List[str]) -> "Retriever":
        raise NotImplementedError

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """Return ``(chunk_id, score)`` for at most ``top_k`` chunks, best first."""
        raise NotImplementedError

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """Return the top-k chunks, re-sorted into document order."""
        return [self.chunks[i] for i in sorted(i for i, _ in self.search(query, top_k))]

    def build_context(self, text: str, query: str, chunk_size: int = 512, overlap: int = 128, top_k: int = 5) -> str:
        """Full pipeline: chunk -> index -> retrieve -> chronological reconstruction."""
        self.build(chunk_sentences(text, chunk_size, overlap))
        return "\n\n".join(self.retrieve(query, top_k))


class SemanticRetriever(Retriever):
    """Embed chunks into a FAISS inner-product index and fetch the top-k for a query.

    With an :class:`~dolphinmind.index_store.IndexStore` as ``cache``, chunk embeddings are
    read from disk when present and only new chunks are encoded. Cached vectors are filed
    under ``cache_id``: by default ``model_name`` when the model is loaded here, else the
    embedder's own ``cache_id`` attribute; a cache with neither is a ValueError, because
    vectors from two different models must never be mixed.
    """

    name = "semantic"
    description = "semantic search by meaning; finds paraphrases, so describe what you are looking for"

    def __init__(self, embedding_model=None, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 cache: Optional["IndexStore"] = None, cache_id: Optional[str] = None):
        from .index_store import embedder_id

        loaded_here = embedding_model is None
        if loaded_here:
            from sentence_transformers import SentenceTransformer

            embedding_model = SentenceTransformer(model_name, device="cpu")
        self.embedder = embedding_model
        self.cache = cache
        self.cache_id = embedder_id(embedding_model, cache_id or (model_name if loaded_here else None))
        if cache is not None and self.cache_id is None:
            raise ValueError("a cached SemanticRetriever needs cache_id (or an embedder with a cache_id attribute)")
        self.chunks: List[str] = []
        self.index: Any = None  # faiss.IndexFlatIP once built

    def build(self, chunks: List[str]) -> "SemanticRetriever":
        import faiss

        if not chunks:
            raise ValueError("no chunks to index")
        if self.cache is not None:
            assert self.cache_id is not None  # checked in __init__
            emb = self.cache.encode(self.embedder, self.cache_id, chunks, show_progress_bar=False, batch_size=32)
        else:
            emb = np.asarray(self.embedder.encode(chunks, show_progress_bar=False, batch_size=32), dtype="float32")
        emb = emb.copy()  # normalize_L2 works in place; never touch cached or caller-owned arrays
        faiss.normalize_L2(emb)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.chunks = chunks
        return self

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """Return ``(chunk_id, cosine score)`` for the top-k chunks, best first."""
        import faiss

        if self.index is None:
            raise RuntimeError("call build() first")
        q = np.asarray(self.embedder.encode([query]), dtype="float32")
        faiss.normalize_L2(q)
        k = min(int(top_k), len(self.chunks))
        if k < 1:
            return []
        scores, idx = self.index.search(q, k)
        return [(int(i), float(sc)) for i, sc in zip(idx[0], scores[0]) if i >= 0]


class BM25Retriever(Retriever):
    """Okapi BM25 keyword ranking: exact names, codes and numbers, no model or FAISS needed.

    ``k1`` controls how quickly repeated terms saturate, ``b`` how strongly long chunks
    are penalised. Chunks sharing no keyword with the query are never returned, so
    ``search`` can yield fewer than ``top_k`` hits (or none).
    """

    name = "bm25"
    description = ("keyword search ranked by relevance (BM25); matches exact words only, so use names, numbers "
                   "and distinctive words from the document and retry with synonyms or other word forms")

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be >= 0 and b in [0, 1]")
        self.k1, self.b = k1, b
        self.chunks: List[str] = []
        self._postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}  # term -> (chunk ids, BM25 weights)

    def build(self, chunks: List[str]) -> "BM25Retriever":
        if not chunks:
            raise ValueError("no chunks to index")
        counts = [Counter(keywords(c)) for c in chunks]
        lengths = np.array([sum(c.values()) for c in counts], dtype="float64")
        norm = self.k1 * (1 - self.b + self.b * lengths / max(lengths.mean(), 1.0))

        raw: Dict[str, Tuple[List[int], List[int]]] = {}
        for i, count in enumerate(counts):
            for term, tf in count.items():
                ids, tfs = raw.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)

        self._postings = {}
        for term, (id_list, tf_list) in raw.items():
            id_arr, tf_arr = np.array(id_list), np.array(tf_list, dtype="float64")
            idf = np.log1p((len(chunks) - len(id_arr) + 0.5) / (len(id_arr) + 0.5))  # always positive
            self._postings[term] = id_arr, idf * tf_arr * (self.k1 + 1) / (tf_arr + norm[id_arr])
        self.chunks = chunks
        return self

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """Return ``(chunk_id, BM25 score)`` for matching chunks, best first (ties: earlier chunk)."""
        if not self.chunks:
            raise RuntimeError("call build() first")
        scores = np.zeros(len(self.chunks))
        for term in keywords(query):
            if term in self._postings:
                ids, weights = self._postings[term]
                scores[ids] += weights
        order = np.argsort(-scores, kind="stable")[: max(int(top_k), 0)]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


class HybridRetriever(Retriever):
    """Fuse several retrievers with reciprocal rank fusion (RRF).

    A chunk scores ``sum(1 / (rrf_k + rank))`` over the rankings it appears in, so the
    incomparable score scales (cosine vs BM25) never mix. Each retriever contributes its
    best ``max(depth, top_k)`` chunks.
    """

    name = "hybrid"
    description = "relevance-ranked search"  # refined per instance from the fused retrievers

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, depth: int = 20):
        if not retrievers:
            raise ValueError("need at least one retriever")
        if rrf_k < 0 or depth < 1:
            raise ValueError("rrf_k must be >= 0 and depth >= 1")
        self.retrievers = list(retrievers)
        if {"semantic", "bm25"} <= {r.name for r in self.retrievers}:
            self.description = ("hybrid search combining meaning and exact keywords; describe what you are looking "
                                "for and include any known names or numbers")
        self.rrf_k, self.depth = rrf_k, depth
        self.chunks: List[str] = []

    def build(self, chunks: List[str]) -> "HybridRetriever":
        """Index ``chunks`` in every retriever that does not already cover them."""
        if not chunks:
            raise ValueError("no chunks to index")
        for r in self.retrievers:
            if r.chunks != chunks:
                r.build(chunks)
        self.chunks = chunks
        return self

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """Return ``(chunk_id, RRF score)``, best first (ties: earlier chunk)."""
        if not self.chunks:
            raise RuntimeError("call build() first")
        k = int(top_k)
        if k < 1:
            return []
        fused: Dict[int, float] = {}
        for r in self.retrievers:
            for rank, (i, _) in enumerate(r.search(query, max(self.depth, k)), start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(fused.items(), key=lambda hit: (-hit[1], hit[0]))[:k]


def default_retriever(semantic: Optional[SemanticRetriever] = None) -> Retriever:
    """The ``search_doc`` ranking used by the CLI and the HTTP service.

    BM25 alone by default (no model, FAISS or download); fused with ``semantic`` when given.
    """
    return BM25Retriever() if semantic is None else HybridRetriever([semantic, BM25Retriever()])
