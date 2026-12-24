"""In-memory, content-addressed cache of chunked documents (and corpora of them) for the HTTP service."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence

from ..agent.tools import AnyDoc, Corpus, Document
from ..retrieval import Retriever, SemanticRetriever, default_retriever


@dataclass
class StoredDoc:
    """A chunked document (or corpus) plus the prebuilt index behind ``search_doc``.

    ``name`` is the display name given at upload (shown to the agent when the document is
    part of a corpus); ``members`` lists the doc_ids a corpus was combined from.
    """

    doc_id: str
    doc: AnyDoc
    retriever: Retriever
    name: Optional[str] = None
    members: Optional[List[str]] = None

    def info(self) -> dict:
        out: dict = {
            "doc_id": self.doc_id,
            "name": self.name,
            "n_chunks": len(self.doc.chunks),
            "chars": len(self.doc.text),
            "chunk_size": self.doc.chunk_size,
            "overlap": self.doc.overlap,
            "search": self.retriever.name,  # "bm25" or "hybrid"
            "semantic": self.retriever.name == "hybrid",
        }
        if isinstance(self.doc, Corpus) and self.members is not None:
            out["documents"] = [
                {"doc_id": member, "name": name, "first_chunk": ids.start, "last_chunk": ids.stop - 1}
                for member, name in zip(self.members, self.doc.names) for ids in [self.doc.chunk_ids(name)]
            ]
        return out


def doc_key(text: str, chunk_size: int, overlap: int) -> str:
    """Stable id: the same text with the same chunking always maps to the same document."""
    h = hashlib.sha256(f"{chunk_size}:{overlap}:".encode("utf-8"))
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


class DocStore:
    """Thread-safe LRU cache of uploaded documents.

    Uploading identical text twice returns the cached entry, so chunking and indexing
    happen once. When more than ``max_docs`` are held the least recently used is dropped.
    Every document gets a BM25 index for ``search_doc``. ``embedder_factory`` (if given)
    returns an embedder, created on first use, that adds a semantic index (hybrid search).
    """

    def __init__(self, max_docs: int = 32, embedder_factory: Optional[Callable[[], Any]] = None):
        if max_docs < 1:
            raise ValueError("max_docs must be >= 1")
        self.max_docs = max_docs
        self._embedder_factory = embedder_factory
        self._embedder: Any = None
        self._docs: "OrderedDict[str, StoredDoc]" = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, text: str, chunk_size: int = 256, overlap: int = 64, name: Optional[str] = None) -> StoredDoc:
        """Chunk (and index) ``text`` unless an identical document is already cached.

        A ``name`` is kept for an entry that has none yet (ids depend on the text only).
        """
        key = doc_key(text, chunk_size, overlap)
        name = (name or "").strip() or None
        with self._lock:
            if key in self._docs:
                self._docs.move_to_end(key)
                hit = self._docs[key]
                if hit.name is None and name:
                    hit.name = name
                return hit
        # chunk / embed outside the lock: it can be slow for long books
        doc = Document(text, chunk_size=chunk_size, overlap=overlap)
        return self._insert(StoredDoc(key, doc, self._retriever().build(doc.chunks), name=name))

    def combine(self, doc_ids: Sequence[str]) -> StoredDoc:
        """A corpus over cached documents, searched and cited as one; cached under its own id.

        Members keep their order (it fixes the global chunk numbering) and must share chunking.
        Agent-facing names are the upload names, falling back to the doc_id (also on a clash).
        Raises KeyError for an unknown id and ValueError for duplicates or mixed chunking.
        """
        ids = list(doc_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("doc_ids must not repeat")
        members = []
        for doc_id in ids:
            stored = self.get(doc_id)
            if stored is None:
                raise KeyError(doc_id)
            members.append(stored)
        if len({(m.doc.chunk_size, m.doc.overlap) for m in members}) > 1:
            raise ValueError("documents in one corpus must share chunk_size and overlap")
        key = "c" + hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:15]
        with self._lock:
            if key in self._docs:
                self._docs.move_to_end(key)
                return self._docs[key]
        labels = [m.name or m.doc_id for m in members]
        names = [lab if labels.count(lab) == 1 else f"{lab} ({m.doc_id})" for lab, m in zip(labels, members)]
        first = members[0].doc
        corpus = Corpus([(n, m.doc.text) for n, m in zip(names, members)], first.chunk_size, first.overlap)
        return self._insert(StoredDoc(key, corpus, self._retriever().build(corpus.chunks), members=ids))

    def _retriever(self) -> Retriever:
        semantic = None
        if self._embedder_factory is not None:
            if self._embedder is None:
                self._embedder = self._embedder_factory()
            semantic = SemanticRetriever(self._embedder)
        return default_retriever(semantic)

    def _insert(self, stored: StoredDoc) -> StoredDoc:
        key = stored.doc_id
        with self._lock:
            stored = self._docs.setdefault(key, stored)
            self._docs.move_to_end(key)
            while len(self._docs) > self.max_docs:
                self._docs.popitem(last=False)
        return stored

    def get(self, doc_id: str) -> Optional[StoredDoc]:
        with self._lock:
            stored = self._docs.get(doc_id)
            if stored is not None:
                self._docs.move_to_end(doc_id)
            return stored
