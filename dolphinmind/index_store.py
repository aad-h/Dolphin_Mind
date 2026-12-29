"""Persistent, content-addressed index cache: chunk embeddings and loaded documents on disk.

Two things are expensive to recompute when the same documents are opened again: embedding
every chunk (a forward pass of the sentence model per chunk) and loading the document
(PDF text extraction). :class:`IndexStore` keeps both under one directory::

    <root>/embeddings.sqlite   one row per (embedder id, sha256 of chunk text) -> float32 vector
    <root>/docs/<key>.json     loaded document content (text or loader sections) + metadata

Embeddings are addressed by the chunk's *content*, not by a document id, so a chunk shared
by two documents, two corpora or two uploads is embedded once, and changing one paragraph
only re-embeds the chunks that changed. Chunking itself is cheap and deterministic, so
chunks are rebuilt from the stored content rather than stored separately. BM25 indexes take
milliseconds to build and are not persisted.

Everything is standard library (``sqlite3``, ``json``) plus numpy. Writes are atomic
(temp file + rename, SQLite transactions), so a crash never leaves a half-written entry,
and several processes may share one directory. Unreadable entries count as misses.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .loaders import Section

FORMAT_VERSION = 1
_KEY = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_BATCH = 500  # stay under SQLite's limit on bound parameters per statement

Content = Union[str, List[Section]]


def chunk_hash(text: str) -> str:
    """Content address of one chunk: hex sha256 of its UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_key(data: Union[str, bytes], fmt: str) -> str:
    """Key for loaded content: the raw file bytes and the loader format (chunking plays no part)."""
    h = hashlib.sha256(f"{fmt}\0".encode("utf-8"))
    h.update(data.encode("utf-8") if isinstance(data, str) else data)
    return "src_" + h.hexdigest()[:32]


def embedder_id(embedder: Any, explicit: Optional[str] = None) -> Optional[str]:
    """Identifier under which an embedder's vectors are cached (``None`` when it cannot be named).

    ``explicit`` wins; otherwise the embedder's own ``cache_id`` attribute (set by
    :class:`~dolphinmind.retrieval.HashingEmbedder`). Two embedders that may produce different
    vectors for the same text must never share an id, so there is no class-name fallback.
    """
    if explicit:
        return explicit
    found = getattr(embedder, "cache_id", None)
    return str(found) if found else None


class IndexStore:
    """On-disk cache of chunk embeddings and loaded documents under ``root`` (created if missing).

    ``hits`` / ``misses`` count chunk embeddings served from disk vs computed since creation.
    """

    def __init__(self, root: Union[str, os.PathLike]):
        self.root = os.fspath(root)
        self.docs_dir = os.path.join(self.root, "docs")
        os.makedirs(self.docs_dir, exist_ok=True)
        self.db_path = os.path.join(self.root, "embeddings.sqlite")
        self.hits = 0
        self.misses = 0
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS embeddings (model TEXT NOT NULL, chunk TEXT NOT NULL, "
                       "dim INTEGER NOT NULL, vec BLOB NOT NULL, PRIMARY KEY (model, chunk))")

    def _connect(self) -> sqlite3.Connection:
        # one short-lived connection per operation: safe across threads and processes
        return sqlite3.connect(self.db_path, timeout=30)

    # -- embeddings ------------------------------------------------------------
    def load_embeddings(self, model: str, chunks: Sequence[str]) -> List[Optional[np.ndarray]]:
        """Cached vector for each chunk under ``model``, ``None`` where there is none."""
        hashes = [chunk_hash(c) for c in chunks]
        found: Dict[str, np.ndarray] = {}
        unique = list(dict.fromkeys(hashes))
        with self._connect() as db:
            for start in range(0, len(unique), _BATCH):
                part = unique[start : start + _BATCH]
                marks = ",".join("?" * len(part))
                rows = db.execute(
                    f"SELECT chunk, dim, vec FROM embeddings WHERE model = ? AND chunk IN ({marks})",
                    [model, *part],
                )
                for h, dim, blob in rows:
                    vec = np.frombuffer(blob, dtype="float32")
                    if vec.shape == (dim,):  # skip a damaged row rather than return a wrong shape
                        found[h] = vec
        return [found.get(h) for h in hashes]

    def save_embeddings(self, model: str, chunks: Sequence[str], vectors: np.ndarray) -> None:
        """Store one row per chunk (``vectors[i]`` belongs to ``chunks[i]``); existing rows are replaced."""
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError("need one 1-D vector per chunk")
        rows = [(model, chunk_hash(c), int(v.shape[0]), v.tobytes()) for c, v in zip(chunks, vectors)]
        with self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)", rows)

    def encode(self, embedder: Any, model: str, chunks: Sequence[str], **kwargs: Any) -> np.ndarray:
        """``embedder.encode(chunks)`` that computes only the chunks not cached under ``model``.

        Missing chunks are encoded in one call (each distinct text once) and saved; the
        result is a float32 matrix in ``chunks`` order. ``kwargs`` go to ``encode``.
        """
        chunks = list(chunks)
        cached = self.load_embeddings(model, chunks)
        todo = list(dict.fromkeys(c for c, v in zip(chunks, cached) if v is None))
        fresh: Dict[str, np.ndarray] = {}
        if todo:
            new = np.asarray(embedder.encode(todo, **kwargs), dtype="float32")
            self.save_embeddings(model, todo, new)
            fresh = dict(zip(todo, new))
        self.misses += sum(v is None for v in cached)
        self.hits += sum(v is not None for v in cached)
        rows = [v if v is not None else fresh[c] for c, v in zip(chunks, cached)]
        dims = {r.shape[0] for r in rows}
        if len(dims) > 1:
            raise ValueError(f"cached vectors for model {model!r} have mixed sizes {sorted(dims)}; "
                             "use a different cache id for a different embedder")
        return np.stack(rows) if rows else np.zeros((0, 0), dtype="float32")

    # -- documents -------------------------------------------------------------
    def _doc_path(self, key: str) -> str:
        if not _KEY.match(key):  # keys come from URLs too: never let one escape docs_dir
            raise ValueError(f"invalid document key {key!r}")
        return os.path.join(self.docs_dir, key + ".json")

    def save_content(self, key: str, content: Content, **meta: Any) -> None:
        """Persist loaded content (plain text or loader sections) and JSON-able ``meta`` under ``key``."""
        body: Dict[str, Any] = {"version": FORMAT_VERSION, "meta": meta}
        if isinstance(content, str):
            body["text"] = content
        else:
            body["sections"] = [asdict(s) for s in content]
        path = self._doc_path(key)
        fd, tmp = tempfile.mkstemp(dir=self.docs_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(body, f, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def load_content(self, key: str) -> Optional[Tuple[Content, Dict[str, Any]]]:
        """``(content, meta)`` saved under ``key``; ``None`` when missing, invalid or unreadable."""
        try:
            path = self._doc_path(key)
        except ValueError:
            return None
        try:
            with open(path, encoding="utf-8") as f:
                body = json.load(f)
            if body.get("version") != FORMAT_VERSION:
                return None
            meta = dict(body.get("meta") or {})
            if "text" in body:
                return str(body["text"]), meta
            sections = [Section(str(s["text"]), s.get("title"), s.get("page")) for s in body["sections"]]
            return sections, meta
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def has_content(self, key: str) -> bool:
        try:
            return os.path.exists(self._doc_path(key))
        except ValueError:
            return False

    def stats(self) -> Dict[str, int]:
        """Counts for reporting: stored documents, stored vectors, and this instance's hits / misses."""
        with self._connect() as db:
            (vectors,) = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        docs = sum(1 for n in os.listdir(self.docs_dir) if n.endswith(".json"))
        return {"documents": docs, "vectors": int(vectors), "hits": self.hits, "misses": self.misses}
