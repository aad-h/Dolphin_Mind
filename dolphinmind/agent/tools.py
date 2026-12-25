"""Tools the agent can call. Each tool works on a chunked Document (or a multi-document Corpus)
and records which chunks it showed."""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from ..loaders import Section, describe_location
from ..retrieval import Retriever, chunk_sentences

Location = Tuple[Optional[str], Optional[int]]  # (section title, 1-based page)


def _chunk_sections(sections: Sequence[Section], chunk_size: int, overlap: int) -> Tuple[List[str], List[Location]]:
    """Chunk each section separately (no chunk spans two sections); chunks plus their locations."""
    chunks: List[str] = []
    locations: List[Location] = []
    for sec in sections:
        if not sec.text.strip():
            continue
        parts = chunk_sentences(sec.text, chunk_size, overlap) or [sec.text]
        chunks += parts
        locations += [(sec.title, sec.page)] * len(parts)
    return chunks, locations


@dataclass
class Document:
    """A long text split into numbered chunks the agent can search and cite.

    Built from loader :class:`~dolphinmind.loaders.Section` objects (:meth:`from_sections`),
    each section is chunked on its own and ``locations[i]`` gives chunk ``i``'s
    ``(section title, page)``; plain-text documents have ``(None, None)`` everywhere.
    """

    text: str
    chunk_size: int = 256
    overlap: int = 64
    sections: Optional[List[Section]] = None
    chunks: List[str] = field(init=False)
    locations: List[Location] = field(init=False)

    def __post_init__(self):
        if self.sections is not None:
            self.sections = list(self.sections)
            self.chunks, self.locations = _chunk_sections(self.sections, self.chunk_size, self.overlap)
            if self.chunks:
                return
        self.chunks = chunk_sentences(self.text, self.chunk_size, self.overlap) or [self.text]
        self.locations = [(None, None)] * len(self.chunks)

    @classmethod
    def from_sections(cls, sections: Sequence[Section], chunk_size: int = 256, overlap: int = 64) -> "Document":
        """A document from loader output; ``text`` joins the section texts with blank lines."""
        sections = list(sections)
        return cls("\n\n".join(s.text for s in sections), chunk_size, overlap, sections)


@dataclass
class Corpus:
    """Several named documents chunked separately and numbered as one sequence of chunks.

    Chunk ids are global, so retrievers, ``read_section`` and citations work exactly as for a
    single :class:`Document`; :meth:`source` maps a global id back to ``(document name, chunk
    id within that document)``. No chunk ever spans two documents. ``text`` joins the
    documents with blank lines (for size reporting only).

    A document may be given as loader sections instead of text; its chunks then carry
    section titles / pages in ``locations`` and ``documents`` holds its joined text.
    """

    documents: Sequence[Tuple[str, Union[str, Sequence[Section]]]]  # (name, text or sections), names unique
    chunk_size: int = 256
    overlap: int = 64
    chunks: List[str] = field(init=False)
    locations: List[Location] = field(init=False)
    text: str = field(init=False)
    sections: Dict[str, Optional[List[Section]]] = field(init=False, repr=False)  # name -> loader sections
    _sources: List[Tuple[str, int]] = field(init=False, repr=False)
    _ranges: Dict[str, range] = field(init=False, repr=False)

    def __post_init__(self):
        parsed = [(str(n), Document.from_sections(t, self.chunk_size, self.overlap) if not isinstance(t, str)
                   else Document(t, self.chunk_size, self.overlap)) for n, t in self.documents]
        self.documents = [(n, d.text) for n, d in parsed]
        if not self.documents:
            raise ValueError("a corpus needs at least one document")
        names = [n for n, _ in self.documents]
        if len(set(names)) != len(names) or any(not n.strip() for n in names):
            raise ValueError("document names must be unique and non-empty")
        self.chunks, self.locations, self._sources, self._ranges = [], [], [], {}
        self.sections = {}
        for name, doc in parsed:
            parts = doc.chunks
            self._ranges[name] = range(len(self.chunks), len(self.chunks) + len(parts))
            self._sources += [(name, j) for j in range(len(parts))]
            self.chunks += parts
            self.locations += doc.locations
            self.sections[name] = doc.sections
        self.text = "\n\n".join(t for _, t in self.documents)

    @property
    def names(self) -> List[str]:
        return [n for n, _ in self.documents]

    def source(self, chunk_id: int) -> Tuple[str, int]:
        """``(document name, local chunk id)`` of a global chunk id."""
        return self._sources[chunk_id]

    def chunk_ids(self, name: str) -> range:
        """Global ids of one document's chunks (KeyError for an unknown name)."""
        return self._ranges[name]


AnyDoc = Union[Document, Corpus]


def chunk_location(doc: AnyDoc, chunk_id: int) -> Location:
    """``(section title, page)`` of a chunk; ``(None, None)`` when the loader recorded neither."""
    return doc.locations[chunk_id]


def chunk_label(doc: AnyDoc, chunk_id: int, doc_prefix: str = "") -> str:
    """``"chunk 7 | doc: guide.md | Install > Linux, p. 3"``: id, then document and location when known."""
    name, _ = chunk_source(doc, chunk_id)
    parts = [f"chunk {chunk_id}"] + ([f"{doc_prefix}{name}"] if name is not None else [])
    where = describe_location(*chunk_location(doc, chunk_id))
    return " | ".join(parts + ([where] if where else []))


def chunk_source(doc: AnyDoc, chunk_id: int) -> Tuple[Optional[str], int]:
    """``(document name, local id)`` for a corpus chunk; ``(None, chunk_id)`` for a single document."""
    return doc.source(chunk_id) if isinstance(doc, Corpus) else (None, chunk_id)


@dataclass
class Tool:
    name: str
    description: str
    args: Dict[str, str]  # arg name -> type/description, shown to the model
    fn: Callable[..., str]

    def spec(self) -> str:
        arg_str = ", ".join(f"{k}: {v}" for k, v in self.args.items())
        return f"- {self.name}({arg_str}): {self.description}"


class Toolbox:
    """Builds the standard tool set over a document and tracks chunks the agent has seen.

    ``search_doc`` is offered only with a ``retriever``, described the way that retriever
    matches (keywords, meaning or both), so the model is never told about a tool that cannot work.
    Chunks from loaded Markdown / HTML / PDF are labelled with their section title and page.
    Over a :class:`Corpus` every shown chunk is labelled with its document, ``search_doc`` and
    ``grep`` take an optional ``doc`` name to search one document only, and a ``list_docs``
    tool lists the documents with their chunk-id ranges.
    """

    def __init__(self, doc: AnyDoc, retriever: Optional[Retriever] = None, max_chars: int = 3000):
        self.doc = doc
        self.retriever = retriever
        self.max_chars = max_chars
        self.seen: set[int] = set()
        # reuse an index that already covers these chunks (e.g. shared across eval questions)
        if retriever is not None and retriever.chunks != doc.chunks:
            retriever.build(doc.chunks)
        self.tools: Dict[str, Tool] = {t.name: t for t in self._build()}

    def reset(self) -> None:
        """Forget which chunks were shown, so the toolbox can serve a new question."""
        self.seen.clear()

    # -- helpers -------------------------------------------------------------
    def _show(self, ids: List[int]) -> str:
        """Render chunks for the model, truncating each one separately so every shown chunk is visible."""
        self.seen.update(ids)
        return "\n\n".join(f"[{self._label(i)}] {self.doc.chunks[i][: self.max_chars]}" for i in ids)

    def _label(self, i: int) -> str:
        return chunk_label(self.doc, i, doc_prefix="doc: ")

    def _scope(self, doc: Optional[str]) -> Union[range, str]:
        """Chunk ids a ``doc`` filter allows (all chunks when None), or an error for the model."""
        if doc is None or doc == "":
            return range(len(self.doc.chunks))
        if not isinstance(self.doc, Corpus):
            return "error: there is only one document; omit doc"
        try:
            return self.doc.chunk_ids(str(doc))
        except KeyError:
            return f"error: unknown doc {str(doc)!r}; available: {', '.join(self.doc.names)}"

    def shown(self) -> List[str]:
        """The text of every chunk shown since the last reset, truncated exactly as the model saw it."""
        return [self.doc.chunks[i][: self.max_chars] for i in sorted(self.seen)]

    # -- tools ---------------------------------------------------------------
    def search_doc(self, query: str, k: int = 3, doc: Optional[str] = None) -> str:
        if self.retriever is None:
            return "error: search_doc unavailable; use grep"
        scope = self._scope(doc)
        if isinstance(scope, str):
            return scope
        k = max(int(k), 0)
        if len(scope) == len(self.doc.chunks):
            hits = [i for i, _ in self.retriever.search(str(query), top_k=k)]
        else:  # rank everything, keep the best k inside the chosen document
            hits = [i for i, _ in self.retriever.search(str(query), top_k=len(self.doc.chunks)) if i in scope][:k]
        return self._show(sorted(hits)) or "no results"

    def grep(self, pattern: str, k: int = 3, doc: Optional[str] = None) -> str:
        pattern = str(pattern)
        scope = self._scope(doc)
        if isinstance(scope, str):
            return scope
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)
        ids = [i for i in scope if rx.search(self.doc.chunks[i])][: max(int(k), 0)]
        return self._show(ids) if ids else f"no matches for {pattern!r}"

    def list_docs(self) -> str:
        if not isinstance(self.doc, Corpus):
            return "one document, chunks 0.." + str(len(self.doc.chunks) - 1)
        lines = []
        for name in self.doc.names:
            ids = self.doc.chunk_ids(name)
            lines.append(f"- {name}: chunks {ids.start}..{ids.stop - 1}")
        return "\n".join(lines)

    def read_section(self, chunk_id: int) -> str:
        i = int(chunk_id)
        if not 0 <= i < len(self.doc.chunks):
            return f"error: chunk_id must be in [0, {len(self.doc.chunks) - 1}]"
        return self._show([i])

    def calculator(self, expression: str) -> str:
        try:
            return str(_safe_eval(expression))
        except Exception as e:  # noqa: BLE001 - surfaced to the model as an observation
            return f"error: {e}"

    def _build(self) -> List[Tool]:
        multi = isinstance(self.doc, Corpus)
        doc_arg = {"doc": "str=all documents"} if multi else {}
        scoped = "; doc limits it to one document by name" if multi else ""
        search = [] if self.retriever is None else [
            Tool("search_doc", f"{self.retriever.description}; returns the k most relevant chunks{scoped}",
                 {"query": "str", "k": "int=3", **doc_arg}, self.search_doc),
        ]
        listing = [Tool("list_docs", "list the documents and the chunk ids each one spans", {}, self.list_docs)
                   ] if multi else []
        return listing + search + [
            Tool("grep", f"case-insensitive regex/keyword search; returns first k matching chunks{scoped}",
                 {"pattern": "str", "k": "int=3", **doc_arg}, self.grep),
            Tool("read_section", f"read one chunk by id (0..{len(self.doc.chunks) - 1}), e.g. a neighbour of a hit",
                 {"chunk_id": "int"}, self.read_section),
            Tool("calculator", "evaluate arithmetic like '(47*2)+3.5'",
                 {"expression": "str"}, self.calculator),
        ]

    def call(self, name: str, args: dict) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"error: unknown tool {name!r}; available: {', '.join(self.tools)}"
        try:
            return tool.fn(**args)
        except (TypeError, ValueError, OverflowError) as e:  # wrong names, or values like k="three"
            return f"error: bad arguments for {name}: {e}"

    def specs(self) -> str:
        return "\n".join(t.spec() for t in self.tools.values())


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(expr: str):
    """Arithmetic only: no names, calls or attributes, so model output can't execute code."""

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only arithmetic is allowed")

    return ev(ast.parse(expr, mode="eval"))
