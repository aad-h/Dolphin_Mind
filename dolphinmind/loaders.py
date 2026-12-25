"""Document loaders: plain text, Markdown, HTML and PDF into titled / paged sections.

Every loader returns a list of :class:`Section` objects. Chunking then works section by
section (see :meth:`dolphinmind.agent.tools.Document.from_sections`), so each chunk knows the
heading it sits under and, for PDFs, the page it came from, and citations can say
"section *Install > Linux*" or "page 12" instead of a bare chunk id.

Markdown and HTML need only the standard library. PDF text extraction needs the optional
``pypdf`` package (imported lazily; ``pip install pypdf``). Scanned PDFs without a text layer
yield no text and are rejected with a clear error; OCR is out of scope.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

FORMATS = ("text", "markdown", "html", "pdf")
_EXTENSIONS = {
    ".md": "markdown", ".markdown": "markdown", ".mdown": "markdown",
    ".html": "html", ".htm": "html", ".xhtml": "html",
    ".pdf": "pdf",
}


@dataclass(frozen=True)
class Section:
    """A run of document text with where it came from: heading path and/or 1-based page."""

    text: str
    title: Optional[str] = None
    page: Optional[int] = None


def format_for(path: str) -> str:
    """Loader format implied by a file name's extension (``text`` when unknown)."""
    return _EXTENSIONS.get(os.path.splitext(path)[1].lower(), "text")


def describe_location(title: Optional[str], page: Optional[int]) -> str:
    """Short human label such as ``"Install > Linux, p. 3"`` (empty when nothing is known)."""
    parts = ([title] if title else []) + ([f"p. {page}"] if page is not None else [])
    return ", ".join(parts)


# -- plain text ----------------------------------------------------------------
def load_text(text: str) -> List[Section]:
    """The whole text as one untitled section (empty list for blank text)."""
    return [Section(text)] if text.strip() else []


# -- Markdown ------------------------------------------------------------------
_ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_SETEXT = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _md_inline(line: str) -> str:
    """Drop link targets and image URLs, keeping their visible text."""
    return _LINK.sub(r"\1", _IMAGE.sub(r"\1", line))


class _Outline:
    """Collects sections under a heading path (``"Guide > Install > Linux"``)."""

    def __init__(self, root: Optional[str] = None):
        self.path: List[Tuple[int, str]] = []
        self.root = root
        self.lines: List[str] = []
        self.sections: List[Section] = []

    def title(self) -> Optional[str]:
        return " > ".join(t for _, t in self.path) or self.root

    def flush(self) -> None:
        text = "\n".join(self.lines).strip()
        if text:
            self.sections.append(Section(text, self.title()))
        self.lines = []

    def heading(self, level: int, text: str) -> None:
        self.flush()
        while self.path and self.path[-1][0] >= level:
            self.path.pop()
        self.path.append((level, text))
        self.lines = [text]  # keep the heading words searchable inside the section


def load_markdown(text: str) -> List[Section]:
    """Split Markdown on ATX (``## Title``) and setext (``Title`` / ``===``) headings.

    Each section's title is its heading path. Headings inside fenced code blocks are
    ignored; link and image URLs and HTML comments are dropped.
    """
    out = _Outline()
    lines = _COMMENT.sub("", text).splitlines()
    fence: Optional[str] = None
    skip_next = False
    for i, raw in enumerate(lines):
        if skip_next:  # the underline of a setext heading
            skip_next = False
            continue
        m = _FENCE.match(raw)
        if fence is not None:
            if m and m.group(1) == fence:
                fence = None
            out.lines.append(raw)
            continue
        if m:
            fence = m.group(1)
            out.lines.append(raw)
            continue
        atx = _ATX.match(raw)
        if atx and atx.group(2):
            out.heading(len(atx.group(1)), _md_inline(atx.group(2)))
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        prev = lines[i - 1] if i > 0 else ""
        # setext: one text line (a paragraph start) directly underlined with === or ---
        if raw.strip() and not _SETEXT.match(raw) and _SETEXT.match(nxt) and (not prev.strip() or _ATX.match(prev)):
            out.heading(1 if nxt.strip()[0] == "=" else 2, _md_inline(raw.strip()))
            skip_next = True
            continue
        out.lines.append(_md_inline(raw))
    out.flush()
    return out.sections


# -- HTML ----------------------------------------------------------------------
_SKIP = frozenset({"script", "style", "noscript", "template", "svg", "head"})
_BLOCK = frozenset({
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption", "figure",
    "footer", "form", "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "table", "td",
    "th", "tr", "ul",
})
_HEADINGS = {f"h{i}": i for i in range(1, 7)}


class _HTMLSections(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.outline = _Outline()
        self.skip = 0
        self.in_title = False
        self.doc_title: List[str] = []
        self.heading: Optional[Tuple[int, List[str]]] = None
        self.buf: List[str] = []

    def _end_block(self) -> None:
        line = " ".join("".join(self.buf).split())
        if line:
            self.outline.lines.append(line)
        self.buf = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag == "title":
            self.in_title = True
        if tag in _SKIP:
            self.skip += 1
        elif not self.skip and tag in _HEADINGS:
            self._end_block()
            self.heading = (_HEADINGS[tag], [])
        elif not self.skip and tag in _BLOCK:
            self._end_block()

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
            self.outline.root = " ".join("".join(self.doc_title).split()) or None
        if tag in _SKIP:
            self.skip = max(self.skip - 1, 0)
        elif not self.skip and tag in _HEADINGS and self.heading is not None:
            level, words = self.heading
            self.heading = None
            title = " ".join("".join(words).split())
            if title:
                self.outline.heading(level, title)
        elif not self.skip and tag in _BLOCK:
            self._end_block()

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.doc_title.append(data)
        elif self.skip:
            return
        elif self.heading is not None:
            self.heading[1].append(data)
        else:
            self.buf.append(data)


def load_html(text: str) -> List[Section]:
    """Visible text of an HTML page, split at ``<h1>``–``<h6>`` into titled sections.

    Scripts, styles and ``<head>`` are dropped; block elements become line breaks. Text
    before the first heading is titled with the page ``<title>`` (if any).
    """
    parser = _HTMLSections()
    parser.feed(text)
    parser.close()
    parser._end_block()
    parser.outline.flush()
    return parser.outline.sections


# -- PDF -----------------------------------------------------------------------
def _pdf_reader(stream: io.BytesIO) -> Any:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("PDF support needs the optional pypdf package: pip install pypdf") from e
    return PdfReader(stream)


def _outline_titles(reader: Any) -> Dict[int, str]:
    """0-based page index -> title of the last top-level bookmark starting there (best effort)."""
    starts: Dict[int, str] = {}
    try:
        for item in getattr(reader, "outline", None) or []:
            if isinstance(item, list):  # nested children; keep top-level chapters only
                continue
            starts.setdefault(int(reader.get_destination_page_number(item)), str(item.title).strip())
    except Exception:  # noqa: BLE001 - malformed outlines are common; fall back to no titles
        return {}
    return starts


def load_pdf(source: Union[str, bytes], reader_factory: Optional[Callable[[io.BytesIO], Any]] = None) -> List[Section]:
    """One section per PDF page that has extractable text, with its 1-based page number.

    ``source`` is a path or the file's bytes. When the PDF has bookmarks, each page is
    titled with the chapter (top-level bookmark) it falls in. ``reader_factory`` replaces
    ``pypdf.PdfReader`` (tests). Raises ValueError for an unreadable file or when no page
    has any text, ImportError when pypdf is missing.
    """
    if isinstance(source, str):
        with open(source, "rb") as f:
            source = f.read()
    try:
        reader = (reader_factory or _pdf_reader)(io.BytesIO(source))
        chapters = _outline_titles(reader)
        sections: List[Section] = []
        title: Optional[str] = None
        for i, page in enumerate(reader.pages):
            title = chapters.get(i, title)
            text = (page.extract_text() or "").strip()
            if text:
                sections.append(Section(text, title, i + 1))
    except ImportError:
        raise
    except Exception as e:  # noqa: BLE001 - pypdf raises its own error types for broken files
        raise ValueError(f"cannot read PDF: {e}") from e
    if not sections:
        raise ValueError("the PDF has no extractable text (scanned images need OCR first)")
    return sections


# -- dispatch ------------------------------------------------------------------
def parse_document(data: Union[str, bytes], fmt: str = "text") -> List[Section]:
    """Sections of already-read content in a given format (``bytes`` required for PDF)."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
    if fmt == "pdf":
        if isinstance(data, str):
            raise ValueError("PDF content must be bytes")
        return load_pdf(data)
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    return {"text": load_text, "markdown": load_markdown, "html": load_html}[fmt](text)


def load_document(path: str, fmt: Optional[str] = None) -> List[Section]:
    """Read a file and split it into sections; the format defaults to the file extension."""
    fmt = fmt or format_for(path)
    if fmt == "pdf":
        return load_pdf(path)
    with open(path, encoding="utf-8") as f:
        return parse_document(f.read(), fmt)
