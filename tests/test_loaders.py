"""Document loaders (Markdown, HTML, PDF) and section-aware chunking."""

import pytest

from dolphinmind.agent import Corpus, Document, chunk_location
from dolphinmind.loaders import (
    Section,
    describe_location,
    format_for,
    load_document,
    load_html,
    load_markdown,
    load_pdf,
    load_text,
    parse_document,
)

MARKDOWN = """Intro line before any heading.

# Guide

Welcome to the [guide](https://example.com).

## Install

```bash
# not a heading
pip install thing
```

### Linux
Use apt. ![logo](logo.png)

Usage
-----
Run it.

<!-- hidden note -->
# Appendix
Done.
"""


def test_markdown_sections_follow_the_heading_path():
    secs = load_markdown(MARKDOWN)
    assert [s.title for s in secs] == [None, "Guide", "Guide > Install", "Guide > Install > Linux",
                                       "Guide > Usage", "Appendix"]
    assert secs[0].text == "Intro line before any heading."
    assert secs[1].text == "Guide\n\nWelcome to the guide."  # link target dropped, heading kept
    assert "# not a heading" in secs[2].text and "pip install thing" in secs[2].text
    assert secs[3].text == "Linux\nUse apt. logo"
    assert secs[4].text == "Usage\nRun it."
    assert "hidden" not in "".join(s.text for s in secs)
    assert all(s.page is None for s in secs)


def test_markdown_without_headings_is_one_section():
    assert load_markdown("just text.\nmore text.") == [Section("just text.\nmore text.")]
    assert load_markdown("   \n") == []


HTML = """<html><head><title>Station Log</title><style>p {color: red}</style>
<script>var secret = "do not index";</script></head>
<body><p>Preface &amp; notes.</p>
<h1>Alpha</h1><p>The vault code is <b>4417</b>.</p><ul><li>one</li><li>two</li></ul>
<h2>Crew</h2><div>Captain Mira Vance.</div>
<h1>Beta</h1><p>Code 9902.</p></body></html>"""


def test_html_sections_drop_scripts_and_keep_headings():
    secs = load_html(HTML)
    assert [s.title for s in secs] == ["Station Log", "Alpha", "Alpha > Crew", "Beta"]
    assert secs[0].text == "Preface & notes."
    assert secs[1].text == "Alpha\nThe vault code is 4417.\none\ntwo"
    assert secs[2].text == "Crew\nCaptain Mira Vance."
    joined = " ".join(s.text for s in secs)
    assert "secret" not in joined and "color" not in joined


class _FakePage:
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class _FakeBookmark:
    def __init__(self, title, page):
        self.title, self.page = title, page


class _FakeReader:
    def __init__(self, texts, outline=()):
        self.pages = [_FakePage(t) for t in texts]
        self.outline = list(outline)

    def get_destination_page_number(self, item):
        return item.page


def test_pdf_pages_and_chapter_titles_from_bookmarks():
    reader = _FakeReader(["Cover", "", "Chapter one text.", "More of one.", "Two begins."],
                         [_FakeBookmark("One", 2), [_FakeBookmark("nested", 3)], _FakeBookmark("Two", 4)])
    secs = load_pdf(b"%PDF", reader_factory=lambda stream: reader)
    assert secs == [Section("Cover", None, 1), Section("Chapter one text.", "One", 3),
                    Section("More of one.", "One", 4), Section("Two begins.", "Two", 5)]


def test_pdf_without_text_is_rejected():
    with pytest.raises(ValueError, match="no extractable text"):
        load_pdf(b"%PDF", reader_factory=lambda stream: _FakeReader(["", "  "]))


def _tiny_pdf(pages):
    """A minimal valid PDF with one Helvetica text line per page (no external tools needed)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objs)} 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_real_pdf_through_pypdf(tmp_path):
    pytest.importorskip("pypdf")
    path = tmp_path / "log.pdf"
    path.write_bytes(_tiny_pdf(["The vault code is 4417.", "Captain Mira Vance."]))
    secs = load_document(str(path))
    assert [(s.text, s.page) for s in secs] == [("The vault code is 4417.", 1), ("Captain Mira Vance.", 2)]


def test_format_dispatch(tmp_path):
    assert [format_for(p) for p in ("a.md", "B.HTML", "c.htm", "d.pdf", "e.txt", "f")] == \
        ["markdown", "html", "html", "pdf", "text", "text"]
    md = tmp_path / "notes.md"
    md.write_text("# Top\nBody.", encoding="utf-8")
    assert load_document(str(md)) == [Section("Top\nBody.", "Top")]
    assert load_document(str(md), "text") == [Section("# Top\nBody.")]
    assert parse_document(b"<h1>T</h1>x", "html") == [Section("T\nx", "T")]
    assert load_text("  ") == []
    with pytest.raises(ValueError, match="unknown format"):
        parse_document("x", "docx")
    with pytest.raises(ValueError, match="bytes"):
        parse_document("x", "pdf")


def test_describe_location():
    assert describe_location("A > B", 3) == "A > B, p. 3"
    assert describe_location(None, 7) == "p. 7"
    assert describe_location(None, None) == ""


SENT = " ".join(f"Filler sentence {i} about nothing much." for i in range(30))


def test_document_from_sections_never_crosses_sections():
    secs = [Section(SENT + " Alpha code 4417.", "Alpha", 1), Section("   "), Section("Beta code 9902.", "Beta", 2)]
    doc = Document.from_sections(secs, chunk_size=64, overlap=16)
    assert doc.text == "\n\n".join(s.text for s in secs)
    assert len(doc.chunks) == len(doc.locations) >= 3
    beta = next(i for i, c in enumerate(doc.chunks) if "9902" in c)
    assert doc.chunks[beta] == "Beta code 9902." and chunk_location(doc, beta) == ("Beta", 2)
    assert all(chunk_location(doc, i) == ("Alpha", 1) for i in range(beta))
    plain = Document(SENT, 64, 16)
    assert set(plain.locations) == {(None, None)} and plain.sections is None


def test_document_from_empty_sections_falls_back_to_text():
    doc = Document.from_sections([Section("  ")])
    assert doc.chunks == ["  "] and doc.locations == [(None, None)]


def test_corpus_mixes_text_and_sectioned_documents():
    c = Corpus([("plain.txt", SENT), ("guide.md", load_markdown("# Setup\nRun setup.py.\n# Use\nCall run()."))],
               chunk_size=64, overlap=16)
    setup = c.chunks.index("Setup\nRun setup.py.")
    assert c.source(setup) == ("guide.md", 0) and chunk_location(c, setup) == ("Setup", None)
    assert chunk_location(c, setup + 1) == ("Use", None)
    assert chunk_location(c, 0) == (None, None)
    assert c.documents[1] == ("guide.md", "Setup\nRun setup.py.\n\nUse\nCall run().")
    assert c.sections["plain.txt"] is None and len(c.sections["guide.md"]) == 2


def test_toolbox_labels_chunks_with_section_and_page():
    from dolphinmind.agent import Toolbox, chunk_label
    from dolphinmind.retrieval import BM25Retriever

    doc = Document.from_sections([Section("Intro text.", None, 1), Section("Alpha code 4417.", "Alpha", 2)])
    tb = Toolbox(doc, BM25Retriever())
    assert tb.call("grep", {"pattern": "4417"}) == "[chunk 1 | Alpha, p. 2] Alpha code 4417."
    assert tb.call("read_section", {"chunk_id": 0}) == "[chunk 0 | p. 1] Intro text."
    c = Corpus([("a.pdf", [Section("Alpha code 4417.", "Alpha", 2)]), ("b.txt", "Beta code 9902.")])
    assert chunk_label(c, 0, doc_prefix="doc: ") == "chunk 0 | doc: a.pdf | Alpha, p. 2"
    assert chunk_label(c, 1) == "chunk 1 | b.txt"


def test_broken_pdf_raises_value_error():
    def boom(stream):
        raise RuntimeError("EOF marker not found")

    with pytest.raises(ValueError, match="cannot read PDF: EOF marker"):
        load_pdf(b"junk", reader_factory=boom)
