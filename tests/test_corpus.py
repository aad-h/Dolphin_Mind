"""Multi-document Corpus: global chunk ids, per-document scoping and labelled tool output."""

import json

import pytest

from dolphinmind.agent import Corpus, Document, ReActAgent, ScriptedLLM, Toolbox, chunk_source
from dolphinmind.retrieval import BM25Retriever

FILLER = " ".join(f"Sentence number {i} talks about the weather in general terms." for i in range(60))
ALPHA = FILLER + " The vault code of the Alpha station is 4417. " + FILLER
BETA = FILLER + " The vault code of the Beta station is 9902. " + FILLER


def _corpus(**kw):
    return Corpus([("alpha.txt", ALPHA), ("beta.txt", BETA)], chunk_size=64, overlap=16, **kw)


def _cid(corpus, needle):
    return next(i for i, c in enumerate(corpus.chunks) if needle in c)


def test_corpus_numbers_chunks_globally_without_crossing_documents():
    c = _corpus()
    a, b = Document(ALPHA, 64, 16), Document(BETA, 64, 16)
    assert c.chunks == a.chunks + b.chunks
    assert c.names == ["alpha.txt", "beta.txt"]
    assert c.chunk_ids("alpha.txt") == range(0, len(a.chunks))
    assert c.chunk_ids("beta.txt") == range(len(a.chunks), len(c.chunks))
    first_beta = len(a.chunks)
    assert c.source(first_beta) == ("beta.txt", 0) and c.source(0) == ("alpha.txt", 0)
    assert chunk_source(c, first_beta + 2) == ("beta.txt", 2)
    assert chunk_source(a, 5) == (None, 5)
    assert c.text == ALPHA + "\n\n" + BETA


@pytest.mark.parametrize("docs", [[], [("a", "x."), ("a", "y.")], [(" ", "x.")]])
def test_corpus_rejects_empty_or_duplicate_names(docs):
    with pytest.raises(ValueError):
        Corpus(docs)


def test_toolbox_over_corpus_labels_chunks_and_lists_documents():
    c = _corpus()
    tb = Toolbox(c, BM25Retriever())
    assert list(tb.tools) == ["list_docs", "search_doc", "grep", "read_section", "calculator"]
    assert "doc: str=all documents" in tb.specs()
    listing = tb.call("list_docs", {})
    assert f"- beta.txt: chunks {len(Document(ALPHA, 64, 16).chunks)}..{len(c.chunks) - 1}" in listing
    out = tb.call("grep", {"pattern": "vault code", "k": 5})
    assert f"[chunk {_cid(c, '4417')} | doc: alpha.txt]" in out
    assert f"[chunk {_cid(c, '9902')} | doc: beta.txt]" in out


def test_doc_filter_scopes_grep_and_search():
    c = _corpus()
    tb = Toolbox(c, BM25Retriever())
    beta_only = tb.call("grep", {"pattern": "vault code", "doc": "beta.txt"})
    assert "9902" in beta_only and "4417" not in beta_only
    hits = tb.call("search_doc", {"query": "vault code station", "k": 1, "doc": "alpha.txt"})
    assert "4417" in hits and "9902" not in hits
    assert tb.call("search_doc", {"query": "vault", "doc": "gamma.txt"}).startswith("error: unknown doc 'gamma.txt'")
    assert tb.call("grep", {"pattern": "zzz", "doc": "alpha.txt"}) == "no matches for 'zzz'"


def test_single_document_toolbox_is_unchanged():
    doc = Document(ALPHA, 64, 16)
    tb = Toolbox(doc, BM25Retriever())
    assert "list_docs" not in tb.tools and "doc:" not in tb.specs()
    assert "[chunk " in tb.call("grep", {"pattern": "vault"}) and "| doc:" not in tb.call("grep", {"pattern": "vault"})
    assert tb.call("grep", {"pattern": "vault", "doc": "x"}).startswith("error: there is only one document")


def test_agent_answers_from_the_right_document_with_global_citation():
    c = _corpus()
    cid = _cid(c, "9902")
    llm = ScriptedLLM([
        json.dumps({"thought": "which docs?", "tool": "list_docs", "args": {}}),
        json.dumps({"thought": "beta", "tool": "grep", "args": {"pattern": "vault code", "doc": "beta.txt"}}),
        json.dumps({"thought": "found", "answer": "9902", "citations": [cid]}),
    ])
    res = ReActAgent(llm, Toolbox(c, BM25Retriever())).run("What is the Beta vault code?")
    assert res.answer == "9902" and res.citations == [cid]
    assert c.source(cid)[0] == "beta.txt"
