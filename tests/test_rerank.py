"""Rerankers and the retrieve-many-then-rerank wrapper (fake cross-encoder, scripted LLM; no downloads)."""

import sys

import pytest

from dolphinmind import CrossEncoderReranker, LLMReranker, Reranker, RerankingRetriever, rerank
from dolphinmind.agent import ScriptedLLM
from dolphinmind.agent.tools import Document, Toolbox
from dolphinmind.rerank import RERANK_SYSTEM
from dolphinmind.retrieval import BM25Retriever, Retriever

CHUNKS = ["the red fox runs", "a blue fox sleeps", "code ZX81 opens the vault", "rain falls on the hills"]


class _Fixed(Retriever):
    """Canned ranking; records the top_k it was asked for."""

    name, description = "fixed", "canned ranking"

    def __init__(self, ranking):
        self.ranking, self.chunks, self.asked, self.builds = ranking, [], [], 0

    def build(self, chunks):
        self.chunks, self.builds = chunks, self.builds + 1
        return self

    def search(self, query, top_k=5):
        self.asked.append(top_k)
        return [(i, 1.0) for i in self.ranking[:top_k]]


class _ByWord:
    """Fake reranker: score = occurrences of the query's last word; logs the passages it saw."""

    name = "byword"

    def __init__(self):
        self.seen = []

    def score(self, query, passages):
        self.seen.append(list(passages))
        word = query.split()[-1].lower()
        return [float(p.lower().split().count(word)) for p in passages]


class _FakeCrossEncoder:
    def __init__(self):
        self.pairs, self.batch_size = None, None

    def predict(self, pairs, batch_size=32):
        self.pairs, self.batch_size = list(pairs), batch_size
        return [float(len(set(q.split()) & set(p.split()))) for q, p in pairs]


def test_reranking_reorders_candidates_from_beyond_top_k():
    base = _Fixed([0, 1, 3, 2])
    r = RerankingRetriever(base, _ByWord(), depth=4).build(CHUNKS)
    hits = r.search("open the vault", top_k=1)
    assert hits == [(2, 1.0)]  # base rank 4, promoted by the reranker
    assert base.asked == [4]  # read to depth, not top_k
    assert r.retrieve("open the vault", top_k=2) == [CHUNKS[0], CHUNKS[2]]  # document order


def test_ties_keep_base_order_and_scores_are_the_rerankers():
    r = RerankingRetriever(_Fixed([3, 1, 0]), _ByWord(), depth=3).build(CHUNKS)
    assert r.search("fox", top_k=3) == [(1, 1.0), (0, 1.0), (3, 0.0)]
    assert r.search("fox", top_k=0) == []


def test_depth_is_raised_to_top_k_and_empty_base_skips_reranker():
    base, rr = _Fixed([0, 1, 2, 3]), _ByWord()
    r = RerankingRetriever(base, rr, depth=2).build(CHUNKS)
    assert len(r.search("fox", top_k=3)) == 3 and base.asked == [3]
    empty = RerankingRetriever(_Fixed([]), rr).build(CHUNKS)
    rr.seen.clear()
    assert empty.search("fox") == [] and rr.seen == []


def test_wrapper_builds_base_once_and_shares_an_existing_index():
    built = _Fixed([0]).build(CHUNKS)
    r = RerankingRetriever(built, _ByWord())
    assert r.chunks == CHUNKS and built.builds == 1  # usable without build()
    r.build(CHUNKS)
    assert built.builds == 1
    fresh = _Fixed([0])
    RerankingRetriever(fresh, _ByWord()).build(CHUNKS)
    assert fresh.builds == 1 and fresh.chunks == CHUNKS


def test_wrapper_metadata_and_validation():
    r = RerankingRetriever(BM25Retriever(), _ByWord())
    assert r.name == "bm25+byword" and r.description == BM25Retriever.description
    with pytest.raises(RuntimeError):
        r.search("fox")
    with pytest.raises(ValueError):
        r.build([])
    with pytest.raises(ValueError):
        RerankingRetriever(BM25Retriever(), _ByWord(), depth=0)

    class Short:
        name = "short"

        def score(self, query, passages):
            return [1.0]

    bad = RerankingRetriever(_Fixed([0, 1]), Short()).build(CHUNKS)
    with pytest.raises(ValueError, match="2 passages"):
        bad.search("fox")


def test_rerank_helper_and_protocol():
    base = BM25Retriever()
    assert rerank(base, None) is base
    wrapped = rerank(base, _ByWord(), depth=7)
    assert isinstance(wrapped, RerankingRetriever) and wrapped.depth == 7
    assert isinstance(_ByWord(), Reranker) and isinstance(LLMReranker(ScriptedLLM([])), Reranker)


def test_cross_encoder_scores_pairs_with_injected_model():
    model = _FakeCrossEncoder()
    ce = CrossEncoderReranker(model=model, batch_size=8)
    assert ce.score("red fox", ["the red fox", "blue"]) == [2.0, 0.0]
    assert model.pairs == [("red fox", "the red fox"), ("red fox", "blue")] and model.batch_size == 8
    assert ce.score("q", []) == []
    with pytest.raises(ValueError):
        CrossEncoderReranker(model=model, batch_size=0)


def test_cross_encoder_imports_sentence_transformers_lazily(monkeypatch):
    import dolphinmind.rerank  # noqa: F401 - importing the module must not need the library

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError):
        CrossEncoderReranker()


def test_llm_reranker_parses_clamps_and_prompts():
    llm = ScriptedLLM(["8", "Relevance: 3.5/10", "irrelevant", "42"])
    rr = LLMReranker(llm, max_chars=10)
    assert rr.score("Who?", ["a" * 50, "b", "c", "d"]) == [8.0, 3.5, -1.0, 10.0]
    assert len(llm.calls) == 4 and llm.calls[0][0]["content"] == RERANK_SYSTEM
    assert "a" * 10 in llm.calls[0][1]["content"] and "a" * 11 not in llm.calls[0][1]["content"]
    assert "Question: Who?" in llm.calls[1][1]["content"]
    assert LLMReranker.parse("-4") == 0.0
    with pytest.raises(ValueError):
        LLMReranker(llm, max_chars=0)


def test_llm_reranked_bm25_promotes_the_judged_chunk():
    # BM25 ranks "fox" chunks equally (doc order); the judge prefers chunk 1
    llm = ScriptedLLM(["2", "9"])
    r = RerankingRetriever(BM25Retriever(), LLMReranker(llm), depth=5).build(CHUNKS)
    assert [i for i, _ in r.search("fox", top_k=1)] == [1]


def test_toolbox_search_doc_uses_reranked_order():
    doc = Document("Ann was born in Tuholm. Bob sells salt in Tuholm. " + "Cy rows boats. " * 40,
                   chunk_size=12, overlap=2)
    base = BM25Retriever()
    tb = Toolbox(doc, RerankingRetriever(base, _ByWord(), depth=10))
    assert base.chunks == doc.chunks
    out = tb.search_doc("salt", k=1)
    assert "Bob sells salt" in out
    assert "keyword search" in tb.specs()  # describes the base retriever
