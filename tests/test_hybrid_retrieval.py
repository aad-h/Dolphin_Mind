"""BM25 and hybrid (reciprocal rank fusion) retrieval; BM25 tests need neither FAISS nor a model."""

import math

import pytest

from dolphinmind.agent.tools import Document, Toolbox
from dolphinmind.evaluation import NEEDLES, insert_needle, make_haystack
from dolphinmind.retrieval import (BM25Retriever, HashingEmbedder, HybridRetriever, Retriever, SemanticRetriever,
                                   default_retriever)

CHUNKS = ["the red fox runs", "a blue fox sleeps", "code ZX81 opens the vault", "rain falls on the hills"]


class _Fixed(Retriever):
    """Returns a canned ranking and counts how often it was (re)built."""

    def __init__(self, ranking):
        self.ranking, self.chunks, self.builds = ranking, [], 0

    def build(self, chunks):
        self.chunks, self.builds = chunks, self.builds + 1
        return self

    def search(self, query, top_k=5):
        return [(i, 1.0) for i in self.ranking[:top_k]]


# -- BM25 --------------------------------------------------------------------------------

def test_bm25_ranks_rare_terms_first_and_drops_non_matches():
    r = BM25Retriever().build(CHUNKS)
    hits = r.search("the blue fox", top_k=4)
    assert [i for i, _ in hits] == [1, 0]  # "blue" is rarer than "fox"; "the" is ignored
    assert hits[0][1] > hits[1][1] > 0
    assert [i for i, _ in r.search("zx81?")] == [2]  # case and punctuation insensitive
    assert r.search("unicorn") == [] and r.search("of the") == [] and r.search("fox", top_k=0) == []


def test_bm25_matches_the_okapi_formula():
    r = BM25Retriever(k1=1.2, b=0.5).build(["fox fox owl", "owl"])
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.5 + 0.5 * 3 / 2)
    assert r.search("fox") == [(0, pytest.approx(idf * 2 * 2.2 / (2 + norm)))]


def test_bm25_length_normalisation_ties_and_rebuild():
    short_wins = BM25Retriever().build(["fox " + "filler " * 50, "fox den"])
    assert [i for i, _ in short_wins.search("fox")] == [1, 0]
    no_norm = BM25Retriever(b=0).build(["fox " + "filler " * 50, "fox den"])
    assert [i for i, _ in no_norm.search("fox")] == [0, 1]  # equal scores: document order
    assert [i for i, _ in no_norm.build(["owl", "fox"]).search("fox")] == [1]  # old postings are gone


def test_bm25_finds_needle_in_long_document():
    text = insert_needle(make_haystack(4_000), NEEDLES[0]["text"], 70)
    context = BM25Retriever().build_context(text, "What is the authentication code?", 256, 64, top_k=2)
    assert "ALPHA7392BETA" in context
    assert len(context.split()) < 1_000


def test_bm25_validation():
    with pytest.raises(RuntimeError):
        BM25Retriever().search("fox")
    with pytest.raises(ValueError):
        BM25Retriever().build([])
    for bad in ({"k1": -1}, {"b": 1.5}):
        with pytest.raises(ValueError):
            BM25Retriever(**bad)
    assert BM25Retriever().build(["...", "the"]).search("fox") == []  # chunks with no keywords


# -- hybrid ------------------------------------------------------------------------------

def test_rrf_rewards_agreement_between_rankings():
    r = HybridRetriever([_Fixed([0, 2, 1]), _Fixed([3, 2])], rrf_k=60).build(CHUNKS)
    hits = r.search("q", top_k=4)
    assert [i for i, _ in hits] == [2, 0, 3, 1]  # 2 is in both lists; 0 and 3 tie -> document order
    assert hits[0][1] == pytest.approx(2 / 62) and hits[1][1] == pytest.approx(1 / 61)
    assert r.retrieve("q", top_k=2) == [CHUNKS[0], CHUNKS[2]]  # document order
    assert r.search("q", top_k=0) == []


def test_hybrid_looks_deeper_than_top_k():
    # chunk 1 is second in both rankings: only found for top_k=1 because each list is read to `depth`
    parts = [_Fixed([0, 1]), _Fixed([2, 1])]
    assert HybridRetriever(parts).build(CHUNKS).search("q", top_k=1)[0][0] == 1
    assert HybridRetriever(parts, depth=1).build(CHUNKS).search("q", top_k=1)[0][0] == 0


def test_hybrid_reuses_built_indexes_and_validates():
    a, b = _Fixed([0]).build(CHUNKS), _Fixed([1])
    HybridRetriever([a, b]).build(CHUNKS)
    assert (a.builds, b.builds) == (1, 1)
    with pytest.raises(ValueError):
        HybridRetriever([])
    with pytest.raises(ValueError):
        HybridRetriever([a], depth=0)
    with pytest.raises(ValueError):
        HybridRetriever([a]).build([])
    with pytest.raises(RuntimeError):
        HybridRetriever([a]).search("q")


def test_hybrid_recovers_keyword_hit_the_embedder_misses():
    pytest.importorskip("faiss")

    class NoCodes(HashingEmbedder):
        """An embedder blind to identifiers, like a semantic model on an unseen code."""

        def encode(self, texts, **kw):
            return super().encode([t.lower().replace("zx81", "") for t in texts], **kw) + 1e-3

    semantic = SemanticRetriever(embedding_model=NoCodes())
    query = "red blue fox ZX81"
    assert 2 not in [i for i, _ in semantic.build(CHUNKS).search(query, top_k=2)]
    hybrid = HybridRetriever([semantic, BM25Retriever()]).build(CHUNKS)
    assert 2 in [i for i, _ in hybrid.search(query, top_k=3)]


# -- agent integration -------------------------------------------------------------------

def test_toolbox_search_doc_works_with_bm25():
    doc = Document("Ann was born in Tuholm. " + "Bob sells salt. " * 60, chunk_size=20, overlap=5)
    retriever = BM25Retriever()
    tb = Toolbox(doc, retriever)
    assert retriever.chunks == doc.chunks  # built by the toolbox
    postings = retriever._postings
    assert Toolbox(doc, retriever).retriever._postings is postings  # and reused afterwards
    assert "Tuholm" in tb.search_doc("Who comes from Tuholm?") and tb.seen == {0}
    assert tb.search_doc("unicorn") == "no results"


def test_default_retriever_is_bm25_or_hybrid():
    assert isinstance(default_retriever(), BM25Retriever)
    semantic = SemanticRetriever(embedding_model=HashingEmbedder())
    hybrid = default_retriever(semantic)
    assert isinstance(hybrid, HybridRetriever) and hybrid.retrievers[0] is semantic
    assert [r.name for r in hybrid.retrievers] == ["semantic", "bm25"]


def test_search_doc_description_matches_the_retriever():
    doc = Document("Ann was born in Tuholm.")

    def spec(retriever):
        return next((line for line in Toolbox(doc, retriever).specs().splitlines() if "search_doc" in line), None)

    assert spec(None) is None  # not advertised when it cannot work
    assert "keyword search" in spec(BM25Retriever()) and "semantic" not in spec(BM25Retriever())
    assert "relevance-ranked search;" in spec(_Fixed([0]))  # custom retrievers get a neutral description
    # a hybrid only claims meaning + keywords when it fuses both
    assert "meaning" not in spec(HybridRetriever([BM25Retriever()]))
    pytest.importorskip("faiss")
    semantic = SemanticRetriever(embedding_model=HashingEmbedder())
    assert "semantic search" in spec(semantic) and "keyword" not in spec(semantic)
    assert "hybrid search combining meaning and exact keywords" in spec(default_retriever(semantic))
