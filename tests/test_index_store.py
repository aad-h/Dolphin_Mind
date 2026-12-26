"""Persistent index cache: content-addressed embeddings and stored documents (no downloads)."""

import json
import os
import threading

import numpy as np
import pytest

from dolphinmind.index_store import IndexStore, chunk_hash, embedder_id
from dolphinmind.loaders import Section
from dolphinmind.retrieval import HashingEmbedder, SemanticRetriever, chunk_sentences


class _CountingEmbedder:
    """HashingEmbedder that records every text it was asked to encode."""

    def __init__(self, dim: int = 256):
        self.inner = HashingEmbedder(dim)
        self.cache_id = self.inner.cache_id
        self.seen: list = []

    def encode(self, texts, **kw):
        self.seen.extend(texts)
        return self.inner.encode(texts, **kw)


def test_chunk_hash_is_content_address():
    assert chunk_hash("a b") == chunk_hash("a b")
    assert chunk_hash("a b") != chunk_hash("a  b")
    assert len(chunk_hash("x")) == 64


def test_embedder_id_needs_explicit_or_attribute():
    assert embedder_id(HashingEmbedder(64)) == "hashing-v1-64"
    assert embedder_id(object()) is None
    assert embedder_id(object(), "my-model") == "my-model"
    assert HashingEmbedder(64).cache_id != HashingEmbedder(128).cache_id


def test_embeddings_round_trip_and_partial_hits(tmp_path):
    store = IndexStore(tmp_path / "idx")
    emb = _CountingEmbedder()
    first = store.encode(emb, emb.cache_id, ["alpha one", "beta two"])
    assert emb.seen == ["alpha one", "beta two"] and (store.hits, store.misses) == (0, 2)

    emb.seen.clear()
    again = store.encode(emb, emb.cache_id, ["beta two", "gamma three", "alpha one"])
    assert emb.seen == ["gamma three"]  # only the new chunk is embedded
    assert np.array_equal(again[0], first[1]) and np.array_equal(again[2], first[0])
    assert (store.hits, store.misses) == (2, 3)
    assert again.dtype == np.float32 and again.shape == (3, 256)


def test_duplicate_chunks_are_encoded_once(tmp_path):
    store = IndexStore(tmp_path)
    emb = _CountingEmbedder()
    out = store.encode(emb, emb.cache_id, ["same", "same", "other"])
    assert emb.seen == ["same", "other"]
    assert np.array_equal(out[0], out[1])


def test_vectors_are_separated_by_model_id(tmp_path):
    store = IndexStore(tmp_path)
    a, b = _CountingEmbedder(64), _CountingEmbedder(128)
    store.encode(a, a.cache_id, ["text"])
    out = store.encode(b, b.cache_id, ["text"])
    assert b.seen == ["text"] and out.shape == (1, 128)


def test_mixed_sizes_under_one_id_are_refused(tmp_path):
    store = IndexStore(tmp_path)
    store.encode(_CountingEmbedder(64), "shared", ["one"])
    with pytest.raises(ValueError, match="mixed sizes"):
        store.encode(_CountingEmbedder(128), "shared", ["one", "two"])


def test_cache_survives_a_new_instance(tmp_path):
    IndexStore(tmp_path).encode(_CountingEmbedder(), "m", ["persisted chunk"])
    emb = _CountingEmbedder()
    reopened = IndexStore(tmp_path)
    reopened.encode(emb, "m", ["persisted chunk"])
    assert emb.seen == [] and reopened.stats()["vectors"] == 1


def test_many_chunks_cross_sqlite_parameter_limit(tmp_path):
    store = IndexStore(tmp_path)
    chunks = [f"chunk number {i} word{i}" for i in range(1200)]
    first = store.encode(_CountingEmbedder(32), "m", chunks)
    emb = _CountingEmbedder(32)
    second = store.encode(emb, "m", chunks)
    assert emb.seen == [] and np.array_equal(first, second)


def test_concurrent_writers_share_one_directory(tmp_path):
    errors = []

    def work(n):
        try:
            IndexStore(tmp_path).encode(_CountingEmbedder(32), "m", [f"t{n}-{i}" for i in range(50)] + ["shared"])
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert IndexStore(tmp_path).stats()["vectors"] == 6 * 50 + 1


def test_save_embeddings_validates_shape(tmp_path):
    with pytest.raises(ValueError):
        IndexStore(tmp_path).save_embeddings("m", ["a", "b"], np.zeros((1, 4)))


def test_content_round_trip_text_and_sections(tmp_path):
    store = IndexStore(tmp_path)
    store.save_content("abc123", "plain text body", name="a.txt", format="text")
    assert store.load_content("abc123") == ("plain text body", {"name": "a.txt", "format": "text"})

    sections = [Section("Intro text.", "Intro", 1), Section("Body text.", None, 2)]
    store.save_content("pdf_1", sections, format="pdf")
    content, meta = store.load_content("pdf_1")
    assert content == sections and meta == {"format": "pdf"}
    assert store.has_content("pdf_1") and store.stats()["documents"] == 2
    assert not [n for n in os.listdir(store.docs_dir) if n.endswith(".tmp")]


def test_unknown_damaged_and_unsafe_keys_are_misses(tmp_path):
    store = IndexStore(tmp_path)
    assert store.load_content("missing") is None
    (tmp_path / "docs" / "broken.json").write_text("{not json", encoding="utf-8")
    assert store.load_content("broken") is None
    (tmp_path / "docs" / "old.json").write_text(json.dumps({"version": 0, "text": "x"}), encoding="utf-8")
    assert store.load_content("old") is None
    for bad in ("../escape", "a/b", "", "x" * 200):
        assert store.load_content(bad) is None and not store.has_content(bad)
        with pytest.raises(ValueError):
            store.save_content(bad, "nope")


def test_semantic_retriever_reuses_cached_embeddings(tmp_path):
    pytest.importorskip("faiss")
    text = " ".join(f"Sentence {i} talks about topic{i % 7}." for i in range(300))
    text += " The vault code is ALPHA7392BETA."
    chunks = chunk_sentences(text, 64, 16)
    store = IndexStore(tmp_path)

    cold_emb = _CountingEmbedder()
    cold = SemanticRetriever(cold_emb, cache=store).build(chunks)
    assert len(cold_emb.seen) == len(set(chunks))

    warm_emb = _CountingEmbedder()
    warm = SemanticRetriever(warm_emb, cache=IndexStore(tmp_path)).build(chunks)
    assert warm_emb.seen == []  # every chunk came from disk
    q = "vault code ALPHA7392BETA"
    assert warm.search(q, 3) == cold.search(q, 3)
    assert any("ALPHA7392BETA" in c for c in warm.retrieve(q, 3))


def test_semantic_retriever_cache_needs_an_id(tmp_path):
    pytest.importorskip("faiss")
    class Anonymous:
        def encode(self, texts, **_):
            return np.ones((len(texts), 4), dtype="float32")

    with pytest.raises(ValueError, match="cache_id"):
        SemanticRetriever(Anonymous(), cache=IndexStore(tmp_path))
    r = SemanticRetriever(Anonymous(), cache=IndexStore(tmp_path), cache_id="anon-4")
    assert r.build(["one chunk.", "two chunk."]).cache_id == "anon-4"
    SemanticRetriever(Anonymous())  # no cache: no id needed


def test_build_does_not_normalise_cached_vectors_in_place(tmp_path):
    pytest.importorskip("faiss")
    store = IndexStore(tmp_path)
    emb = _CountingEmbedder()
    chunks = ["alpha alpha alpha.", "beta gamma."]
    raw = emb.encode(chunks).copy()
    SemanticRetriever(emb, cache=store).build(chunks)
    stored = store.load_embeddings(emb.cache_id, chunks)
    assert all(np.allclose(s, r) for s, r in zip(stored, raw))
