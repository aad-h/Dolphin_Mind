"""Persistent DocStore: uploads and embeddings on disk survive a restart (no downloads)."""

import argparse
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dolphinmind.agent import ScriptedLLM  # noqa: E402
from dolphinmind.evaluation import NEEDLES, insert_needle, make_haystack  # noqa: E402
from dolphinmind.index_store import IndexStore  # noqa: E402
from dolphinmind.retrieval import HashingEmbedder  # noqa: E402
from dolphinmind.server import DocStore, create_app  # noqa: E402
from dolphinmind.server import store as store_mod  # noqa: E402
from dolphinmind.server.__main__ import MODEL, build_store  # noqa: E402

BOOK = insert_needle(make_haystack(3_000), NEEDLES[0]["text"], 60)
GUIDE = "# Guide\n\nIntro words here.\n\n## Vault\n\nThe vault code is 5531.\n"


class _Counting(HashingEmbedder):
    def __init__(self):
        super().__init__(256)
        self.encoded: list = []

    def encode(self, texts, **kw):
        self.encoded.extend(texts)
        return super().encode(texts, **kw)


def test_text_upload_is_restored_by_a_new_store(tmp_path):
    first = DocStore(index=IndexStore(tmp_path))
    a = first.add(BOOK, name="book.txt")
    restarted = DocStore(index=IndexStore(tmp_path))
    assert len(restarted) == 0
    back = restarted.get(a.doc_id)
    assert back is not None and back.doc.chunks == a.doc.chunks
    assert back.name == "book.txt" and back.info()["search"] == "bm25" and len(restarted) == 1
    assert restarted.add(BOOK).doc.chunks == a.doc.chunks  # re-upload after restart: same entry


def test_without_an_index_nothing_is_restored(tmp_path):
    a = DocStore().add(BOOK)
    assert DocStore().get(a.doc_id) is None


def test_markdown_is_restored_without_reparsing(tmp_path, monkeypatch):
    a = DocStore(index=IndexStore(tmp_path)).add(GUIDE, chunk_size=64, overlap=8, fmt="markdown")

    def no_parse(*_a, **_k):
        raise AssertionError("restored entries must not be parsed again")

    monkeypatch.setattr(store_mod, "parse_document", no_parse)
    restarted = DocStore(index=IndexStore(tmp_path))
    back = restarted.get(a.doc_id)
    assert back.format == "markdown" and back.doc.locations == a.doc.locations
    assert back.doc.chunk_size == 64 and back.doc.overlap == 8
    assert restarted.add(GUIDE, chunk_size=64, overlap=8, fmt="markdown").doc_id == a.doc_id


def test_evicted_entry_comes_back_from_disk(tmp_path):
    store = DocStore(max_docs=1, index=IndexStore(tmp_path))
    a = store.add("alpha text. more.")
    store.add("beta text. more.")
    assert len(store) == 1
    assert store.get(a.doc_id).doc.text == "alpha text. more."


def test_semantic_embeddings_are_reused_after_restart(tmp_path):
    pytest.importorskip("faiss")
    first_emb = _Counting()
    a = DocStore(embedder_factory=lambda: first_emb, index=IndexStore(tmp_path)).add(BOOK)
    assert first_emb.encoded and a.info()["search"] == "hybrid"

    second_emb = _Counting()
    restarted = DocStore(embedder_factory=lambda: second_emb, index=IndexStore(tmp_path))
    back = restarted.get(a.doc_id)
    assert second_emb.encoded == [] and back.info()["search"] == "hybrid"
    assert back.retriever.search("authentication code", 3) == a.retriever.search("authentication code", 3)


def test_corpus_is_restored_from_its_members(tmp_path):
    pytest.importorskip("faiss")
    emb = _Counting()
    store = DocStore(embedder_factory=lambda: emb, index=IndexStore(tmp_path))
    x, y = store.add("Alpha facts. The door is red.", name="x.txt"), store.add("Beta facts. Ten cats.", name="y.txt")
    corpus = store.combine([x.doc_id, y.doc_id])
    n_encoded = len(emb.encoded)
    assert n_encoded == len(set(emb.encoded))  # corpus chunks were already embedded as members

    emb2 = _Counting()
    restarted = DocStore(embedder_factory=lambda: emb2, index=IndexStore(tmp_path))
    back = restarted.get(corpus.doc_id)
    assert back is not None and back.doc.names == ["x.txt", "y.txt"] and back.members == [x.doc_id, y.doc_id]
    assert emb2.encoded == []


def test_damaged_or_orphaned_entries_are_misses(tmp_path):
    index = IndexStore(tmp_path)
    index.save_content("0123456789abcdef", "text", kind="document")  # no chunking recorded
    index.save_content("cdeadbeefdeadbee", "", kind="corpus", members=["ffffffffffffffff"])
    store = DocStore(index=index)
    assert store.get("0123456789abcdef") is None and store.get("cdeadbeefdeadbee") is None
    assert store.get("../../etc/passwd") is None


def test_cached_semantic_store_needs_an_embedder_id(tmp_path):
    class Anonymous:
        def encode(self, texts, **_):
            raise AssertionError("never reached")

    store = DocStore(embedder_factory=Anonymous, index=IndexStore(tmp_path))
    with pytest.raises(ValueError, match="cache_id"):
        store.add("some text.")


def test_api_answers_about_a_doc_uploaded_before_restart(tmp_path):
    def app():
        replies = [json.dumps({"tool": "grep", "args": {"pattern": "authentication code", "k": 1}}),
                   json.dumps({"answer": "ALPHA7392BETA", "citations": []})]
        return TestClient(create_app(llm_factory=lambda: ScriptedLLM(replies),
                                     store=DocStore(index=IndexStore(tmp_path))))

    doc_id = app().post("/docs", json={"text": BOOK, "name": "book.txt"}).json()["doc_id"]
    client = app()  # a fresh process: empty memory, same index directory
    assert client.get(f"/docs/{doc_id}").json()["name"] == "book.txt"
    data = client.post("/ask", json={"doc_id": doc_id, "question": "code?"}).json()
    assert data["answer"] == "ALPHA7392BETA"
    health = client.get("/health").json()
    assert health["index"]["documents"] == 1 and health["docs"] == 1
    assert client.get("/docs/ffffffffffffffff").status_code == 404
    assert "index" not in TestClient(create_app(llm_factory=lambda: ScriptedLLM(["{}"]))).get("/health").json()


def test_build_store_from_command_line_args(tmp_path):
    args = argparse.Namespace(max_docs=4, semantic=False, index_dir=str(tmp_path / "idx"))
    store = build_store(args)
    assert store.max_docs == 4 and store.index is not None and store._embedder_id == MODEL
    assert (tmp_path / "idx" / "embeddings.sqlite").exists()
    assert build_store(argparse.Namespace(max_docs=4, semantic=False, index_dir=None)).index is None
