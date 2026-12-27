"""HTTP service tests: FastAPI TestClient + ScriptedLLM / fake embedder (no GPU, network or key)."""

import json
import sys
import threading
from typing import List

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dolphinmind.agent import Document, ScriptedLLM  # noqa: E402
from dolphinmind.agent.react import ReActAgent  # noqa: E402
from dolphinmind.agent.tools import Toolbox  # noqa: E402
from dolphinmind.evaluation import NEEDLES, insert_needle, make_haystack  # noqa: E402
from dolphinmind.retrieval import HashingEmbedder  # noqa: E402
from dolphinmind.server import DocStore, create_app, doc_key  # noqa: E402

BOOK = insert_needle(make_haystack(3_000), NEEDLES[0]["text"], 60)


def _needle_cid(text=BOOK, chunk_size=256, overlap=64):
    return next(i for i, c in enumerate(Document(text, chunk_size, overlap).chunks) if "ALPHA7392BETA" in c)


def _replies(cid) -> List[str]:
    return [
        json.dumps({"thought": "look for it", "tool": "grep", "args": {"pattern": "authentication code", "k": 1}}),
        json.dumps({"thought": "found it", "answer": "ALPHA7392BETA", "citations": [cid]}),
    ]


class Factory:
    """Hands each request its own ScriptedLLM and records how many were made."""

    def __init__(self, replies: List[str]):
        self.replies, self.made = replies, []

    def __call__(self):
        llm = ScriptedLLM(self.replies)
        self.made.append(llm)
        return llm


def _client(replies=None, **kw):
    factory = Factory(_replies(_needle_cid()) if replies is None else replies)
    return TestClient(create_app(llm_factory=factory, **kw)), factory


def _events(body: str):
    out = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_health_upload_and_chunk_lookup():
    client, _ = _client()
    assert client.get("/health").json() == {"status": "ok", "docs": 0, "sessions": 0}
    r = client.post("/docs", json={"text": BOOK})
    assert r.status_code == 200
    info = r.json()
    assert info["doc_id"] == doc_key(BOOK, 256, 64) and info["n_chunks"] == len(Document(BOOK).chunks)
    assert info["search"] == "bm25" and info["semantic"] is False
    # identical upload is served from the cache
    assert client.post("/docs", json={"text": BOOK}).json()["doc_id"] == info["doc_id"]
    assert client.get("/health").json()["docs"] == 1
    assert client.get(f"/docs/{info['doc_id']}").json() == info
    cid = _needle_cid()
    chunk = client.get(f"/docs/{info['doc_id']}/chunks/{cid}").json()
    assert "ALPHA7392BETA" in chunk["text"]
    assert client.get(f"/docs/{info['doc_id']}/chunks/9999").status_code == 404
    assert client.get("/docs/nope").status_code == 404


def test_upload_validation():
    client, _ = _client()
    assert client.post("/docs", json={"text": "   "}).status_code == 422
    assert client.post("/docs", json={"text": "a.", "chunk_size": 32, "overlap": 32}).status_code == 422
    small, _ = _client(max_doc_chars=10)
    assert small.post("/docs", json={"text": "x" * 11}).status_code == 413


def test_ask_by_doc_id_returns_answer_citations_and_steps():
    client, factory = _client()
    doc_id = client.post("/docs", json={"text": BOOK}).json()["doc_id"]
    r = client.post("/ask", json={"question": "What is the authentication code?", "doc_id": doc_id})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["answer"] == "ALPHA7392BETA" and data["doc_id"] == doc_id
    assert data["citations"][0]["chunk_id"] == _needle_cid()
    assert data["tool_calls"] == 1 and data["steps"][0]["tool"] == "grep"
    assert len(factory.made) == 1


def test_ask_with_inline_text_caches_doc_and_validates_source():
    client, _ = _client()
    r = client.post("/ask", json={"question": "code?", "text": BOOK})
    assert r.status_code == 200 and r.json()["answer"] == "ALPHA7392BETA"
    assert client.get(f"/docs/{r.json()['doc_id']}").status_code == 200
    assert client.post("/ask", json={"question": "q"}).status_code == 422
    assert client.post("/ask", json={"question": "q", "doc_id": "x", "text": "y"}).status_code == 422
    assert client.post("/ask", json={"question": "q", "doc_id": "missing"}).status_code == 404
    assert client.post("/ask", json={"question": "q", "text": BOOK, "max_steps": 0}).status_code == 422


def test_each_request_gets_fresh_toolbox_and_llm():
    """Citations seen in one request must not validate citations in the next."""
    cid = _needle_cid()
    client, factory = _client([json.dumps({"answer": "ALPHA7392BETA", "citations": [cid]})])
    doc_id = client.post("/docs", json={"text": BOOK}).json()["doc_id"]
    for _ in range(2):
        data = client.post("/ask", json={"question": "q", "doc_id": doc_id}).json()
        assert data["citations"] == []  # never read in this request -> dropped
    assert len(factory.made) == 2


def test_backend_error_maps_to_502():
    client, _ = _client([])  # empty script -> ScriptedLLM raises RuntimeError
    r = client.post("/ask", json={"question": "q", "text": BOOK})
    assert r.status_code == 502 and "model backend error" in r.json()["detail"]


def test_stream_emits_start_steps_and_answer():
    client, _ = _client()
    doc_id = client.post("/docs", json={"text": BOOK}).json()["doc_id"]
    with client.stream("GET", "/ask/stream", params={"doc_id": doc_id, "question": "code?"}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    events = _events(body)
    assert [e for e, _ in events] == ["start", "step", "answer"]
    assert events[0][1]["question"] == "code?"
    step = events[1][1]
    assert step["index"] == 1 and step["tool"] == "grep" and "ALPHA7392BETA" in step["observation"]
    assert events[2][1]["answer"] == "ALPHA7392BETA" and events[2][1]["citations"][0]["chunk_id"] == _needle_cid()


def test_stream_errors():
    client, _ = _client([])
    assert client.get("/ask/stream", params={"doc_id": "missing", "question": "q"}).status_code == 404
    doc_id = client.post("/docs", json={"text": BOOK}).json()["doc_id"]
    assert client.get("/ask/stream", params={"doc_id": doc_id, "question": "q", "max_steps": 99}).status_code == 422
    body = client.get("/ask/stream", params={"doc_id": doc_id, "question": "q"}).text
    events = _events(body)
    assert [e for e, _ in events] == ["start", "error"]
    assert "ran out of responses" in events[1][1]["detail"]


def test_stream_steps_arrive_before_the_agent_finishes():
    """Over a real socket, the step event is readable while the model is still blocked on its next reply.

    (TestClient buffers whole responses, so this runs uvicorn on a loopback port.)
    """
    uvicorn = pytest.importorskip("uvicorn")
    import socket
    import time

    import httpx

    release = threading.Event()
    cid = _needle_cid()

    class SlowLLM(ScriptedLLM):
        def chat(self, messages):
            if self.calls:  # second call: wait until the client has seen the first step
                if not release.wait(5):
                    raise RuntimeError("step event was not delivered before the agent finished")
            return super().chat(messages)

    app = create_app(llm_factory=lambda: SlowLLM(_replies(cid)))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not server.started:
            assert time.time() < deadline, "server did not start"
            time.sleep(0.02)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=10) as http:
            doc_id = http.post("/docs", json={"text": BOOK}).json()["doc_id"]
            seen = []
            with http.stream("GET", "/ask/stream", params={"doc_id": doc_id, "question": "q"}) as r:
                for line in r.iter_lines():
                    if line.startswith("event: "):
                        seen.append(line[7:])
                        if line == "event: step":
                            release.set()
    finally:
        server.should_exit = True
        thread.join(10)
    assert seen == ["start", "step", "answer"]


def test_doc_store_lru_and_semantic_index():
    made = []

    def embedder():
        made.append(1)
        return HashingEmbedder(dim=256)

    store = DocStore(max_docs=2, embedder_factory=embedder)
    a, b = store.add("alpha text. more."), store.add("beta text. more.")
    store.get(a.doc_id)  # touch a -> b is least recently used
    store.add("gamma text. more.")
    assert len(store) == 2 and store.get(b.doc_id) is None and store.get(a.doc_id) is not None
    assert a.info()["search"] == "hybrid" and a.info()["semantic"] is True
    assert a.retriever.chunks is a.doc.chunks and len(made) == 1  # embedder built once, reused
    with pytest.raises(ValueError):
        DocStore(max_docs=0)

    # search_doc works through the API with the prebuilt index
    replies = [json.dumps({"tool": "search_doc", "args": {"query": "authentication code", "k": 1}}),
               json.dumps({"answer": "ALPHA7392BETA", "citations": [_needle_cid()]})]
    client = TestClient(create_app(llm_factory=lambda: ScriptedLLM(replies), store=DocStore(embedder_factory=embedder)))
    data = client.post("/ask", json={"question": "What is the authentication code?", "text": BOOK}).json()
    assert data["steps"][0]["tool"] == "search_doc" and "ALPHA7392BETA" in data["steps"][0]["observation"]
    assert data["citations"][0]["chunk_id"] == _needle_cid()


def test_keyword_search_doc_works_without_an_embedder(monkeypatch):
    """The default service needs neither FAISS nor sentence-transformers, and tells the model so."""
    monkeypatch.setitem(sys.modules, "faiss", None)  # importing it raises ImportError
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    client, factory = _client([
        json.dumps({"tool": "search_doc", "args": {"query": "What is the authentication code?", "k": 1}}),
        json.dumps({"answer": "ALPHA7392BETA", "citations": [_needle_cid()]}),
    ])
    data = client.post("/ask", json={"question": "What is the authentication code?", "text": BOOK}).json()
    assert "ALPHA7392BETA" in data["steps"][0]["observation"]
    assert [c["chunk_id"] for c in data["citations"]] == [_needle_cid()]
    system = factory.made[0].calls[0][0]["content"]
    assert "keyword search" in system and "semantic" not in system


def test_react_on_step_callback():
    cid = _needle_cid()
    seen = []
    res = ReActAgent(ScriptedLLM(_replies(cid)), Toolbox(Document(BOOK))).run("q", on_step=seen.append)
    assert [s.tool for s in seen] == ["grep", None] and seen == res.steps


MEMO = "The quarterly memo is short. The vault code of the archive is 5531. Nothing else changed."


def _corpus_replies(cid):
    return [
        json.dumps({"thought": "docs?", "tool": "list_docs", "args": {}}),
        json.dumps({"thought": "scope", "tool": "grep", "args": {"pattern": "vault code", "doc": "memo.txt"}}),
        json.dumps({"thought": "found", "answer": "5531", "citations": [cid]}),
    ]


def test_ask_over_several_documents_cites_their_names():
    book_chunks = len(Document(BOOK).chunks)
    client, _ = _client(_corpus_replies(book_chunks))  # the memo is one chunk, right after the book
    book_id = client.post("/docs", json={"text": BOOK, "name": "book.txt"}).json()["doc_id"]
    memo = client.post("/docs", json={"text": MEMO, "name": "memo.txt"}).json()
    assert memo["name"] == "memo.txt"
    r = client.post("/ask", json={"question": "archive code?", "doc_ids": [book_id, memo["doc_id"]]})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["answer"] == "5531"
    assert data["citations"] == [{"chunk_id": book_chunks, "text": MEMO, "doc": "memo.txt", "doc_chunk_id": 0}]
    assert "- memo.txt: chunks" in data["steps"][0]["observation"]
    # the corpus is cached under its own id, so chunk lookup and /docs work on it
    corpus_id = data["doc_id"]
    assert corpus_id not in (book_id, memo["doc_id"])
    info = client.get(f"/docs/{corpus_id}").json()
    assert info["n_chunks"] == book_chunks + 1
    assert info["documents"] == [
        {"doc_id": book_id, "name": "book.txt", "first_chunk": 0, "last_chunk": book_chunks - 1},
        {"doc_id": memo["doc_id"], "name": "memo.txt", "first_chunk": book_chunks, "last_chunk": book_chunks},
    ]
    assert client.get(f"/docs/{corpus_id}/chunks/{book_chunks}").json()["text"] == MEMO


def test_corpus_request_validation():
    client, _ = _client()
    a = client.post("/docs", json={"text": BOOK}).json()["doc_id"]
    b = client.post("/docs", json={"text": MEMO, "chunk_size": 64, "overlap": 8}).json()["doc_id"]
    c = client.post("/docs", json={"text": MEMO}).json()["doc_id"]
    ask = lambda **kw: client.post("/ask", json={"question": "q", **kw})  # noqa: E731
    assert ask(doc_ids=[a, "missing"]).status_code == 404
    assert ask(doc_ids=[a, a]).status_code == 422
    assert "share chunk_size" in ask(doc_ids=[a, b]).json()["detail"]
    assert ask(doc_ids=[]).status_code == 422
    assert ask(doc_id=a, doc_ids=[a, c]).status_code == 422
    assert client.get("/ask/stream", params={"question": "q"}).status_code == 422


def test_unnamed_corpus_documents_fall_back_to_doc_ids():
    store = DocStore()
    a, b = store.add(BOOK), store.add(MEMO, name="  ")
    assert b.name is None
    assert store.add(MEMO, name="memo.txt").name == "memo.txt"  # named on a later upload
    corpus = store.combine([a.doc_id, b.doc_id])
    assert corpus.doc.names == [a.doc_id, "memo.txt"]
    assert store.combine([a.doc_id, b.doc_id]) is corpus  # cached
    assert store.combine([b.doc_id, a.doc_id]).doc_id != corpus.doc_id  # order fixes numbering


def test_stream_over_several_documents():
    book_chunks = len(Document(BOOK).chunks)
    client, _ = _client(_corpus_replies(book_chunks))
    ids = [client.post("/docs", json={"text": t, "name": n}).json()["doc_id"]
           for t, n in ((BOOK, "book.txt"), (MEMO, "memo.txt"))]
    r = client.get("/ask/stream", params={"question": "archive code?", "doc_ids": ids})
    assert r.status_code == 200
    events = _events(r.text)
    assert events[0][0] == "start" and events[0][1]["doc_id"].startswith("c")
    assert [e for e, _ in events] == ["start", "step", "step", "answer"]
    assert events[-1][1]["citations"][0]["doc"] == "memo.txt"


GUIDE_MD = "# Guide\n\nWelcome.\n\n## Vault\nThe vault code of the archive is 5531.\n"


def test_markdown_upload_keeps_sections_in_chunks_and_citations():
    store = DocStore()
    cid = store.add(GUIDE_MD, fmt="markdown").doc.chunks.index("Vault\nThe vault code of the archive is 5531.")
    replies = [json.dumps({"thought": "t", "tool": "grep", "args": {"pattern": "vault code"}}),
               json.dumps({"thought": "t", "answer": "5531", "citations": [cid]})]
    client, _ = _client(replies, store=store)
    info = client.post("/docs", json={"text": GUIDE_MD, "format": "markdown", "name": "guide.md"}).json()
    assert info["format"] == "markdown" and info["sections"] == 2
    assert info["doc_id"] == doc_key(GUIDE_MD, 256, 64, "markdown") != doc_key(GUIDE_MD, 256, 64)
    plain = client.post("/docs", json={"text": GUIDE_MD}).json()
    assert plain["format"] == "text" and "sections" not in plain and plain["doc_id"] == doc_key(GUIDE_MD, 256, 64)
    chunk = client.get(f"/docs/{info['doc_id']}/chunks/{cid}").json()
    assert chunk["section"] == "Guide > Vault" and "page" not in chunk
    data = client.post("/ask", json={"question": "vault code?", "doc_id": info["doc_id"]}).json()
    assert data["answer"] == "5531" and data["citations"][0]["section"] == "Guide > Vault"
    assert "[chunk 1 | Guide > Vault]" in data["steps"][0]["observation"]


def test_corpus_keeps_member_sections():
    client, _ = _client([])
    md = client.post("/docs", json={"text": GUIDE_MD, "format": "markdown", "name": "guide.md"}).json()["doc_id"]
    txt = client.post("/docs", json={"text": "Plain notes. Nothing else.", "name": "notes.txt"}).json()["doc_id"]
    corpus = client.app.state.store.combine([txt, md])
    assert corpus.doc.locations == [(None, None), ("Guide", None), ("Guide > Vault", None)]
    assert client.get(f"/docs/{corpus.doc_id}/chunks/2").json()["section"] == "Guide > Vault"


def test_pdf_upload_as_base64(tiny_pdf):
    pytest.importorskip("pypdf")
    import base64

    client, _ = _client([])
    pdf = base64.b64encode(tiny_pdf(["Cover page.", "The vault code is 4417."])).decode()
    info = client.post("/docs", json={"pdf_base64": pdf, "name": "log.pdf"}).json()
    assert info["format"] == "pdf" and info["sections"] == 2 and info["n_chunks"] == 2
    assert client.get(f"/docs/{info['doc_id']}/chunks/1").json() == {
        "doc_id": info["doc_id"], "chunk_id": 1, "text": "The vault code is 4417.", "page": 2}


def test_upload_format_validation():
    import base64

    client, _ = _client([])
    assert client.post("/docs", json={"text": "x", "format": "pdf"}).status_code == 422
    assert client.post("/docs", json={"pdf_base64": "QQ==", "format": "markdown"}).status_code == 422
    assert client.post("/docs", json={"text": "x", "pdf_base64": "QQ=="}).status_code == 422
    assert client.post("/docs", json={}).status_code == 422
    assert client.post("/docs", json={"text": "x", "format": "docx"}).status_code == 422
    r = client.post("/docs", json={"pdf_base64": "not base64!"})
    assert r.status_code == 422 and "base64" in r.json()["detail"]
    r = client.post("/docs", json={"pdf_base64": base64.b64encode(b"junk").decode()})
    assert r.status_code in (422, 501)  # unreadable PDF, or pypdf not installed
    r = client.post("/docs", json={"text": "<!-- only a comment -->", "format": "markdown"})
    assert r.status_code == 422 and "no text" in r.json()["detail"]
    small, _ = _client([], max_doc_chars=10)
    assert small.post("/docs", json={"pdf_base64": base64.b64encode(b"x" * 40).decode()}).status_code == 413
