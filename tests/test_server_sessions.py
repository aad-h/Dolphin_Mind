"""Conversations over HTTP: session ids, follow-up rewriting, SSE rewrite events (ScriptedLLM, no key)."""

import json
from typing import List

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dolphinmind.agent import Document, ScriptedLLM, Tracer  # noqa: E402
from dolphinmind.agent.conversation import LexicalRewriter, SessionStore  # noqa: E402
from dolphinmind.server import ResponseCache, create_app  # noqa: E402

FILL = lambda s: " ".join(f"{s}{i}" for i in range(200))  # noqa: E731
BOOK = (f"{FILL('a')} Brightwater Abbey was founded by Abbot Elric in 1132. {FILL('b')} "
        f"Abbot Elric was born in the village of Oakmere. {FILL('c')} "
        f"The miller Tomas was born in Ashford. {FILL('d')}")
CHUNKS = Document(BOOK).chunks
FOUNDER = next(i for i, c in enumerate(CHUNKS) if "founded by" in c)
BIRTH = next(i for i, c in enumerate(CHUNKS) if "Oakmere" in c)


def _answer(text: str, cid: int) -> List[str]:
    return [json.dumps({"thought": "look", "tool": "read_section", "args": {"chunk_id": cid}}),
            json.dumps({"thought": "done", "answer": text, "citations": [cid]})]


class Queue:
    """Hands out one ScriptedLLM per backend call, from a list of reply lists."""

    def __init__(self, scripts: List[List[str]]):
        self.scripts, self.made = list(scripts), []

    def __call__(self):
        llm = ScriptedLLM(self.scripts.pop(0))
        self.made.append(llm)
        return llm


def _events(body: str):
    out = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def _setup(scripts, **kw):
    q = Queue(scripts)
    client = TestClient(create_app(llm_factory=q, **kw))
    doc_id = client.post("/docs", json={"text": BOOK}).json()["doc_id"]
    return client, q, doc_id


def test_follow_up_is_rewritten_with_the_model_and_recorded():
    client, q, doc_id = _setup([
        _answer("Abbot Elric", FOUNDER),                      # turn 1: no rewrite call
        ["Where was Abbot Elric born?"],                      # turn 2: rewrite
        _answer("Oakmere", BIRTH),                            # turn 2: agent
    ])
    r1 = client.post("/ask", json={"doc_id": doc_id, "question": "Who founded Brightwater Abbey?",
                                   "start_session": True}).json()
    sid = r1["session_id"]
    assert r1["turn"] == 1 and r1["answer"] == "Abbot Elric"
    assert r1["rewrite"] == {"question": "Who founded Brightwater Abbey?",
                             "standalone": "Who founded Brightwater Abbey?", "rewritten": False}
    r2 = client.post("/ask", json={"doc_id": doc_id, "question": "where was he born?", "session_id": sid}).json()
    assert r2["answer"] == "Oakmere" and r2["turn"] == 2 and r2["session_id"] == sid
    assert r2["rewrite"]["standalone"] == "Where was Abbot Elric born?" and r2["rewrite"]["rewritten"]
    # the rewriter saw the history; the agent saw only the standalone question
    rewrite_call, agent_llm = q.made[1].calls[0], q.made[2]
    assert "Q: Who founded Brightwater Abbey?\nA: Abbot Elric" in rewrite_call[1]["content"]
    assert agent_llm.calls[0][-1]["content"].endswith("Where was Abbot Elric born?")
    conv = client.get(f"/sessions/{sid}").json()
    assert conv["n_turns"] == 2
    assert [(t["question"], t["standalone"], t["answer"], t["citations"]) for t in conv["turns"]] == [
        ("Who founded Brightwater Abbey?", "Who founded Brightwater Abbey?", "Abbot Elric", [FOUNDER]),
        ("where was he born?", "Where was Abbot Elric born?", "Oakmere", [BIRTH]),
    ]
    assert conv["turns"][0]["doc_id"] == doc_id
    assert client.get("/health").json()["sessions"] == 1


def test_stateless_requests_are_unchanged():
    client, q, doc_id = _setup([_answer("Abbot Elric", FOUNDER)])
    out = client.post("/ask", json={"doc_id": doc_id, "question": "Who founded it?"}).json()
    assert "session_id" not in out and "rewrite" not in out and len(q.made) == 1


def test_session_validation_and_lifecycle():
    client, _, doc_id = _setup([])
    bad = client.post("/ask", json={"doc_id": doc_id, "question": "q", "session_id": "nope-nope-nope"})
    assert bad.status_code == 404 and "session" in bad.json()["detail"]
    both = client.post("/ask", json={"doc_id": doc_id, "question": "q", "session_id": "x" * 16, "start_session": True})
    assert both.status_code == 422
    assert client.get(f"/ask/stream?doc_id={doc_id}&question=q&session_id=missing-session").status_code == 404
    sid = client.post("/sessions").json()["session_id"]
    assert client.get(f"/sessions/{sid}").json() == {"session_id": sid, "n_turns": 0, "turns": []}
    assert client.delete(f"/sessions/{sid}").json() == {"deleted": sid}
    assert client.get(f"/sessions/{sid}").status_code == 404
    assert client.delete(f"/sessions/{sid}").status_code == 404


def test_failed_rewrite_falls_back_to_the_original_question():
    client, _, doc_id = _setup([
        _answer("Abbot Elric", FOUNDER),
        [],  # rewriter backend runs out of replies -> RuntimeError
        _answer("not found", BIRTH),
    ])
    sid = client.post("/ask", json={"doc_id": doc_id, "question": "Who founded the abbey?",
                                    "start_session": True}).json()["session_id"]
    out = client.post("/ask", json={"doc_id": doc_id, "question": "where was he born?", "session_id": sid}).json()
    assert out["rewrite"]["standalone"] == "where was he born?" and not out["rewrite"]["rewritten"]
    assert "ran out of responses" in out["rewrite"]["error"]


def test_custom_rewriter_cache_and_tracing():
    """A model-free rewriter costs no backend call; the cache keys on the standalone question."""
    tracer = Tracer()
    client, q, doc_id = _setup([_answer("Abbot Elric", FOUNDER), _answer("Oakmere", BIRTH)],
                               rewriter_factory=LexicalRewriter, cache=ResponseCache(), tracer=tracer)
    sid = client.post("/sessions").json()["session_id"]
    client.post("/ask", json={"doc_id": doc_id, "question": "Who founded the abbey?", "session_id": sid})
    out = client.post("/ask", json={"doc_id": doc_id, "question": "born where?", "session_id": sid}).json()
    assert out["rewrite"]["standalone"] == "born where? (follow-up to: Who founded the abbey?)"
    assert len(q.made) == 2 and out["cached"] is False
    # a new session asking that exact standalone question is a cache hit
    again = client.post("/ask", json={"doc_id": doc_id, "start_session": True,
                                      "question": "born where? (follow-up to: Who founded the abbey?)"}).json()
    assert again["cached"] is True and again["answer"] == "Oakmere" and again["turn"] == 1
    assert "server.rewrite" in {t.name for t in tracer.traces(50)}


def test_stream_emits_rewrite_then_steps_then_answer():
    client, _, doc_id = _setup([_answer("Abbot Elric", FOUNDER), ["Where was Abbot Elric born?"],
                                _answer("Oakmere", BIRTH)])
    first = _events(client.get(f"/ask/stream?doc_id={doc_id}&question=Who+founded+it%3F&start_session=true").text)
    sid = first[0][1]["session_id"]
    assert [e for e, _ in first] == ["start", "rewrite", "step", "answer"] and first[-1][1]["turn"] == 1
    events = _events(client.get(f"/ask/stream?doc_id={doc_id}&question=where+was+he+born%3F&session_id={sid}").text)
    assert [e for e, _ in events] == ["start", "rewrite", "step", "answer"]
    assert events[0][1]["session_id"] == sid
    assert events[1][1]["standalone"] == "Where was Abbot Elric born?"
    assert events[-1][1]["answer"] == "Oakmere" and events[-1][1]["turn"] == 2


def test_session_store_limits_are_respected():
    store = SessionStore(max_sessions=1)
    client, _, _ = _setup([], sessions=store)
    a = client.post("/sessions").json()["session_id"]
    client.post("/sessions")
    assert client.get(f"/sessions/{a}").status_code == 404 and len(store) == 1
