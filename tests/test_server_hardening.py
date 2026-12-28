"""Service hardening tests: auth, body size, rate limiting and concurrency cap (offline)."""

import json
import threading
from typing import List

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dolphinmind.agent import ScriptedLLM  # noqa: E402
from dolphinmind.server import create_app  # noqa: E402
from dolphinmind.server.security import Limits, RateLimiter, client_key  # noqa: E402

TEXT = "The vault code is 4417. " * 40
ANSWER = [json.dumps({"thought": "known", "answer": "4417", "citations": [0]})]
TOKEN = "s3cret-token"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _client(limits: Limits, replies: List[str] = ANSWER, clock=None, factory=None) -> TestClient:
    factory = factory or (lambda: ScriptedLLM(list(replies)))
    return TestClient(create_app(llm_factory=factory, limits=limits, clock=clock))


def _upload(client: TestClient, **headers) -> str:
    r = client.post("/docs", json={"text": TEXT}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["doc_id"]


# ---------------------------------------------------------------- Limits / RateLimiter


def test_limits_validation_and_env():
    assert not Limits().active
    assert Limits(max_concurrent=2).active
    for bad in ({"token": "  "}, {"max_body_bytes": 0}, {"burst": 0}, {"max_concurrent": 0},
                {"rate_per_minute": 0}, {"max_clients": 0}):
        with pytest.raises(ValueError):
            Limits(**bad)
    assert Limits.from_env({"DOLPHIN_SERVER_TOKEN": " abc "}).token == "abc"
    assert Limits.from_env({"DOLPHIN_SERVER_TOKEN": ""}).token is None
    assert Limits.from_env({}, max_concurrent=3).max_concurrent == 3


def test_rate_limiter_refills_and_bounds_clients():
    clock = Clock()
    rl = RateLimiter(60, burst=2, max_clients=2, clock=clock)  # one token per second, two at once
    assert rl.acquire("a") == 0 and rl.acquire("a") == 0
    assert rl.acquire("a") == pytest.approx(1.0)
    assert rl.acquire("b") == 0  # separate bucket
    clock.t += 0.5
    assert rl.acquire("a") == pytest.approx(0.5)
    clock.t += 1.0
    assert rl.acquire("a") == 0
    rl.acquire("c")
    assert len(rl) == 2  # least recently seen client ("b") evicted


def test_client_key_uses_forwarded_header_only_when_trusted():
    scope = {"client": ("10.0.0.1", 5000), "headers": [(b"x-forwarded-for", b"1.2.3.4, 10.0.0.1")]}
    assert client_key(scope) == "10.0.0.1"
    assert client_key(scope, trust_forwarded=True) == "1.2.3.4"
    assert client_key({"headers": []}) == "unknown"


# ---------------------------------------------------------------- auth


def test_bearer_token_required_except_public_paths():
    client = _client(Limits(token=TOKEN))
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    r = client.post("/docs", json={"text": TEXT})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert client.post("/docs", json={"text": TEXT}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    doc_id = _upload(client, Authorization=f"Bearer {TOKEN}")
    r = client.post("/ask", json={"doc_id": doc_id, "question": "code?"}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200 and r.json()["answer"] == "4417"
    assert client.get("/health").json()["limits"]["rejected"] == {"401": 2}
    assert TOKEN not in client.get("/health").text


def test_stream_accepts_access_token_query_but_post_does_not():
    client = _client(Limits(token=TOKEN))
    doc_id = _upload(client, Authorization=f"Bearer {TOKEN}")
    assert client.get("/ask/stream", params={"doc_id": doc_id, "question": "code?"}).status_code == 401
    r = client.get("/ask/stream", params={"doc_id": doc_id, "question": "code?", "access_token": TOKEN})
    assert r.status_code == 200 and "event: answer" in r.text
    r = client.post(f"/ask?access_token={TOKEN}", json={"doc_id": doc_id, "question": "code?"})
    assert r.status_code == 401


# ---------------------------------------------------------------- body size


def test_body_size_limit_by_content_length_and_chunked():
    client = _client(Limits(max_body_bytes=2_000))
    _upload(client)  # small body is fine
    r = client.post("/docs", json={"text": "word " * 1_000})
    assert r.status_code == 413 and "2000 bytes" in r.json()["detail"]

    def chunks():  # no Content-Length: counted while reading
        yield b'{"text": "'
        for _ in range(100):
            yield b"word " * 10
        yield b'"}'

    r = client.post("/docs", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413

    def small():
        yield b'{"text": "'
        yield TEXT[:500].encode()
        yield b'"}'

    r = client.post("/docs", content=small(), headers={"content-type": "application/json"})
    assert r.status_code == 200, r.text  # buffered body replayed to the app intact


# ---------------------------------------------------------------- rate limit


def test_rate_limit_per_client_with_retry_after():
    clock = Clock()
    client = _client(Limits(rate_per_minute=30, burst=2, trust_forwarded=True), clock=clock)
    a, b = {"X-Forwarded-For": "1.1.1.1"}, {"X-Forwarded-For": "2.2.2.2"}
    assert client.get("/sessions/nope", headers=a).status_code == 404
    assert client.get("/sessions/nope", headers=a).status_code == 404
    r = client.get("/sessions/nope", headers=a)
    assert r.status_code == 429 and r.headers["retry-after"] == "2"
    assert client.get("/sessions/nope", headers=b).status_code == 404  # other client unaffected
    assert client.get("/health", headers=a).status_code == 200  # health never limited
    clock.t += 2.0
    assert client.get("/sessions/nope", headers=a).status_code == 404


# ---------------------------------------------------------------- concurrency cap


class BlockingLLM:
    """Waits on an event before answering, so a question can be held in flight."""

    def __init__(self, started: threading.Event, release: threading.Event):
        self.started, self.release = started, release

    def chat(self, messages) -> str:
        self.started.set()
        assert self.release.wait(10)
        return ANSWER[0]


def test_concurrency_cap_rejects_extra_questions_with_503():
    started, release = threading.Event(), threading.Event()
    calls = []

    def factory():
        calls.append(1)
        return BlockingLLM(started, release) if len(calls) == 1 else ScriptedLLM(list(ANSWER))

    client = _client(Limits(max_concurrent=1), factory=factory)
    doc_id = _upload(client)
    first: dict = {}
    t = threading.Thread(target=lambda: first.update(
        r=client.post("/ask", json={"doc_id": doc_id, "question": "code?"})))
    t.start()
    try:
        assert started.wait(10)
        r = client.post("/ask", json={"doc_id": doc_id, "question": "again?"})
        assert r.status_code == 503 and r.headers["retry-after"] == "1"
        assert client.get(f"/docs/{doc_id}").status_code == 200  # other endpoints unaffected
        assert client.get("/health").json()["limits"]["in_flight"] == 1
    finally:
        release.set()
        t.join(10)
    assert first["r"].status_code == 200
    assert client.get("/health").json()["limits"]["in_flight"] == 0
    assert client.post("/ask", json={"doc_id": doc_id, "question": "third?"}).status_code == 200


def test_no_limits_means_no_middleware_and_no_health_section():
    client = TestClient(create_app(llm_factory=lambda: ScriptedLLM(list(ANSWER))))
    assert "limits" not in client.get("/health").json()
