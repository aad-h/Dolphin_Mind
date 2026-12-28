"""Structured JSON logs, request ids and the service's hardening flags (offline)."""

import io
import json
import logging

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dolphinmind.agent import ScriptedLLM  # noqa: E402
from dolphinmind.server import create_app  # noqa: E402
from dolphinmind.server.__main__ import build_limits, build_parser  # noqa: E402
from dolphinmind.server.logs import JsonFormatter, configure_json_logging, request_id_var  # noqa: E402
from dolphinmind.server.security import Limits  # noqa: E402

TEXT = "The vault code is 4417. " * 40
ANSWER = json.dumps({"thought": "known", "answer": "4417", "citations": [0]})


@pytest.fixture
def json_log():
    buf = io.StringIO()
    logger = configure_json_logging("INFO", stream=buf)
    yield lambda: [json.loads(line) for line in buf.getvalue().splitlines()]
    for h in list(logger.handlers):
        logger.removeHandler(h)
    logger.propagate = True
    logger.setLevel(logging.NOTSET)


def test_json_formatter_fields_extra_and_request_id():
    rec = logging.LogRecord("dolphinmind.x", logging.WARNING, __file__, 1, "hello %s", ("world",), None)
    rec.fields = {"doc_id": "abc"}
    rec.plain = 3
    token = request_id_var.set("rid-1")
    try:
        out = json.loads(JsonFormatter().format(rec))
    finally:
        request_id_var.reset(token)
    assert out["msg"] == "hello world" and out["level"] == "warning" and out["logger"] == "dolphinmind.x"
    assert out["doc_id"] == "abc" and out["plain"] == 3 and out["request_id"] == "rid-1"
    assert out["ts"].endswith("+00:00")


def test_access_log_request_ids_and_answer_record(json_log):
    client = TestClient(create_app(llm_factory=lambda: ScriptedLLM([ANSWER]), access_log=True))
    r = client.post("/docs", json={"text": TEXT}, headers={"X-Request-ID": "client-42"})
    assert r.headers["x-request-id"] == "client-42"
    doc_id = r.json()["doc_id"]
    r = client.post("/ask", json={"doc_id": doc_id, "question": "code?"},
                    headers={"X-Request-ID": "bad id with spaces"})
    rid = r.headers["x-request-id"]
    assert rid != "bad id with spaces" and len(rid) == 16
    records = json_log()
    access = [x for x in records if x["logger"] == "dolphinmind.access"]
    assert [(a["method"], a["path"], a["status"]) for a in access] == [("POST", "/docs", 200), ("POST", "/ask", 200)]
    assert access[0]["request_id"] == "client-42" and access[0]["bytes"] > 0 and access[0]["duration_ms"] >= 0
    answered = next(x for x in records if x["msg"] == "answered")
    assert answered["request_id"] == rid and answered["doc_id"] == doc_id and answered["cached"] is False


def test_access_log_covers_rejections_and_streams_without_leaking_token(json_log):
    client = TestClient(create_app(llm_factory=lambda: ScriptedLLM([ANSWER]), access_log=True,
                                   limits=Limits(token="tok")))
    assert client.post("/docs", json={"text": TEXT}).status_code == 401
    doc_id = client.post("/docs", json={"text": TEXT}, headers={"Authorization": "Bearer tok"}).json()["doc_id"]
    r = client.get("/ask/stream", params={"doc_id": doc_id, "question": "code?", "access_token": "tok"})
    assert r.status_code == 200 and r.headers["x-request-id"]
    records = json_log()
    access = [x for x in records if x["logger"] == "dolphinmind.access"]
    assert access[0]["status"] == 401 and access[0]["level"] == "warning"
    assert access[-1]["path"] == "/ask/stream" and access[-1]["status"] == 200
    answered = next(x for x in records if x["msg"] == "answered")
    assert answered["request_id"] == access[-1]["request_id"]  # carried into the stream worker thread
    assert "tok" not in json.dumps([x for x in records if x["logger"] == "dolphinmind.access"])


def test_backend_error_logged(json_log):
    client = TestClient(create_app(llm_factory=lambda: ScriptedLLM([]), access_log=True))
    r = client.post("/ask", json={"text": TEXT, "question": "code?"})
    assert r.status_code == 502
    records = json_log()
    assert any(x["msg"] == "backend error" and "ran out" in x["error"] for x in records)
    assert any(x.get("status") == 502 and x["level"] == "error" for x in records)


def test_cli_hardening_flags_build_limits():
    args = build_parser().parse_args([])
    lim = build_limits(args, env={})
    assert lim.token is None and lim.max_body_bytes == 32 * 1024 * 1024
    assert lim.max_concurrent == 8 and lim.rate_per_minute is None
    args = build_parser().parse_args(["--max-body-mb", "0", "--rate-limit", "120", "--rate-burst", "10",
                                      "--max-concurrent", "0", "--trust-forwarded", "--json-logs"])
    lim = build_limits(args, env={"DOLPHIN_SERVER_TOKEN": "abc"})
    assert lim.token == "abc" and lim.max_body_bytes is None and lim.max_concurrent is None
    assert lim.rate_per_minute == 120 and lim.burst == 10 and lim.trust_forwarded and args.json_logs


def test_cli_rejects_negative_limits(capsys):
    from dolphinmind.server.__main__ import main

    with pytest.raises(SystemExit):
        main(["--rate-limit", "-1"])
    assert "--rate-limit must be >= 0" in capsys.readouterr().err


def test_cli_wires_limits_and_json_logs_into_uvicorn(monkeypatch):
    import uvicorn

    from dolphinmind.server import __main__ as srv

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    monkeypatch.setenv("DOLPHIN_SERVER_TOKEN", "abc")
    try:
        srv.main(["--json-logs", "--max-concurrent", "2", "--log-level", "warning"])
    finally:
        logger = logging.getLogger("dolphinmind")
        for h in list(logger.handlers):
            logger.removeHandler(h)
        logger.propagate = True
        logger.setLevel(logging.NOTSET)
    assert seen["log_config"] is None and seen["access_log"] is False and seen["log_level"] == "warning"
    guard = seen["app"].state.guard
    assert guard.limits.token == "abc" and guard.limits.max_concurrent == 2
    client = TestClient(seen["app"])
    assert client.post("/sessions").status_code == 401
    assert client.get("/health").json()["limits"]["auth"] is True
