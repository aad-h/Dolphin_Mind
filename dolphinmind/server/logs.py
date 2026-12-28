"""Structured JSON logs and request ids for the HTTP service.

* :class:`JsonFormatter` renders each log record as one JSON object per line (``ts``,
  ``level``, ``logger``, ``msg`` plus any ``extra={"fields": {...}}`` and the current
  ``request_id``), ready for Loki / CloudWatch / ``jq``.
* :class:`AccessLogMiddleware` (plain ASGI, so streams pass through) gives every request an
  id - the caller's ``X-Request-ID`` if it looks sane, else a fresh one - echoes it in the
  response header and logs one ``request`` line when the response ends: method, path (never
  the query string, which may carry ``access_token``), status, duration, response bytes and
  client address.
* :func:`configure_json_logging` points the ``dolphinmind`` loggers at stderr in JSON.
"""

from __future__ import annotations

import contextvars
import datetime as _dt
import json
import logging
import re
import sys
import time
import uuid
from typing import Any, Callable, Dict, Optional, TextIO

from .security import ASGIApp, Message, Receive, Scope, Send

ACCESS_LOGGER = "dolphinmind.access"
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
request_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("dolphin_request_id", default=None)

_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime", "fields"}


class JsonFormatter(logging.Formatter):
    """One JSON object per record; ``extra={"fields": {...}}`` adds keys at the top level."""

    def format(self, record: logging.LogRecord) -> str:
        out: Dict[str, Any] = {
            "ts": _dt.datetime.fromtimestamp(record.created, _dt.timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = request_id_var.get()
        if rid is not None:
            out["request_id"] = rid
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            out.update(fields)
        for key, value in vars(record).items():  # plain extra={...} keys too
            if key not in _RESERVED and not key.startswith("_") and key not in out:
                out[key] = value
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure_json_logging(level: str = "INFO", stream: Optional[TextIO] = None) -> logging.Logger:
    """Send the ``dolphinmind`` loggers (service, access log, agent) to ``stream`` as JSON lines."""
    logger = logging.getLogger("dolphinmind")
    for h in list(logger.handlers):
        if getattr(h, "_dolphin_json", False):
            logger.removeHandler(h)
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler._dolphin_json = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return logger


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


class AccessLogMiddleware:
    """Assign request ids, echo ``X-Request-ID`` and log one structured line per request."""

    def __init__(self, app: ASGIApp, logger: Optional[logging.Logger] = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.app = app
        self.logger = logger if logger is not None else logging.getLogger(ACCESS_LOGGER)
        self.clock = clock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = next((v.decode("latin-1") for k, v in scope.get("headers") or [] if k == b"x-request-id"), "")
        rid = given if _REQUEST_ID_RE.match(given) else new_request_id()
        token = request_id_var.set(rid)
        start = self.clock()
        status, sent = 500, 0

        async def send_wrapper(message: Message) -> None:
            nonlocal status, sent
            if message["type"] == "http.response.start":
                status = int(message["status"])
                message["headers"] = list(message.get("headers") or []) + [(b"x-request-id", rid.encode())]
            elif message["type"] == "http.response.body":
                sent += len(message.get("body", b""))
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            client = scope.get("client")
            level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
            self.logger.log(level, "request", extra={"fields": {
                "request_id": rid, "method": scope.get("method"), "path": scope.get("path"),
                "status": status, "duration_ms": round((self.clock() - start) * 1000, 2),
                "bytes": sent, "client": client[0] if client else None}})
            request_id_var.reset(token)
