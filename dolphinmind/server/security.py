"""Service hardening: bearer-token auth, request size limits, rate limiting, concurrency cap.

:class:`HardeningMiddleware` is a plain ASGI middleware (so Server-Sent Event streams pass
through untouched) configured by :class:`Limits`. Every check is off unless its limit is set:

* **auth** - with ``token`` set, requests need ``Authorization: Bearer <token>``. ``GET
  /ask/stream`` also accepts ``?access_token=<token>`` because browsers' ``EventSource``
  cannot send headers. The token is read from ``DOLPHIN_SERVER_TOKEN`` by
  :meth:`Limits.from_env`; it is never accepted on the command line.
* **size** - request bodies longer than ``max_body_bytes`` get ``413`` (checked against
  ``Content-Length`` and, for chunked uploads, while reading).
* **rate** - a token bucket per client (``rate_per_minute`` sustained, ``burst`` at once)
  answers ``429`` with ``Retry-After`` when empty.
* **concurrency** - at most ``max_concurrent`` questions (``/ask``, ``/ask/stream``) run at
  once, a stream counting until it ends; the rest get ``503`` with ``Retry-After``.

``/`` (the web UI shell) and ``/health`` are exempt from auth and rate limiting so that
browsers can load the page and container health checks keep working.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, MutableMapping, Optional, Tuple
from urllib.parse import parse_qs

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

TOKEN_ENV = "DOLPHIN_SERVER_TOKEN"
PUBLIC_PATHS = frozenset({"/", "/health"})
ASK_PATHS = frozenset({"/ask", "/ask/stream"})
TOKEN_QUERY_PATHS = frozenset({"/ask/stream"})


@dataclass(frozen=True)
class Limits:
    """Hardening settings; ``None`` turns the corresponding check off."""

    token: Optional[str] = None
    max_body_bytes: Optional[int] = None
    rate_per_minute: Optional[float] = None
    burst: Optional[int] = None
    max_concurrent: Optional[int] = None
    trust_forwarded: bool = False
    max_clients: int = 10_000

    def __post_init__(self) -> None:
        if self.token is not None and not self.token.strip():
            raise ValueError("token must not be empty")
        for name in ("max_body_bytes", "burst", "max_concurrent"):
            v = getattr(self, name)
            if v is not None and v < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.rate_per_minute is not None and self.rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be > 0")
        if self.max_clients < 1:
            raise ValueError("max_clients must be >= 1")

    @classmethod
    def from_env(cls, env: Optional[MutableMapping[str, str]] = None, **kw: Any) -> "Limits":
        """``Limits(**kw)`` with ``token`` taken from ``DOLPHIN_SERVER_TOKEN`` (unset or blank: no auth)."""
        token = (env if env is not None else os.environ).get(TOKEN_ENV, "").strip() or None
        return cls(token=token, **kw)

    @property
    def active(self) -> bool:
        return any(v is not None for v in (self.token, self.max_body_bytes, self.rate_per_minute,
                                           self.max_concurrent))


class RateLimiter:
    """Token buckets keyed by client: ``rate_per_minute`` refill, ``burst`` capacity, LRU-bounded."""

    def __init__(self, rate_per_minute: float, burst: Optional[int] = None, max_clients: int = 10_000,
                 clock: Callable[[], float] = time.monotonic):
        self.rate = rate_per_minute / 60.0
        self.capacity = float(burst if burst is not None else max(1, math.ceil(rate_per_minute)))
        self.max_clients = max_clients
        self.clock = clock
        self._buckets: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()

    def acquire(self, client: str) -> float:
        """Spend one token for ``client``: 0.0 if allowed, else seconds until a token is available."""
        now = self.clock()
        tokens, last = self._buckets.pop(client, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        wait = 0.0
        if tokens >= 1.0:
            tokens -= 1.0
        else:
            wait = (1.0 - tokens) / self.rate
        self._buckets[client] = (tokens, now)
        while len(self._buckets) > self.max_clients:
            self._buckets.popitem(last=False)
        return wait

    def __len__(self) -> int:
        return len(self._buckets)


class _BodyTooLarge(Exception):
    pass


def client_key(scope: Scope, trust_forwarded: bool = False) -> str:
    """The client a request is counted against: its IP, or the first ``X-Forwarded-For`` hop."""
    if trust_forwarded:
        for name, value in scope.get("headers") or []:
            if name == b"x-forwarded-for":
                first = value.decode("latin-1").split(",")[0].strip()
                if first:
                    return first
    client = scope.get("client")
    return str(client[0]) if client else "unknown"


def _header(scope: Scope, name: bytes) -> Optional[str]:
    for k, v in scope.get("headers") or []:
        if k == name:
            return v.decode("latin-1")
    return None


async def send_json_error(send: Send, status: int, detail: str,
                          headers: Optional[List[Tuple[bytes, bytes]]] = None) -> None:
    """Send a FastAPI-style ``{"detail": ...}`` error response."""
    body = json.dumps({"detail": detail}).encode()
    hdrs = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": hdrs + (headers or [])})
    await send({"type": "http.response.body", "body": body})


class Guard:
    """Shared hardening state: the :class:`Limits`, the rate limiter and the in-flight count."""

    def __init__(self, limits: Limits, clock: Callable[[], float] = time.monotonic):
        self.limits = limits
        self.limiter = (RateLimiter(limits.rate_per_minute, limits.burst, limits.max_clients, clock)
                        if limits.rate_per_minute is not None else None)
        self.in_flight = 0
        self.rejected: Dict[int, int] = {}

    def reject(self, status: int) -> None:
        self.rejected[status] = self.rejected.get(status, 0) + 1

    def stats(self) -> Dict[str, Any]:
        """Settings and live counters for ``/health`` (never includes the token)."""
        lim = self.limits
        return {"auth": lim.token is not None, "max_body_bytes": lim.max_body_bytes,
                "rate_per_minute": lim.rate_per_minute, "max_concurrent": lim.max_concurrent,
                "in_flight": self.in_flight, "rejected": {str(k): v for k, v in sorted(self.rejected.items())}}

    def authorized(self, scope: Scope) -> bool:
        token = self.limits.token
        if token is None:
            return True
        given: Optional[str] = None
        auth = _header(scope, b"authorization")
        if auth is not None and auth[:7].lower() == "bearer ":
            given = auth[7:].strip()
        elif scope.get("method") == "GET" and scope.get("path") in TOKEN_QUERY_PATHS:
            query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
            given = (query.get("access_token") or [None])[0]
        return given is not None and hmac.compare_digest(given.encode(), token.encode())


class HardeningMiddleware:
    """ASGI middleware enforcing a :class:`Guard`'s :class:`Limits` (see the module docstring)."""

    def __init__(self, app: ASGIApp, guard: Guard):
        self.app = app
        self.guard = guard

    async def _reject(self, send: Send, status: int, detail: str,
                      headers: Optional[List[Tuple[bytes, bytes]]] = None) -> None:
        self.guard.reject(status)
        await send_json_error(send, status, detail, headers)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        g, limits = self.guard, self.guard.limits
        path = scope.get("path", "")
        public = path in PUBLIC_PATHS
        if not public and not g.authorized(scope):
            await self._reject(send, 401, "missing or invalid bearer token",
                                  [(b"www-authenticate", b"Bearer")])
            return
        if not public and g.limiter is not None:
            wait = g.limiter.acquire(client_key(scope, limits.trust_forwarded))
            if wait > 0:
                await self._reject(send, 429, "rate limit exceeded; slow down",
                                      [(b"retry-after", str(max(1, math.ceil(wait))).encode())])
                return
        if limits.max_body_bytes is not None:
            try:
                receive = await self._buffer_body(scope, receive, limits.max_body_bytes)
            except _BodyTooLarge:
                await self._reject(send, 413, f"request body larger than {limits.max_body_bytes} bytes")
                return
        counted = limits.max_concurrent is not None and path in ASK_PATHS
        if counted:
            if g.in_flight >= (limits.max_concurrent or 0):
                await self._reject(send, 503, "too many questions in progress; retry shortly",
                                      [(b"retry-after", b"1")])
                return
            g.in_flight += 1
        try:
            await self.app(scope, receive, send)
        finally:
            if counted:
                g.in_flight -= 1

    @staticmethod
    async def _buffer_body(scope: Scope, receive: Receive, limit: int) -> Receive:
        """Read the whole body (refusing more than ``limit`` bytes) and return a replaying ``receive``."""
        declared = _header(scope, b"content-length")
        if declared is not None and declared.strip().isdigit() and int(declared) > limit:
            raise _BodyTooLarge
        if scope.get("method") in ("GET", "HEAD", "OPTIONS", "DELETE") and declared is None:
            return receive
        chunks: List[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":  # client went away; let the app see it
                pending: List[Message] = [message]
                break
            body = message.get("body", b"")
            size += len(body)
            if size > limit:
                raise _BodyTooLarge
            chunks.append(body)
            if not message.get("more_body", False):
                pending = []
                break
        replay: List[Message] = [{"type": "http.request", "body": b"".join(chunks), "more_body": False}] + pending

        async def replaying() -> Message:
            if replay:
                return replay.pop(0)
            return await receive()

        return replaying

