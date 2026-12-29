"""``python -m dolphinmind.server [--port P] [--semantic] [--index-dir DIR] [--trace] [--otel] ...``: serve the API.

Hardening flags: ``--max-body-mb``, ``--rate-limit``/``--rate-burst``, ``--max-concurrent``,
``--trust-forwarded``; the bearer token comes only from ``DOLPHIN_SERVER_TOKEN``.
``--json-logs`` switches to one JSON object per log line with request ids.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, List, Mapping, Optional

from ..scripts import prog


def otel_exporter() -> Any:
    """An :class:`OpenTelemetryExporter` over a configured SDK ``TracerProvider``.

    Spans go to an OTLP collector when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set (needs
    ``opentelemetry-exporter-otlp``), otherwise to the console.
    """
    import os

    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    from ..agent.tracing import OpenTelemetryExporter

    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        span_exporter: Any = OTLPSpanExporter()
    else:
        span_exporter = ConsoleSpanExporter()
    service = os.environ.get("OTEL_SERVICE_NAME", "dolphinagent")
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    provider.add_span_processor(BatchSpanProcessor(span_exporter))
    trace.set_tracer_provider(provider)
    return OpenTelemetryExporter(provider.get_tracer("dolphinmind"))


MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_store(args: argparse.Namespace) -> Any:
    """The :class:`DocStore` the command line asks for (semantic index and on-disk index optional)."""
    from ..index_store import IndexStore
    from .store import DocStore

    def embedder():
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(MODEL, device="cpu")

    index = IndexStore(args.index_dir) if args.index_dir else None
    return DocStore(max_docs=args.max_docs, embedder_factory=embedder if args.semantic else None,
                    index=index, embedder_id=MODEL)


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def build_limits(args: argparse.Namespace, env: Optional[Mapping[str, str]] = None) -> Any:
    """The :class:`Limits` the command line asks for, token from ``DOLPHIN_SERVER_TOKEN``."""
    from .security import Limits

    return Limits.from_env(
        dict(env if env is not None else os.environ),
        max_body_bytes=int(args.max_body_mb * 1024 * 1024) if args.max_body_mb else None,
        rate_per_minute=args.rate_limit or None,
        burst=args.rate_burst or None,
        max_concurrent=args.max_concurrent or None,
        trust_forwarded=args.trust_forwarded,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog("python -m dolphinmind.server"),
                                description="Serve the DolphinAgent HTTP API (key from DOLPHIN_API_KEY).")
    p.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    p.add_argument("--max-docs", type=int, default=32, help="documents kept in the in-memory cache")
    p.add_argument("--semantic", action="store_true",
                   help="search_doc matches meaning as well as keywords (hybrid; loads sentence-transformers "
                        "all-MiniLM-L6-v2). Default: BM25 keyword search, no download")
    p.add_argument("--index-dir", default=os.environ.get("DOLPHIN_INDEX_DIR") or None, metavar="DIR",
                   help="persist uploads and chunk embeddings here so doc_ids survive restarts "
                        "(default: DOLPHIN_INDEX_DIR; in memory only when unset)")
    p.add_argument("--cache-size", type=int, default=256,
                   help="answers kept in the response cache (0 disables it; default: 256)")
    p.add_argument("--cache-ttl", type=float, default=None, help="seconds before a cached answer expires")
    p.add_argument("--max-sessions", type=int, default=1024,
                   help="conversations kept in memory for follow-up questions (default: 1024)")
    p.add_argument("--session-ttl", type=float, default=3600.0,
                   help="seconds of inactivity before a conversation is forgotten (default: 3600)")
    p.add_argument("--trace", action="store_true", help="record per-question traces (GET /traces)")
    p.add_argument("--otel", action="store_true",
                   help="also export traces to OpenTelemetry (OTLP if OTEL_EXPORTER_OTLP_ENDPOINT is set, "
                        "else console); implies --trace")
    h = p.add_argument_group("hardening (bearer token: set DOLPHIN_SERVER_TOKEN)")
    h.add_argument("--max-body-mb", type=float, default=32.0,
                   help="largest request body in MiB, 413 beyond it (0 disables; default: 32)")
    h.add_argument("--rate-limit", type=float, default=0.0, metavar="PER_MIN",
                   help="requests per minute per client, 429 beyond it (default: 0 = off)")
    h.add_argument("--rate-burst", type=int, default=0,
                   help="requests a client may make at once before --rate-limit applies (default: the rate)")
    h.add_argument("--max-concurrent", type=int, default=8,
                   help="questions answered at once, 503 beyond it (0 disables; default: 8)")
    h.add_argument("--trust-forwarded", action="store_true",
                   help="rate-limit by the first X-Forwarded-For address (only behind a trusted proxy)")
    lg = p.add_argument_group("logging")
    lg.add_argument("--json-logs", action="store_true",
                    help="structured JSON log lines with request ids instead of uvicorn's text logs")
    lg.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    return p


def main(argv: Optional[List[str]] = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    if args.cache_size < 0:
        p.error("--cache-size must be >= 0")
    if args.cache_ttl is not None and args.cache_ttl <= 0:
        p.error("--cache-ttl must be > 0")
    if args.max_sessions < 1:
        p.error("--max-sessions must be >= 1")
    if args.session_ttl <= 0:
        p.error("--session-ttl must be > 0")
    for flag in ("max_body_mb", "rate_limit", "rate_burst", "max_concurrent"):
        if getattr(args, flag) < 0:
            p.error(f"--{flag.replace('_', '-')} must be >= 0")
    try:
        limits = build_limits(args)
    except ValueError as e:
        p.error(str(e))

    import uvicorn

    from ..agent.conversation import SessionStore
    from ..agent.tracing import Tracer
    from .app import create_app
    from .cache import ResponseCache

    store = build_store(args)
    cache = ResponseCache(args.cache_size, ttl=args.cache_ttl) if args.cache_size else None
    tracer = Tracer(exporters=[otel_exporter()] if args.otel else None) if (args.trace or args.otel) else None
    sessions = SessionStore(max_sessions=args.max_sessions, ttl=args.session_ttl)
    log_kw: dict = {}
    if args.json_logs:
        from .logs import configure_json_logging

        configure_json_logging(args.log_level)
        log_kw = {"log_config": None, "access_log": False}  # our access log replaces uvicorn's
    if limits.token is None and args.host not in LOOPBACK:
        import logging

        logging.getLogger("dolphinmind.server").warning(
            "serving on %s without auth; set DOLPHIN_SERVER_TOKEN to require a bearer token", args.host)
    app = create_app(store=store, cache=cache, tracer=tracer, sessions=sessions, limits=limits,
                     access_log=args.json_logs)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, **log_kw)


if __name__ == "__main__":
    main()
