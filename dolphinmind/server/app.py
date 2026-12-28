"""FastAPI service for DolphinAgent: upload a document, ask questions, stream agent steps.

Endpoints
  GET  /                            single-page web UI (static HTML/JS, no build step)
  GET  /health                      liveness + number of cached documents
  POST /docs                        upload text (optional ``name``, ``format`` markdown/html) or a
                                    base64 PDF -> ``doc_id`` (content-addressed; in memory, on disk with --index-dir)
  GET  /docs/{doc_id}               chunk count and chunking parameters (corpora: member documents)
  GET  /docs/{doc_id}/chunks/{i}    one chunk's text (for highlighting citations)
  POST /ask                         run the ReAct agent, return answer + citations + steps; with
                                    ``doc_ids`` it searches several uploaded documents as one corpus
  GET  /ask/stream                  same, as Server-Sent Events: ``start``, ``rewrite`` (in a
                                    session), one ``step`` event per tool call, then ``answer``
                                    (or ``error``)
  POST /sessions                    start a conversation -> ``session_id``
  GET  /sessions/{session_id}       the conversation's turns (question, standalone rewrite, answer)
  DELETE /sessions/{session_id}     forget a conversation
  GET  /traces                      recent traces (span trees) when tracing is on
  GET  /traces/{trace_id}           one trace

With a :class:`~dolphinmind.server.cache.ResponseCache`, repeated questions about the same
document (case/whitespace-insensitive, same ``max_steps``) are answered from memory with
``"cached": true``. With a :class:`~dolphinmind.agent.tracing.Tracer`, every question is a
``server.ask`` trace wrapping the agent's ``agent.run`` / ``llm.chat`` / ``tool.*`` spans and
the response carries its ``trace_id``.

Conversations: ``/ask`` and ``/ask/stream`` take a ``session_id`` (from ``POST /sessions`` or
``start_session``). Follow-ups are rewritten into standalone questions from the session's
earlier turns before the agent runs (one extra model call, none for the first question); the
response carries ``session_id``, ``turn`` and ``rewrite`` ({question, standalone, rewritten}).
The agent and the cache only ever see the standalone question.

The chat backend comes from ``llm_factory``, called once per question so that stateful
backends (``ScriptedLLM``) and per-query token usage stay isolated. The default builds an
``OpenAICompatLLM`` from the ``DOLPHIN_*`` environment variables; no key is ever accepted
over HTTP.
"""

from __future__ import annotations

import base64
import binascii
import contextvars
import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, List, Literal, Optional, Union

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from ..agent.cli import result_to_dict, step_to_dict
from ..agent.conversation import LLMRewriter, Rewrite, Rewriter, SessionStore, Turn
from ..agent.llm import LLM, LLMError, OpenAICompatLLM
from ..agent.react import AgentResult, ReActAgent, Step
from ..agent.tools import Toolbox, chunk_location
from ..agent.tracing import Tracer, maybe_span
from .cache import ResponseCache, response_key
from .logs import AccessLogMiddleware
from .security import Guard, HardeningMiddleware, Limits
from .store import DocStore, StoredDoc

MAX_STEPS_LIMIT = 20
MAX_CORPUS_DOCS = 32
STATIC_DIR = Path(__file__).parent / "static"
log = logging.getLogger("dolphinmind.server")


class DocIn(BaseModel):
    text: Optional[str] = Field(None, description="UTF-8 document text (plain, Markdown or HTML)")
    pdf_base64: Optional[str] = Field(None, description="a PDF file, base64-encoded (needs pypdf on the server)")
    format: Literal["text", "markdown", "html", "pdf"] = Field(
        "text", description="loader: markdown / html split at headings, pdf by page; citations name them")
    name: Optional[str] = Field(None, max_length=200, description="display name, used in corpus citations")
    chunk_size: int = Field(256, ge=16, le=4096, description="words per chunk")
    overlap: int = Field(64, ge=0, description="overlapping words between chunks")

    @model_validator(mode="after")
    def _check(self) -> "DocIn":
        if (self.text is None) == (self.pdf_base64 is None):
            raise ValueError("give exactly one of text or pdf_base64")
        if self.pdf_base64 is not None:
            if self.format not in ("text", "pdf"):
                raise ValueError("pdf_base64 is always read as pdf")
            self.format = "pdf"
        elif self.format == "pdf":
            raise ValueError("send PDFs as pdf_base64")
        elif not (self.text or "").strip():
            raise ValueError("text is empty")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


class AskIn(BaseModel):
    question: str = Field(min_length=1)
    doc_id: Optional[str] = Field(None, description="id from POST /docs")
    doc_ids: Optional[List[str]] = Field(None, min_length=1, max_length=MAX_CORPUS_DOCS,
                                         description="several ids from POST /docs, searched as one corpus")
    text: Optional[str] = Field(None, description="inline document (uploaded and cached on the fly)")
    max_steps: int = Field(6, ge=1, le=MAX_STEPS_LIMIT)
    session_id: Optional[str] = Field(None, max_length=64,
                                      description="continue a conversation: follow-ups are rewritten from its history")
    start_session: bool = Field(False, description="start a new conversation with this question")

    @model_validator(mode="after")
    def _one_source(self) -> "AskIn":
        if sum(x is not None for x in (self.doc_id, self.doc_ids, self.text)) != 1:
            raise ValueError("give exactly one of doc_id, doc_ids or text")
        if self.start_session and self.session_id is not None:
            raise ValueError("give session_id or start_session, not both")
        return self


def _default_llm_factory() -> LLM:
    return OpenAICompatLLM()


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(
    llm_factory: Callable[[], LLM] = _default_llm_factory,
    store: Optional[DocStore] = None,
    max_doc_chars: int = 5_000_000,
    cache: Optional[ResponseCache] = None,
    tracer: Optional[Tracer] = None,
    sessions: Optional[SessionStore] = None,
    rewriter_factory: Optional[Callable[[], Rewriter]] = None,
    limits: Optional[Limits] = None,
    clock: Optional[Callable[[], float]] = None,
    access_log: bool = False,
) -> FastAPI:
    """Build the service. Pass a ``ScriptedLLM`` factory (and a ``DocStore``) in tests.

    ``cache`` enables answer caching and ``tracer`` enables per-question traces; both are
    off by default. ``sessions`` holds conversations (a default in-memory store if omitted);
    ``rewriter_factory`` builds the follow-up rewriter for each question that has history
    (default: an :class:`LLMRewriter` over a fresh ``llm_factory()`` backend).
    ``limits`` turns on hardening (bearer token, body size, per-client rate limit,
    concurrency cap; see :mod:`dolphinmind.server.security`); ``clock`` drives its rate
    limiter in tests. ``access_log`` adds request ids (``X-Request-ID``) and one
    ``dolphinmind.access`` log record per request (see :mod:`dolphinmind.server.logs`).
    """
    app = FastAPI(title="DolphinAgent", version="0.1.0",
                  description="Tool-using research agent over long documents.")
    docs = store if store is not None else DocStore()
    app.state.store = docs
    app.state.cache = cache
    app.state.tracer = tracer
    convs = sessions if sessions is not None else SessionStore()
    app.state.sessions = convs
    guard = Guard(limits, clock or time.monotonic) if limits is not None else None
    app.state.guard = guard
    if guard is not None and limits is not None and limits.active:
        app.add_middleware(HardeningMiddleware, guard=guard)
    if access_log:  # added last = outermost, so rejected requests are logged too
        app.add_middleware(AccessLogMiddleware)

    def add_doc(text: Union[str, bytes], chunk_size: int = 256, overlap: int = 64, name: Optional[str] = None,
                fmt: str = "text") -> StoredDoc:
        if len(text) > max_doc_chars:
            raise HTTPException(413, f"document longer than {max_doc_chars} "
                                     + ("bytes" if isinstance(text, bytes) else "characters"))
        try:
            return docs.add(text, chunk_size, overlap, name=name, fmt=fmt)
        except ImportError as e:  # pypdf not installed on the server
            raise HTTPException(501, str(e)) from e
        except ValueError as e:  # unreadable PDF, no text after loading
            raise HTTPException(422, str(e)) from e

    def get_corpus(doc_ids: List[str]) -> StoredDoc:
        """One cached document as itself, several as a corpus (404 unknown id, 422 bad combination)."""
        if len(doc_ids) == 1:
            return get_doc(doc_ids[0])
        try:
            return docs.combine(doc_ids)
        except KeyError as e:
            raise HTTPException(404, f"unknown doc_id {e.args[0]!r}; upload it with POST /docs") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    def get_doc(doc_id: str) -> StoredDoc:
        stored = docs.get(doc_id)
        if stored is None:
            raise HTTPException(404, f"unknown doc_id {doc_id!r}; upload it with POST /docs")
        return stored

    def open_session(session_id: Optional[str], start: bool) -> Optional[str]:
        """The conversation to use (new one if ``start``); 404 for an unknown or expired id."""
        if start:
            return convs.create().session_id
        if session_id is not None and convs.get(session_id) is None:
            raise HTTPException(404, f"unknown or expired session_id {session_id!r}; start a new one")
        return session_id

    def rewrite(session_id: Optional[str], question: str) -> Rewrite:
        """The standalone form of ``question`` given the session's history (never raises)."""
        history = convs.history(session_id) if session_id is not None else None
        if not history:
            return Rewrite(question.strip(), question.strip())
        with maybe_span(tracer, "server.rewrite", session_id=session_id, question=question) as span:
            llm: Optional[LLM] = None
            try:
                if rewriter_factory is not None:
                    rewriter: Rewriter = rewriter_factory()
                else:
                    llm = llm_factory()
                    rewriter = LLMRewriter(llm)
                rw = rewriter.rewrite(question, history)
            except Exception as e:  # noqa: BLE001 - a broken rewriter must not fail the question
                rw = Rewrite(question.strip(), question.strip(), error=f"{type(e).__name__}: {e}")
            finally:
                close = getattr(llm, "close", None)
                if callable(close):
                    close()
            if span is not None:
                span.set(standalone=rw.standalone, rewritten=rw.rewritten)
        return rw

    def converse(stored: StoredDoc, question: str, max_steps: int, session_id: Optional[str],
                 on_step: Optional[Callable[[dict], None]] = None,
                 on_rewrite: Optional[Callable[[dict], None]] = None) -> dict:
        """Rewrite a follow-up, answer the standalone question and record the turn."""
        if session_id is None:
            return run_agent(stored, question, max_steps, on_step)
        rw = rewrite(session_id, question)
        if on_rewrite is not None:
            on_rewrite(rw.to_dict())
        out = run_agent(stored, rw.standalone, max_steps, on_step)
        turn = Turn(rw.question, rw.standalone, out["answer"], [c["chunk_id"] for c in out["citations"]],
                    stored.doc_id)
        out.update(session_id=session_id, rewrite=rw.to_dict(), turn=convs.append(session_id, turn))
        return out

    def run_agent(stored: StoredDoc, question: str, max_steps: int,
                  on_step: Optional[Callable[[dict], None]] = None) -> dict:
        """Answer one question (from the cache, or with a fresh LLM and toolbox).

        ``on_step`` receives each tool step as a JSON-ready dict with its 1-based ``index``,
        live or replayed from the cache. Raises LLMError/RuntimeError on backend failure.
        """
        key = response_key(stored.doc_id, question, max_steps)
        with maybe_span(tracer, "server.ask", doc_id=stored.doc_id, question=question,
                        max_steps=max_steps) as span:
            hit = cache.get(key) if cache is not None else None
            if hit is not None:
                out = hit
                if on_step is not None:
                    for i, st in enumerate(out["steps"], 1):
                        if st.get("tool"):
                            on_step({"index": i, **st})
            else:
                out = _run_fresh(stored, question, max_steps, on_step)
                if cache is not None and out["stopped"] == "answered":
                    cache.put(key, out)
            out["cached"] = hit is not None
            if span is not None:
                span.set(cached=out["cached"], answer=out["answer"], stopped=out["stopped"])
                out["trace_id"] = span.trace_id
        log.info("answered", extra={"fields": {
            "doc_id": stored.doc_id, "cached": out["cached"], "stopped": out["stopped"],
            "tool_calls": out.get("tool_calls"), "total_tokens": (out.get("usage") or {}).get("total_tokens")}})
        return out

    def _run_fresh(stored: StoredDoc, question: str, max_steps: int,
                   on_step: Optional[Callable[[dict], None]]) -> dict:
        n = 0

        def forward(step: Step) -> None:
            nonlocal n
            n += 1
            if on_step is not None and step.tool:  # the final answer step arrives with the answer
                on_step({"index": n, **step_to_dict(step)})

        llm = llm_factory()
        try:
            toolbox = Toolbox(stored.doc, stored.retriever)
            result: AgentResult = ReActAgent(llm, toolbox, max_steps=max_steps, tracer=tracer).run(
                question, on_step=forward)
        finally:
            close = getattr(llm, "close", None)
            if callable(close):
                close()
        out = result_to_dict(result, stored.doc, getattr(llm, "usage", None))
        out["doc_id"] = stored.doc_id
        return out

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        """The web UI: upload, ask, live tool calls over SSE, clickable citations."""
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict:
        out: dict = {"status": "ok", "docs": len(docs), "sessions": len(convs)}
        if cache is not None:
            out["cache"] = cache.stats()
        if docs.index is not None:
            out["index"] = docs.index.stats()
        if guard is not None:
            out["limits"] = guard.stats()
        return out

    @app.get("/traces")
    def traces(limit: int = Query(20, ge=1, le=500)) -> dict:
        """Most recent traces, newest first (``enabled: false`` when tracing is off)."""
        if tracer is None:
            return {"enabled": False, "traces": []}
        return {"enabled": True, "traces": [t.to_dict() for t in tracer.traces(limit)]}

    @app.get("/traces/{trace_id}")
    def trace(trace_id: str) -> dict:
        root = tracer.get(trace_id) if tracer is not None else None
        if root is None:
            raise HTTPException(404, f"unknown trace_id {trace_id!r}")
        return root.to_dict()

    @app.post("/sessions")
    def new_session() -> dict:
        return {"session_id": convs.create().session_id}

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        conv = convs.get(session_id)
        turns = convs.history(session_id) if conv is not None else None
        if conv is None or turns is None:
            raise HTTPException(404, f"unknown or expired session_id {session_id!r}")
        return {"session_id": session_id, "n_turns": conv.n_turns, "turns": [t.to_dict() for t in turns]}

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict:
        if not convs.delete(session_id):
            raise HTTPException(404, f"unknown or expired session_id {session_id!r}")
        return {"deleted": session_id}

    @app.post("/docs")
    def upload(body: DocIn) -> dict:
        content: Union[str, bytes]
        if body.pdf_base64 is not None:
            if len(body.pdf_base64) > max_doc_chars * 4 // 3 + 4:
                raise HTTPException(413, f"document longer than {max_doc_chars} bytes")
            try:
                content = base64.b64decode(body.pdf_base64, validate=True)
            except (binascii.Error, ValueError) as e:
                raise HTTPException(422, f"pdf_base64 is not valid base64: {e}") from e
        else:
            content = body.text or ""
        return add_doc(content, body.chunk_size, body.overlap, body.name, body.format).info()

    @app.get("/docs/{doc_id}")
    def doc_info(doc_id: str) -> dict:
        return get_doc(doc_id).info()

    @app.get("/docs/{doc_id}/chunks/{chunk_id}")
    def chunk(doc_id: str, chunk_id: int) -> dict:
        stored = get_doc(doc_id)
        if not 0 <= chunk_id < len(stored.doc.chunks):
            raise HTTPException(404, f"chunk_id must be in [0, {len(stored.doc.chunks) - 1}]")
        out = {"doc_id": doc_id, "chunk_id": chunk_id, "text": stored.doc.chunks[chunk_id]}
        title, page = chunk_location(stored.doc, chunk_id)
        if title is not None:
            out["section"] = title
        if page is not None:
            out["page"] = page
        return out

    @app.post("/ask")
    def ask(body: AskIn) -> dict:
        if body.doc_ids is not None:
            stored = get_corpus(body.doc_ids)
        else:
            stored = get_doc(body.doc_id) if body.doc_id is not None else add_doc(body.text or "")
        session_id = open_session(body.session_id, body.start_session)
        try:
            return converse(stored, body.question, body.max_steps, session_id)
        except (LLMError, RuntimeError) as e:
            log.warning("backend error", extra={"fields": {"doc_id": stored.doc_id, "error": str(e)}})
            raise HTTPException(502, f"model backend error: {e}") from e

    @app.get("/ask/stream")
    def ask_stream(
        doc_id: Optional[str] = None,
        doc_ids: Optional[List[str]] = Query(None, description="repeat to search several documents"),
        question: str = Query(min_length=1),
        max_steps: int = Query(6, ge=1, le=MAX_STEPS_LIMIT),
        session_id: Optional[str] = Query(None, max_length=64, description="continue a conversation"),
        start_session: bool = Query(False, description="start a new conversation with this question"),
    ) -> StreamingResponse:
        if (doc_id is None) == (not doc_ids):
            raise HTTPException(422, "give exactly one of doc_id or doc_ids")
        if start_session and session_id is not None:
            raise HTTPException(422, "give session_id or start_session, not both")
        if doc_ids and len(doc_ids) > MAX_CORPUS_DOCS:
            raise HTTPException(422, f"at most {MAX_CORPUS_DOCS} doc_ids")
        stored = get_doc(doc_id) if doc_id is not None else get_corpus(doc_ids or [])  # errors before streaming
        doc_id = stored.doc_id
        session_id = open_session(session_id, start_session)
        events: "queue.Queue[Optional[str]]" = queue.Queue()

        def worker() -> None:
            def on_step(step: dict) -> None:
                events.put(_sse("step", step))

            def on_rewrite(rw: dict) -> None:
                events.put(_sse("rewrite", rw))

            try:
                events.put(_sse("answer", converse(stored, question, max_steps, session_id, on_step, on_rewrite)))
            except (LLMError, RuntimeError) as e:
                log.warning("backend error", extra={"fields": {"doc_id": doc_id, "error": str(e)}})
                events.put(_sse("error", {"detail": f"model backend error: {e}"}))
            except Exception as e:  # noqa: BLE001 - report instead of hanging the stream
                log.exception("stream failed", extra={"fields": {"doc_id": doc_id}})
                events.put(_sse("error", {"detail": f"{type(e).__name__}: {e}"}))
            finally:
                events.put(None)

        def stream() -> Iterator[str]:
            start: dict = {"doc_id": doc_id, "question": question, "max_steps": max_steps}
            if session_id is not None:
                start["session_id"] = session_id
            yield _sse("start", start)
            ctx = contextvars.copy_context()  # keep the request id in the worker's log records
            threading.Thread(target=ctx.run, args=(worker,), daemon=True).start()
            while (item := events.get()) is not None:
                yield item

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
