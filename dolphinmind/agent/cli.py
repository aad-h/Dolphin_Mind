"""Command-line entry point: ``python -m dolphinmind.agent "question" --doc book.txt``.

Repeat ``--doc`` to search several documents at once (a :class:`~dolphinmind.agent.tools.Corpus`);
citations then name the document each chunk came from. Markdown, HTML and PDF files (by
extension, or ``--format``) are split at headings / pages, so citations also name the section
and page.

``--index-dir DIR`` (or ``DOLPHIN_INDEX_DIR``) keeps a persistent
:class:`~dolphinmind.index_store.IndexStore`: loaded Markdown / HTML / PDF content and, with
``--semantic``, chunk embeddings are reused on the next run over the same files.

Backends:
  scripted  replay canned JSON replies from ``--script`` (offline demos and tests)
  openai    any OpenAI-compatible endpoint; key from ``DOLPHIN_API_KEY`` only
  hf        local Hugging Face model in 4-bit (needs a CUDA GPU)
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from typing import Any, List, Optional, TextIO, Union

from ..index_store import IndexStore, content_key
from ..loaders import FORMATS, Section, describe_location, format_for, load_document, parse_document
from ..retrieval import SemanticRetriever, default_retriever
from ..scripts import prog
from .llm import HFChatLLM, LLMError, OpenAICompatLLM, ScriptedLLM
from .react import AgentResult, ReActAgent, Step
from .tools import AnyDoc, Corpus, Document, Toolbox, chunk_location, chunk_source
from .tracing import Tracer, format_trace

BACKENDS = ("scripted", "openai", "hf")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog("python -m dolphinmind.agent"),
        description="Ask a question about a long document with the DolphinAgent ReAct loop.",
    )
    p.add_argument("question", help="question to answer")
    p.add_argument("--doc", required=True, action="append", dest="docs", metavar="DOC",
                   help="path to a text, Markdown, HTML or PDF file, or '-' for stdin; repeat to search several "
                        "documents")
    p.add_argument("--format", choices=FORMATS, dest="fmt",
                   help="how to read every --doc (default: by file extension; stdin is text)")
    p.add_argument("--backend", choices=BACKENDS, default="openai", help="chat backend (default: openai)")
    p.add_argument("--model", help="model name (openai: DOLPHIN_MODEL or gpt-4o-mini; hf: Qwen2.5-3B-Instruct)")
    p.add_argument("--base-url", help="OpenAI-compatible base URL (default: DOLPHIN_BASE_URL or OpenAI)")
    p.add_argument("--script", help="scripted backend: JSON file holding a list of model replies")
    p.add_argument("--max-steps", type=int, default=6, help="tool-call budget (default: 6)")
    p.add_argument("--chunk-size", type=int, default=256, help="words per chunk (default: 256)")
    p.add_argument("--overlap", type=int, default=64, help="overlapping words between chunks (default: 64)")
    p.add_argument("--semantic", action="store_true",
                   help="search_doc matches meaning as well as keywords (hybrid; loads a sentence-transformers "
                        "model). Default: BM25 keyword search, no download")
    p.add_argument("--index-dir", default=os.environ.get("DOLPHIN_INDEX_DIR") or None, metavar="DIR",
                   help="persistent index cache: reuse loaded documents and --semantic chunk embeddings across "
                        "runs (default: DOLPHIN_INDEX_DIR; off when unset)")
    p.add_argument("--trace", action="store_true", help="print every thought, tool call and observation")
    p.add_argument("--spans", action="store_true",
                   help="print the timed span tree (agent run, LLM and tool calls) to stderr")
    p.add_argument("--json", action="store_true", dest="as_json", help="print the result as JSON")
    return p


def _load_script(path: str) -> List[str]:
    """Read scripted replies: a JSON list whose items are strings or action objects."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("--script must contain a non-empty JSON list")
    return [r if isinstance(r, str) else json.dumps(r) for r in data]


def build_llm(args: argparse.Namespace) -> Any:
    """Instantiate the chat backend selected on the command line."""
    if args.backend == "scripted":
        if not args.script:
            raise ValueError("--backend scripted needs --script replies.json")
        return ScriptedLLM(_load_script(args.script))
    if args.backend == "openai":
        return OpenAICompatLLM(model=args.model, base_url=args.base_url)
    from ..models import QWEN, load_qwen

    model, tokenizer = load_qwen(args.model or QWEN)
    return HFChatLLM(model, tokenizer)


def _read_doc(path: str, stdin: TextIO, fmt: Optional[str] = None,
              index: Optional[IndexStore] = None) -> Union[str, List[Section]]:
    """Plain text as a string; Markdown / HTML / PDF as loader sections (titles, pages).

    With an ``index``, a file's loaded sections are stored under the hash of its bytes and
    reused when the same file is read again (PDF text extraction is the slow part).
    """
    fmt = fmt or ("text" if path == "-" else format_for(path))
    if index is not None and path != "-" and fmt != "text":
        with open(path, "rb") as fb:
            data = fb.read()
        key = content_key(data, fmt)
        hit = index.load_content(key)
        if hit is not None and not isinstance(hit[0], str):
            return hit[0]
        sections = parse_document(data, fmt)
        index.save_content(key, sections, format=fmt, name=os.path.basename(path))
        return sections
    if path == "-":
        if fmt == "pdf":
            raise ValueError("PDF cannot be read from stdin; pass a file path")
        text = stdin.read()
        return text if fmt == "text" else parse_document(text, fmt)
    if fmt == "text":
        with open(path, encoding="utf-8") as f:
            return f.read()
    return load_document(path, fmt)


def _is_empty(content: Union[str, List[Section]]) -> bool:
    return not content.strip() if isinstance(content, str) else not any(s.text.strip() for s in content)


def doc_names(paths: List[str]) -> List[str]:
    """Display names for ``--doc`` paths: the file name, or the full path when two file names clash."""
    base = ["stdin" if p == "-" else os.path.basename(p.rstrip("/\\")) or p for p in paths]
    return [b if base.count(b) == 1 else p for b, p in zip(base, paths)]


def citation_dict(doc: AnyDoc, chunk_id: int) -> dict:
    """JSON view of one cited chunk; corpus chunks also carry their document and local chunk id."""
    out: dict = {"chunk_id": chunk_id, "text": doc.chunks[chunk_id]}
    name, local = chunk_source(doc, chunk_id)
    if name is not None:
        out.update(doc=name, doc_chunk_id=local)
    title, page = chunk_location(doc, chunk_id)
    if title is not None:
        out["section"] = title
    if page is not None:
        out["page"] = page
    return out


def _snippet(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def _citation_label(doc: AnyDoc, chunk_id: int) -> str:
    """Like :func:`chunk_label`, with the chunk's id inside its own document: ``chunk 9 | b.md #2 | Usage``."""
    name, local = chunk_source(doc, chunk_id)
    parts = [f"chunk {chunk_id}"] + ([f"{name} #{local}"] if name is not None else [])
    where = describe_location(*chunk_location(doc, chunk_id))
    return " | ".join(parts + ([where] if where else []))


def format_result(result: AgentResult, doc: AnyDoc, trace: bool = False, usage: Any = None) -> str:
    """Human-readable report: optional step trace, then answer, citations and token usage."""
    lines: List[str] = []
    if trace:
        lines.append("Trace")
        for i, s in enumerate(result.steps, 1):
            head = f"  [{i}] {s.tool}({json.dumps(s.args)})" if s.tool else f"  [{i}] answer"
            lines.append(f"{head}  {s.seconds:.2f}s")
            if s.thought:
                lines.append(f"      thought: {_snippet(s.thought)}")
            if s.tool:
                lines.append(f"      observation: {_snippet(s.observation, 240)}")
        lines.append("")
    lines.append(f"Answer: {result.answer}")
    if result.citations:
        lines.append("Citations:")
        for c in result.citations:
            lines.append(f"  [{_citation_label(doc, c)}] {_snippet(doc.chunks[c])}")
    else:
        lines.append("Citations: none")
    summary = f"Stopped: {result.stopped} | tool calls: {result.tool_calls}"
    if usage is not None and getattr(usage, "calls", 0) > 0:
        summary += f" | tokens: {usage.total_tokens} ({usage.prompt_tokens} in / {usage.completion_tokens} out)"
    lines.append(summary)
    return "\n".join(lines)


def step_to_dict(step: Step) -> dict:
    """JSON-ready view of one agent step (shared by ``--json`` and the HTTP service)."""
    return {"thought": step.thought, "tool": step.tool, "args": step.args, "observation": step.observation,
            "seconds": round(step.seconds, 4)}


def result_to_dict(result: AgentResult, doc: AnyDoc, usage: Any = None) -> dict:
    out = {
        "answer": result.answer,
        "citations": [citation_dict(doc, c) for c in result.citations],
        "stopped": result.stopped,
        "tool_calls": result.tool_calls,
        "steps": [step_to_dict(s) for s in result.steps],
    }
    if usage is not None and getattr(usage, "calls", 0) > 0:
        out["usage"] = {"calls": usage.calls, "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens, "total_tokens": usage.total_tokens}
    return out


def main(argv: Optional[List[str]] = None, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout,
         stderr: TextIO = sys.stderr) -> int:
    """Run the CLI. Returns a process exit code (0 ok, 1 runtime/backend error, 2 bad usage)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.overlap >= args.chunk_size:
        parser.error("--overlap must be smaller than --chunk-size")

    if args.docs.count("-") > 1:
        parser.error("stdin ('-') can be given as --doc only once")
    index: Optional[IndexStore] = None
    if args.index_dir:
        try:
            index = IndexStore(args.index_dir)
        except (OSError, sqlite3.Error) as e:
            print(f"error: cannot open --index-dir {args.index_dir!r}: {e}", file=stderr)
            return 2
    texts: List[Union[str, List[Section]]] = []
    for path in args.docs:
        try:
            text = _read_doc(path, stdin, args.fmt, index)
        except OSError as e:
            print(f"error: cannot read --doc: {e}", file=stderr)
            return 2
        except (ImportError, ValueError) as e:  # missing pypdf, image-only PDF, bad UTF-8
            print(f"error: cannot load --doc {path!r}: {e}", file=stderr)
            return 2
        if _is_empty(text):
            print("error: document is empty" if len(args.docs) == 1 else f"error: document {path!r} is empty",
                  file=stderr)
            return 2
        texts.append(text)

    try:
        llm = build_llm(args)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=stderr)
        return 2

    doc: AnyDoc
    if len(texts) == 1:
        only = texts[0]
        doc = (Document(only, chunk_size=args.chunk_size, overlap=args.overlap) if isinstance(only, str)
               else Document.from_sections(only, chunk_size=args.chunk_size, overlap=args.overlap))
    else:
        doc = Corpus(list(zip(doc_names(args.docs), texts)), chunk_size=args.chunk_size, overlap=args.overlap)
    semantic = None
    if args.semantic:
        semantic = SemanticRetriever(cache=index) if index is not None else SemanticRetriever()
    retriever = default_retriever(semantic)
    tracer = Tracer(max_traces=1) if args.spans else None
    try:
        result = ReActAgent(llm, Toolbox(doc, retriever), max_steps=args.max_steps,
                            tracer=tracer).run(args.question)
    except (LLMError, RuntimeError) as e:
        print(f"error: {e}", file=stderr)
        return 1
    finally:
        close = getattr(llm, "close", None)
        if callable(close):
            close()

    if tracer is not None and tracer.traces():
        print(format_trace(tracer.traces()[0]), file=stderr)
    if index is not None and (args.trace or args.spans) and semantic is not None:
        print(f"index: {index.hits} chunk embeddings reused, {index.misses} computed ({index.root})", file=stderr)
    usage = getattr(llm, "usage", None)
    if args.as_json:
        print(json.dumps(result_to_dict(result, doc, usage), indent=2), file=stdout)
    else:
        print(format_result(result, doc, trace=args.trace, usage=usage), file=stdout)
    return 0
