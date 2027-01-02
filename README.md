# DolphinMind
[![tests](https://github.com/aad-h/Dolphin_Mind/actions/workflows/tests.yml/badge.svg)](https://github.com/aad-h/Dolphin_Mind/actions/workflows/tests.yml)

**Efficient long-context processing for small language models using semantic retrieval**

**DolphinMind** lets 1–7B models retrieve and reason over long documents by sending only the most relevant chunks to the model. On a needle-in-a-haystack benchmark it matches a native 64k context window while using ~88% fewer tokens.
## Key Results (Needle-in-a-Haystack Benchmark)
Classic “lost-in-the-middle” test with a single factual needle buried at 10%, 50%, or 90% depth in documents of 10k or 40k words.

| Method                  | Context Window | Accuracy | Tokens/Query | Notes                                    |
|-------------------------|----------------|----------|--------------|------------------------------------------|
| **DolphinMind (semantic)** | ≤3.5k budget | **60.4%** | **3,500**    | **Best overall**                         |
| SmolLM3 (native)        | 64k            | 58.3%    | 28,220       | 8× more tokens, still slightly worse     |
| Truncated               | 4k             | 16.7%    | 4,000        | Classic baseline                         |
| SmolLM3 (native)        | 4k             | 10.4%    | 4,080        | Collapses completely                     |

**Statistical significance** (DolphinMind vs others, two-sample t-test):  
- vs Truncated (4k): **p < 0.0001**, Cohen’s d = 0.996 (very large effect)  
- vs SmolLM3 4k: **p < 0.0001**  
- vs SmolLM3 64k: **p = 0.837** (statistically indistinguishable but with 88% token savings!)

**Key observations from heatmaps & curves**  
- Truncated & SmolLM3 4k: **total collapse** beyond the first ~10% of the document  
- SmolLM3 64k: strong at extremes, **severe middle dip** (classic lost-in-the-middle)  
- **DolphinMind**: only method that stays robust in the middle (50% depth → 93.8% accuracy)

## How DolphinMind Works (4-stage pipeline)

```mermaid
graph LR
    A[Long Document<br>329k words] --> B[Sentence-aware chunking<br>512-word chunks + 128 overlap]
    B --> C[Neural embeddings<br>all-MiniLM-L6-v2]
    C --> D[FAISS top-5 retrieval<br>per query]
    D --> E[Chronological reconstruction<br>≈ 3.5k token context]
    E --> F[Qwen2.5-3B 4-bit]
```

Peak memory usage: ~5.8 GB (model + embeddings + FAISS index)

## Quick start

> Requires a CUDA GPU (models load in 4-bit via `bitsandbytes`). Google Colab's free T4 works.

```bash
git clone https://github.com/aad-h/Dolphin_Mind.git
cd Dolphin_Mind
pip install -r requirements.txt

python run_benchmark.py --quick        # smoke test: 2 needles, 1 depth
python run_benchmark.py                # full benchmark -> results/needle_results.csv
```

### Install as a package

`pip install .` gives the core (BM25 / hashing retrieval, the agent, the OpenAI-compatible
backend and the eval harness: numpy and httpx only); extras add the rest:

| Extra | Adds | For |
|-------|------|-----|
| `server` | FastAPI, uvicorn, OpenTelemetry, pypdf | HTTP service and web UI |
| `semantic` | faiss-cpu, sentence-transformers | `--semantic` hybrid search on CPU |
| `gpu` | torch, transformers, accelerate, bitsandbytes (+ `semantic`) | local 4-bit models, `run_benchmark.py` |
| `eval` | matplotlib, pypdf | charts, PDF documents |
| `dev` | `server` + `eval`, faiss-cpu, pytest, ruff, mypy | tests, lint, type checks |

```bash
pip install ".[server]"        # or ".[server,semantic]", ".[gpu]", -e ".[dev]" ...
```

Each command is also installed as a console script (the `python -m ...` / `run_*.py` forms keep working):

| Script | Same as |
|--------|---------|
| `dolphin-agent` | `python -m dolphinmind.agent` |
| `dolphin-serve` | `python -m dolphinmind.server` |
| `dolphin-dataset` | `python -m dolphinmind.eval` |
| `dolphin-eval` | `python run_agent_eval.py` |
| `dolphin-ablation` | `python run_ablation.py` |
| `dolphin-errors` | `python run_error_analysis.py` |
| `dolphin-significance` | `python run_significance.py` |
| `dolphin-charts` | `python run_charts.py` |
| `dolphin-report` | `python run_report.py` |

Use the pipeline on your own document:

```python
from dolphinmind import SemanticRetriever
from dolphinmind.models import load_qwen, generate

model, tok = load_qwen()
context = SemanticRetriever().build_context(open("book.txt").read(), "Who killed the count?")
answer, n_tokens = generate(model, tok, f"Context:\n{context}\n\nQuestion: Who killed the count?\n\nAnswer:")
print(answer)
```

Three interchangeable retrievers share the same `build` / `search` / `retrieve` / `build_context` interface:

| Retriever | Good at | Needs |
|-----------|---------|-------|
| `SemanticRetriever` | paraphrases, meaning | FAISS + an embedding model |
| `BM25Retriever` | exact names, codes, numbers, rare words | nothing beyond numpy |
| `HybridRetriever([...])` | both: reciprocal rank fusion of any retrievers | whatever its parts need |

```python
from dolphinmind import BM25Retriever, HybridRetriever, SemanticRetriever

retriever = HybridRetriever([SemanticRetriever(), BM25Retriever()])
context = retriever.build_context(open("book.txt").read(), "Who killed the count?")
```

Any of them can be passed to the agent's `Toolbox(doc, retriever)` to back `search_doc`; the
tool description shown to the model follows the retriever (its `description` attribute), and
without a retriever `search_doc` is not offered at all. `default_retriever()` is BM25,
`default_retriever(SemanticRetriever())` the hybrid above.

Any retriever can also be reranked: `RerankingRetriever` reads the base ranking to
`depth` candidates and keeps the `top_k` a stronger model scores highest (ties keep the
base order). `CrossEncoderReranker` uses a sentence-transformers cross-encoder
(`ms-marco-MiniLM-L-6-v2`, imported lazily, downloads on first use); `LLMReranker` asks
any chat backend for a 0–10 relevance score per passage (one call each). Anything with
`score(query, passages) -> list[float]` and a `name` works as a reranker.

```python
from dolphinmind import BM25Retriever, CrossEncoderReranker, RerankingRetriever

retriever = RerankingRetriever(BM25Retriever(), CrossEncoderReranker(), depth=30)
```

### Agent with an API model (no GPU)

`OpenAICompatLLM` drives the DolphinAgent ReAct loop with any OpenAI-compatible
`/chat/completions` endpoint (OpenAI, OpenRouter, Groq, vLLM, Ollama, llama.cpp...).
The key is read only from the environment:

```bash
export DOLPHIN_API_KEY=...                         # optional for local servers
export DOLPHIN_BASE_URL=https://api.openai.com/v1  # default
```

```python
from dolphinmind import BM25Retriever
from dolphinmind.agent import Document, OpenAICompatLLM, ReActAgent, Toolbox

llm = OpenAICompatLLM(model="gpt-4o-mini")
toolbox = Toolbox(Document(open("book.txt").read()), BM25Retriever())
result = ReActAgent(llm, toolbox).run("Who killed the count?")
print(result.answer, result.citations, llm.usage.total_tokens)
```

Transient errors (timeouts, 429, 5xx) are retried with exponential backoff and
`Retry-After`; token usage accumulates in `llm.usage`.

### Multi-agent: planner → workers → verifier

`MultiAgent` splits a question into ordered sub-questions, researches each with a
ReAct worker (later workers see earlier verified findings, so multi-hop chains can
follow a bridge entity), checks every finding against the chunks it cites, and
combines the verified findings into a final answer:

```python
from dolphinmind import BM25Retriever
from dolphinmind.agent import Document, MultiAgent, OpenAICompatLLM, Toolbox

toolbox = Toolbox(Document(open("book.txt").read()), BM25Retriever())
agent = MultiAgent(OpenAICompatLLM(model="gpt-4o-mini"), toolbox)
res = agent.run("In which town was the chief archivist of Thisgate born?")
print(res.plan)                       # ['Who is the chief archivist of Thisgate?', 'Where was that person born?']
for f in res.findings:                # answer, citations, verified / flagged, attempts
    print(f.question, "->", f.answer, f.citations, "verified" if f.verified else "FLAGGED")
print(res.answer, res.citations)
```

| Stage | Behaviour |
|-------|-----------|
| planner | ≤ `max_sub_questions` (default 4) ordered sub-questions plus `depends_on` (which earlier answers each one needs); a bad plan falls back to the question itself, a missing `depends_on` to sequential order |
| workers | one `ReActAgent` per sub-question over a shared toolbox, `max_steps` tool calls each; run concurrently with `asyncio` (≤ `max_workers`, default 4) as soon as their dependencies are verified |
| verifier | `LLMVerifier` (default) asks the model whether the cited chunks state the answer; `LexicalVerifier` is a model-free token check. Uncited answers fail without a model call; an unsupported finding is retried `max_retries` times (default 1) with the verifier's reason, then replaced by `"not found"` and flagged |
| synthesis | combines findings (and does any arithmetic); may only cite chunks behind verified findings. Skipped for a single sub-question |

Independent sub-questions ("how many lamps in Varrow?" / "…in Qell?") are researched
in parallel while a dependent step ("their sum") waits for both. `run()` blocks; inside an
event loop (e.g. a web server) use `await agent.arun(question)`.

Every LLM call of a query is metered (exact usage from API backends, otherwise ~4
chars/token) and can be capped with a per-query budget:

```python
from dolphinmind.agent import Budget

agent = MultiAgent(llm, toolbox, budget=Budget(max_tokens=20_000, max_cost_usd=0.01, prices=(0.15, 0.60)))
res = agent.run(question)            # prices: USD per 1M input/output tokens
print(res.total_tokens, res.cost_usd, res.stopped)   # stopped == "budget" if the cap was hit
```

A call the budget cannot afford is refused before it reaches the model; the affected
sub-questions are flagged `"not found"` and the answer falls back to the best verified
finding. `run_agent_eval.py --systems react,multi` compares it with the single agent.

### Command line

```bash
python -m dolphinmind.agent "Who killed the count?" --doc book.txt --trace
```

Prints the answer, each cited chunk and (with `--trace`) every thought, tool call
and observation, plus token usage for API backends.

| Flag | Meaning |
|------|---------|
| `--backend openai\|hf\|scripted` | API endpoint (default, key from `DOLPHIN_API_KEY`), local 4-bit Qwen (GPU), or canned replies |
| `--model`, `--base-url` | model name / OpenAI-compatible endpoint |
| `--script replies.json` | scripted backend: JSON list of model replies, for offline demos |
| `--semantic` | `search_doc` matches meaning and keywords (hybrid; loads `all-MiniLM-L6-v2`); default is BM25 keyword search with no download |
| `--max-steps`, `--chunk-size`, `--overlap` | tool budget and chunking |
| `--format text\|markdown\|html\|pdf` | how to read every `--doc` (default: by extension, `.md` / `.html` / `.pdf`; stdin is text) |
| `--index-dir DIR` | persistent index cache (default `DOLPHIN_INDEX_DIR`, off when unset): reuse loaded Markdown / HTML / PDF and `--semantic` chunk embeddings across runs |
| `--json` | machine-readable result (answer, citations with text, steps, usage) |

`--doc -` reads the document from stdin. Exit codes: 0 ok, 1 backend error, 2 bad usage.

**Markdown, HTML and PDF.** `--doc guide.md`, `--doc page.html` and `--doc report.pdf` are
split into sections before chunking (`dolphinmind/loaders.py`): Markdown and HTML at their
headings, PDFs page by page (titled with the chapter bookmark, when the PDF has an outline).
No chunk spans two sections, and the agent sees and cites chunks as
`[chunk 7 | Install > Linux]` or `[chunk 31 | Results, p. 12]`; `--json` adds `section` and
`page` to each citation. Markdown and HTML need only the standard library; PDFs need the
optional `pypdf` (`pip install pypdf`), and scanned PDFs without a text layer are rejected
(no OCR). In code: `Document.from_sections(load_document("report.pdf"))`.

**Persistent indexes.** With `--index-dir ~/.cache/dolphin` (or `DOLPHIN_INDEX_DIR`), the
second question about the same files skips the slow work: loaded Markdown / HTML / PDF content
is stored under the hash of the file's bytes, and `--semantic` chunk embeddings are stored in
SQLite under the embedder id and the hash of each chunk's text (`dolphinmind/index_store.py`).
Because entries are content-addressed, an edited file only re-embeds the chunks that changed,
a chunk shared by two documents is embedded once, and a stale entry can never be served.
`--trace` reports `index: 412 chunk embeddings reused, 0 computed`. BM25 indexes take
milliseconds and are rebuilt. In code: `SemanticRetriever(cache=IndexStore("idx"))`.

**Several documents.** Repeat `--doc` to search a corpus:
`python -m dolphinmind.agent "When did the board approve it?" --doc minutes.txt --doc memo.txt`.
Each document is chunked on its own and chunk ids run on across documents, so a citation
still names one chunk; the agent sees every chunk labelled `[chunk 12 | doc: memo.txt]`,
gets a `list_docs` tool, and can pass `doc="memo.txt"` to `search_doc` or `grep` to search
one document. Citations print as `[chunk 12 | memo.txt #3]` (global id, document, chunk
within it) and `--json` adds `doc` and `doc_chunk_id` to each. In code:

```python
from dolphinmind import default_retriever
from dolphinmind.agent import Corpus, ReActAgent, Toolbox
corpus = Corpus([("minutes.txt", minutes), ("memo.txt", memo)])
res = ReActAgent(llm, Toolbox(corpus, default_retriever())).run(question)
print([corpus.source(c) for c in res.citations])   # [("memo.txt", 3)]
```

### HTTP service

`python -m dolphinmind.server` serves the ReAct agent over HTTP (FastAPI + uvicorn) with the
same `DOLPHIN_*` environment variables as the CLI; keys are never accepted over HTTP.

```bash
python -m dolphinmind.server --port 8000            # BM25 search_doc; add --semantic for hybrid
curl -s localhost:8000/docs -H 'content-type: application/json' \
     -d "$(jq -Rs '{text: .}' book.txt)"              # -> {"doc_id": "2cde0372ff5c1625", "n_chunks": 412, ...}
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"doc_id": "2cde0372ff5c1625", "question": "Who killed the count?"}'
curl -N 'localhost:8000/ask/stream?doc_id=2cde0372ff5c1625&question=Who+killed+the+count%3F'
```

With `--index-dir DIR` (or `DOLPHIN_INDEX_DIR`) every upload and its chunk embeddings are also
saved to disk, so a `doc_id` (or a corpus of them) keeps working after a restart or an LRU
eviction: it is rebuilt from disk on first use, without re-parsing PDFs or re-embedding.
`GET /health` then reports `index: {documents, vectors, hits, misses}`. In Docker, mount a
volume there: `docker run -v dolphin-index:/index -e DOLPHIN_INDEX_DIR=/index ...`.

Open <http://localhost:8000/> for the web UI: upload a `.txt`, `.md`, `.html` or `.pdf` file (or paste text),
ask a question, watch each tool call stream in as the agent makes it, and click a
citation (or any `[chunk N]` in a tool observation) to read that chunk with the answer
highlighted. Questions form a conversation: the thread view lists every turn with its answer
and citations, shows how a follow-up was rewritten ("→ Where was Abbot Elric born?"), and
"New conversation" starts over. It is one static HTML file with no build step or external assets.

| Endpoint | Behaviour |
|----------|-----------|
| `GET /` | single-page web UI (upload, ask, live steps, clickable citations, conversation thread) |
| `POST /docs` | `{text, format?, name?, chunk_size?, overlap?}` or `{pdf_base64, ...}` → `doc_id`; `format` is `text` (default), `markdown` or `html`. Content-addressed, so re-uploading the same document is free. Kept in an in-memory LRU cache (`--max-docs`, default 32), and on disk with `--index-dir` |
| `GET /docs/{id}`, `GET /docs/{id}/chunks/{i}` | chunk count, format, section count and search method (`"search": "bm25"` or `"hybrid"`) / one chunk's text plus its `section` / `page` (for highlighting citations) |
| `POST /ask` | `{question, doc_id \| doc_ids \| text, max_steps?, session_id? \| start_session?}` → answer, citations with text, steps, token usage (same shape as the CLI's `--json`); in a conversation also `session_id`, `turn` and `rewrite` |
| `GET /ask/stream` | Server-Sent Events: `start`, `rewrite` (in a conversation), one `step` per tool call as it happens, then `answer` (or `error`); `doc_id=...` or repeated `doc_ids=...`, plus optional `session_id=...` / `start_session=true` |
| `POST /sessions`, `GET /sessions/{id}`, `DELETE /sessions/{id}` | start a conversation / its turns (question, standalone rewrite, answer, citations) / forget it |
| `GET /traces`, `GET /traces/{id}` | recent span trees / one trace (with `--trace`) |
| `GET /health` | liveness, cached document and conversation counts, response-cache stats, limits and rejections |

**Markdown, HTML and PDF uploads.** With `"format": "markdown"` or `"html"`, or a PDF sent
as `pdf_base64`, the document is split at headings / pages (the same loaders as the CLI), the
agent sees chunks labelled with their section and page, and every citation from `/ask`
carries `section` / `page`. Unreadable PDFs and documents with no text are rejected with 422.

**Several documents.** Upload each with a `name`, then ask with `"doc_ids": [id1, id2]`: the
documents are searched as one corpus (same tools and labels as the CLI's repeated `--doc`),
each citation carries `doc` and `doc_chunk_id`, and the answer's `doc_id` is the corpus,
cached like any document so `GET /docs/{id}` lists its members with their chunk ranges and
`/docs/{id}/chunks/{i}` reads its chunks. Members must share chunking; their order fixes
the chunk numbering.

Each question gets a fresh LLM client and toolbox, so citations and token usage never
leak between requests; backend failures return HTTP 502. In code, `create_app(llm_factory=...)`
accepts any backend (tests use `ScriptedLLM`).

**Conversations.** Start one with `"start_session": true` (or `POST /sessions`) and pass the
returned `session_id` with each follow-up. Before the agent runs, a follow-up like "where was
he born?" is rewritten into a standalone question ("Where was Abbot Elric born?") from the
session's last turns, at the cost of one extra model call (none for the first question). The
agent, the citations and the response cache only ever see the standalone question, and the
response's `rewrite` shows `{question, standalone, rewritten}`. If the rewrite call fails the
original question is used and `rewrite.error` says why. Sessions live in memory under random
server-generated ids (`--max-sessions 1024`, forgotten after `--session-ttl 3600` idle
seconds, last 20 turns kept); an unknown or expired id returns 404. In code,
`create_app(rewriter_factory=LexicalRewriter)` swaps in a model-free rewriter that appends the
previous question to follow-ups instead.

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"doc_id": "2cde0372ff5c1625", "question": "Who founded the abbey?", "start_session": true}'
# -> {..., "session_id": "Qm9...", "turn": 1}
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"doc_id": "2cde0372ff5c1625", "question": "Where was he born?", "session_id": "Qm9..."}'
# -> {..., "rewrite": {"standalone": "Where was <founder> born?", "rewritten": true}, "turn": 2}
```

**Hardening and logs.** The service limits request bodies (`--max-body-mb 32`, 413 beyond
it), answers at most `--max-concurrent 8` questions at once (503 with `Retry-After`, a stream
counting until it ends), and can rate-limit each client with a token bucket
(`--rate-limit 60 --rate-burst 10` requests per minute, 429 with `Retry-After`;
`--trust-forwarded` counts by `X-Forwarded-For` behind a proxy). Set `DOLPHIN_SERVER_TOKEN`
to require `Authorization: Bearer <token>` on every endpoint except `/` and `/health`
(`/ask/stream` also takes `?access_token=` because `EventSource` cannot send headers; the web
UI asks for the token when `/health` says one is needed and keeps it for the tab only); the
token is read only from the environment, and the server warns when it binds a public address
without one. `GET /health` reports the limits, questions in flight and rejection counts.
`--json-logs` replaces uvicorn's text logs with one JSON object per line: a `request` record per
request (method, path without the query string, status, duration, bytes, client) and service
events (`answered` with tokens and cache status, `backend error`), all tagged with a
`request_id` that is echoed as `X-Request-ID` (a sane incoming one is kept). In code:
`create_app(limits=Limits.from_env(max_concurrent=4), access_log=True)`.

```bash
DOLPHIN_SERVER_TOKEN=$(openssl rand -hex 16) python -m dolphinmind.server --host 0.0.0.0 \
    --rate-limit 60 --json-logs
curl -s localhost:8000/ask -H "Authorization: Bearer $DOLPHIN_SERVER_TOKEN" -H 'content-type: application/json' \
     -d '{"doc_id": "2cde0372ff5c1625", "question": "Who killed the count?"}'
```

**Response cache.** Answers are cached in memory (LRU, `--cache-size 256` by default,
`--cache-size 0` to disable, `--cache-ttl SECONDS` to expire them). The key is the
content-addressed `doc_id`, the question (case- and whitespace-insensitive) and
`max_steps`; a hit costs no tokens, is marked `"cached": true`, and `/ask/stream` replays
its steps. Only runs that finished with an answer are cached, never budget overruns or
backend errors. `GET /health` reports hit/miss counts.

**Tracing.** `--trace` records every question as a span tree:
`server.ask` → `agent.run` → `llm.chat` (backend, model, prompt/completion tokens) and
`tool.<name>` (args, newly shown chunks, errors), each with wall-clock timings; follow-up
rewrites in a conversation are recorded as their own `server.rewrite` traces.
Responses carry a `trace_id`; `GET /traces` lists recent traces and `GET /traces/{id}`
returns one. `--otel` additionally replays each trace into OpenTelemetry: to an OTLP
collector (Jaeger, Langfuse, Honeycomb, ...) when `OTEL_EXPORTER_OTLP_ENDPOINT` is set,
otherwise to the console. The same tracer works in code and covers the multi-agent
stages (`multi.plan`, `multi.research`, `multi.verify`, `multi.synthesize`):

```python
from dolphinmind.agent import MultiAgent, Tracer, format_trace

tracer = Tracer()
MultiAgent(llm, toolbox, tracer=tracer).run("Where was the archivist born?")
print(format_trace(tracer.traces()[0]))   # indented span tree with timings and attributes
```

On the command line, `python -m dolphinmind.agent ... --spans` prints the span tree to stderr.

### Docker

The image runs the HTTP service and web UI on a slim CPU-only install
(`requirements-server.txt`: no torch or GPU), as a non-root user with a `/health` check.
Keys are passed from the environment at run time and never baked into the image.

```bash
docker build -t dolphinagent .
docker run -p 8000:8000 -e DOLPHIN_API_KEY -e DOLPHIN_MODEL=gpt-4o-mini dolphinagent
# require a bearer token and log JSON lines:
docker run -p 8000:8000 -e DOLPHIN_API_KEY -e DOLPHIN_SERVER_TOKEN dolphinagent --trace --json-logs
# options after the image name replace the default --trace, e.g. answer caching off + OTLP export:
docker run -p 8000:8000 -e DOLPHIN_API_KEY -e OTEL_EXPORTER_OTLP_ENDPOINT=http://collector:4318 \
           dolphinagent --otel --cache-size 0
# hybrid (semantic + keyword) search_doc: CPU torch + sentence-transformers (embedder downloads on first use)
docker build --build-arg SEMANTIC=1 -t dolphinagent:semantic . && docker run -p 8000:8000 -e DOLPHIN_API_KEY dolphinagent:semantic --trace --semantic
```

(`--otel` to a collector also needs `opentelemetry-exporter-otlp-proto-http` in the image.)

### Architecture

```mermaid
graph TD
    U[Web UI / curl / CLI] -->|POST /docs| S[(Doc store<br>content-addressed LRU:<br>chunks + BM25 index, optional FAISS)]
    U -->|POST /ask, GET /ask/stream SSE| API[FastAPI service]
    API --> C{Response cache<br>doc_id + question + max_steps}
    C -->|hit: no tokens| U
    C -->|miss| A[ReAct agent<br>step budget, citation check]
    A <-->|JSON tool calls| T[Toolbox<br>search_doc, grep,<br>read_section, calculator]
    T --> S
    A <-->|chat| L[LLM backend<br>OpenAI-compatible / local Qwen / scripted]
    M[Multi-agent<br>planner → parallel workers → verifier → synthesis<br>per-query token/$ budget] --> A
    A -. spans .-> TR[Tracer<br>server.ask → agent.run → llm.chat / tool.*]
    TR -->|GET /traces| U
    TR -.->|--otel| O[OpenTelemetry<br>OTLP / console]
```

A question is answered from the response cache when possible; otherwise the agent loops
over tool calls against the cached, chunked document and may only cite chunks a tool
actually showed it. The multi-agent reuses the same ReAct workers and toolbox. Every LLM
and tool call is a span, so latency, tokens and tool errors are visible per question.

### Evaluation datasets

`dolphinmind.eval` defines the benchmark format (one JSON object per line) and a
synthetic generator that plants invented facts into any long text at random
sentence boundaries, so answers can only come from the document:

```json
{"id": "moby-0001", "question": "In which town was the chief archivist of Thisgate born?",
 "answer": "Tuholm", "type": "multi_hop",
 "evidence": ["The chief archivist of Thisgate is Daendis Draemmork.", "Daendis Draemmork was born in Tuholm."],
 "doc_id": "moby", "metadata": {"bridge": "Daendis Draemmork", "depths": [0.2273, 0.048]}}
```

| Type | What it tests |
|------|---------------|
| `single_hop` | one planted sentence answers the question |
| `multi_hop` | two sentences linked by a bridge entity, planted independently |
| `numeric` | sum or difference of two planted quantities |
| `unanswerable` | the entity is mentioned but the fact never is; gold answer `"not found"` |
| `aggregate` | 3–6 mentions scattered through the text that must all be found and counted ("How many times did X travel to Y?") or summed ("How many crates of salt did the salt works of Z ship in total?"); opt-in with `--types` |

```bash
python -m dolphinmind.eval moby.txt pride.txt --out data/ -n 100   # data/moby.txt + data/moby.jsonl, ...
python -m dolphinmind.eval --haystack 20000 --out data/ --types single_hop,numeric --seed 1
```

Question types are balanced round-robin, generation is deterministic per `--seed`,
and every evidence string is checked to appear verbatim in the written document.

Two knobs make the benchmark harder (both off by default; default output is unchanged):
`--max-hops 3` turns half of the `multi_hop` questions into 3-hop chains ("In which town was
the teacher of the harbour master of Brenholm born?"), and `--confusers K` (0–3) plants K
near-miss facts per question that never answer it: the same relation about a similar-looking
entity (`Brenholm` / `Brengate`), another role of the same place, another animal of the same
person, a relative's birthplace, another season's figure. Every item's metadata records
`hops`, `confusers` and a `difficulty` of `easy` / `medium` / `hard` (one point per extra fact to
chain, one for unanswerable, one for planted near misses; 0 / 1 / 2+).

```bash
python -m dolphinmind.eval --haystack 20000 --out data/hard/ -n 60 --max-hops 3 --confusers 2
python -m dolphinmind.eval --haystack 20000 --out data/agg/ -n 40 \
    --types single_hop,multi_hop,numeric,unanswerable,aggregate --confusers 1
```

`aggregate` questions are always `hard` (every mention is a fact to combine); their near misses
are a relative's trip, a trip to a similar-named town, a similar place's shipment, or goods the
place received rather than shipped, so a reader that counts surface matches over-counts.
Load a dataset with `dolphinmind.eval.load_jsonl` (validates every line).

### Metrics

`dolphinmind.eval.metrics` scores each (system, question) pair and aggregates
with percentile-bootstrap 95% confidence intervals:

| Metric | Definition |
|--------|------------|
| `exact` | normalized match (case, punctuation, articles; `1,200.0` = `1200`) |
| `fuzzy` | gold appears as a whole-token span, or token F1 ≥ 0.8; numeric answers must state exactly one number, equal to gold |
| `f1` | SQuAD-style token F1 |
| `evidence_recall` | citation faithfulness: share of gold evidence found in the chunks the agent cited |
| `citation_precision` | share of cited chunks that contain any gold evidence |
| `seen_recall` | share of gold evidence in the text the model was shown, cited or not (CSV column, used by the error analysis) |
| `tool_calls`, `total_tokens`, `latency_s`, `cost_usd` | cost per question |

Unanswerable questions count as correct only when the system abstains
(`"not found"`, `"the document does not say"`, ...); abstaining on an answerable
question is always wrong.

```python
from dolphinmind.eval import format_summary, load_jsonl, score_agent_result, summarize

scores = [score_agent_result(item, agent.run(item.question), doc.chunks) for item in items]
print(format_summary(summarize(scores)))   # | group | n | exact | fuzzy | ... with [lo, hi] CIs
```

### Comparing systems

`run_agent_eval.py` runs four systems (plus the opt-in `bm25`, `hybrid` and `multi`) on a JSONL benchmark with the same chat
backend and the same context budget, then writes a per-question CSV and a markdown
summary (mean [95% bootstrap CI] per system, plus accuracy per question type and, when the
dataset records it, per `easy` / `medium` / `hard` difficulty with the question count; the CSV
carries a `difficulty` column):

| System | What the model sees |
|--------|---------------------|
| `truncation` | the first `top_k × chunk_size` words of the document |
| `rag` | plain RAG: fixed word windows (no overlap, sentence-blind), top-k by similarity, best first |
| `dolphinmind` | sentence-aware overlapping chunks, top-k, reassembled in document order |
| `bm25` | opt-in: same chunks and order as `dolphinmind`, ranked by BM25 keywords; needs no embedder |
| `hybrid` | opt-in: same again, semantic and BM25 rankings fused (RRF) |
| `react` | the DolphinAgent tool loop (`search_doc`, `grep`, `read_section`, `calculator`) with citations |
| `multi` | opt-in: planner → ReAct workers → verifier → synthesis (`MultiAgent`); several LLM calls per question |

```bash
python -m dolphinmind.eval --haystack 20000 --out data/ -n 40
python run_agent_eval.py data/haystack20000.jsonl --model gpt-4o-mini --prices 0.15,0.60
# -> results/agent_eval.csv (system x question), results/agent_eval.md (summary table)
#    and results/agent_eval.run.json (which backend and model produced the CSV)
```

The `.run.json` manifest records the backend (`openai`, `hf`, or the class name of an injected
backend such as `ScriptedLLM`), the model name, the endpoint host (never the key or full URL),
datasets, question count and settings, plus the invocation's spend: LLM calls, prompt and
completion tokens, whether (and for how many calls) tokens were estimated, and the cost when
`--prices` is given. `run_ablation.py` appends one record per invocation that added rows, since
its CSV is resumed across runs (an interrupted run is recorded too). `run_report.py` reads it to
tell real-model results from pipeline checks and to show what each CSV cost.

Each item's document is read from `<dataset dir>/<doc_id>.txt` (what the generator
writes) or `--doc book.txt`. Useful flags: `--systems dolphinmind,bm25,hybrid`,
`--types multi_hop`, `--limit 20`, `--top-k`, `--chunk-size`, `--max-steps`,
`--embedder hashing` (offline bag-of-words instead of MiniLM),
`--rerank cross-encoder|llm` with `--rerank-depth 20` (every retrieval system, including the
agents' `search_doc`, reads 20 candidates and keeps the top-k the reranker prefers; LLM
judge calls count towards each question's tokens), `--search-retriever semantic|bm25|hybrid`
(the ranking behind the agents' `search_doc`; `bm25` needs no embedder). For the single-pass
systems `evidence_recall` is retrieval recall (did the evidence reach the model?).
Tokens come from the API's reported usage, or are estimated at ~4 chars/token
(flagged in the summary) for local models and for servers whose responses omit `usage`;
backend errors count as wrong answers.

`--workers 8` evaluates up to eight questions at once against the backend (HTTP backends only;
a local `hf` model runs one at a time). Rows, their order, per-question token counts and the
`--max-errors` abort are the same as with one worker; only `latency_s` changes, since it is wall
time per question and includes waiting for a busy server. `run_ablation.py` takes the same flag
(questions within a cell run concurrently, cells one after another) and stays resumable.

`--repeats 5 --temperature 0.7` answers every question five times, each run with its own
sampling seed (`--sample-seed S` for the first, run r uses S + r; default 0) sent to the backend
as the OpenAI `seed` parameter. One run's CI only covers which questions were asked; with
repeats the summary's CIs resample questions and then runs within each question, `n` counts
questions, a `fuzzy run sd (min-max)` column shows how much per-run accuracy moves, and the
paired tests compare per-question means over the runs (paired bootstrap; McNemar needs 0/1
values). The CSV gets a `repeat` column. Servers that ignore `seed` still give independent
samples, just not reproducible ones; scripted test models give identical runs.

The summary ends with **paired significance tests** between the systems, since they answer
the same questions: overlapping CIs can hide a reliable per-question difference. For
accuracy (`exact`/`fuzzy`) the primary test is the exact McNemar test on the questions only
one system got right; every metric also gets a paired-bootstrap CI for the mean difference
`a - b` with its p-value. p-values are Holm-corrected for the number of comparisons.
`--baseline truncation` compares each system with one baseline instead of all pairs, and
`--sig-metric evidence_recall` (or `total_tokens`, `latency_s`, ...) tests another metric.
The same functions (`compare_systems`, `mcnemar_exact`, `paired_bootstrap` in
`dolphinmind.eval`) work on any per-question results.

### Ablations

`run_ablation.py` crosses chunk size, top-k, agent step budget, retriever and reranker with a
set of systems, and evaluates every cell on the same questions:

```bash
python run_ablation.py data/haystack20000.jsonl --systems retrieve,react \
    --chunk-sizes 128,256 --top-ks 3,5 --max-steps 4,8 --retrievers bm25,hybrid --rerankers none,llm \
    --embedder hashing --model gpt-4o-mini
# -> results/ablation.csv (cell x question, appended as it runs) and results/ablation.md
python run_ablation.py ... --dry-run   # list the cells and the number of evaluations first
```

Each system varies only along the axes that affect it (truncation: chunk size × top-k;
`retrieve`, the single-pass pipeline: plus retriever and reranker; `react` / `multi`: chunk size,
step budget, retriever and reranker, since the agent picks `k` per `search_doc` call), so
the grid is deduplicated before anything runs and chunk embeddings are shared between cells
with the same chunking. Overlap is `--overlap-ratio` × chunk size (default 0.25). Rows are
written as each question finishes: after an interruption or a backend abort, rerunning the
same command resumes where it stopped and retries failed questions (`--fresh` starts over);
`--workers N` runs N questions of a cell at a time without changing that.
The markdown table has one row per cell with bootstrap 95% CIs; incomplete cells are marked.
A second table tests every cell against the best one on the same questions (McNemar /
paired bootstrap, Holm-corrected; `--sig-metric` picks the metric).

Saved results can be re-tested without rerunning any model:

```bash
python run_significance.py results/agent_eval.csv --baseline truncation   # each system vs truncation
python run_significance.py results/ablation.csv --metric evidence_recall  # each cell vs the best cell
```

### Error analysis

`run_error_analysis.py` puts every wrong answer of a saved eval or ablation CSV into exactly
one category (the first that applies) and prints the breakdown per system or ablation cell.
`run_agent_eval.py` includes the per-system table in its summary:

| Category | The answer is wrong because |
|----------|-----------------------------|
| `backend_error` | the model call failed |
| `format_error` | the agent kept replying with something other than a JSON action |
| `hallucinated_citation` | it answered citing a chunk id no tool had shown it |
| `false_answer` | it answered an unanswerable question |
| `retrieval_miss` | some gold evidence never reached the model |
| `wrong_abstention` | all the evidence was shown, but it said "not found" |
| `wrong_answer` | all the evidence was shown, and it still answered wrongly |

```bash
python run_error_analysis.py results/agent_eval.csv --by-type --examples 3
python run_error_analysis.py results/ablation.csv --out results/errors.csv   # wrong rows + error_type, for reading by hand
```

The rules use only what the run recorded (no judge model). For that, result CSVs carry
`seen_recall` (share of the evidence in the text shown to the model, cited or not),
`dropped_citations` and `stopped`. In older files without these columns, hallucinated citations and
format errors can't be told apart, and an agent error is `unclassified` unless all the evidence was cited.

### Charts

`run_charts.py` draws two charts from a saved eval or ablation CSV, each with 95% bootstrap CIs:
**accuracy vs mean tokens per question** (one point per system or ablation cell, log-scale tokens,
the Pareto front filled and joined: nothing else is both cheaper and at least as accurate) and
**accuracy by question type** (grouped bars). The plotted numbers are written next to each image
as CSV. matplotlib is optional (`pip install matplotlib`): without it only the data CSVs are written.

```bash
python run_charts.py results/agent_eval.csv                       # -> results/charts/accuracy_vs_tokens.png, ...
python run_charts.py results/ablation.csv --out-dir figs --format svg --metric exact
python run_agent_eval.py data/haystack20000.jsonl --charts         # or draw them right after a run
python run_ablation.py data/haystack20000.jsonl --charts figs --chart-format svg
```

With `--charts`, the runners plot `--sig-metric` when it is an accuracy (`exact`, `fuzzy`, `f1`,
`evidence_recall`) and `fuzzy` otherwise; the ablation charts cover the same cells and questions
as its summary table. The charts show whatever the CSV holds: runs with a scripted or fake model
only show that the pipeline works, so label them as such wherever they appear.

### Report

`run_report.py` turns saved results into a `REPORT.md`: a setup table (backend, model and recorded
spend per CSV, with estimated token counts marked and listed under limitations),
then per eval or ablation CSV the overall table with 95% bootstrap CIs, accuracy by question type
and difficulty, wrong answers by cause, paired significance (all pairs, `--baseline`, or each
ablation cell against the best one) and the two charts, followed by limitations and a
*Still to run* checklist. A CSV from `--repeats N` is summarised per question: `n` counts
questions, CIs resample questions and runs, a `run sd` column shows the run-to-run spread and the
paired tests use per-question means over the runs (`run_significance.py` averages runs the same way).

```bash
python run_report.py results/agent_eval.csv results/ablation.csv   # -> REPORT.md + report_figures/
python run_report.py                                                # no CSVs: the template (REPORT.md in this repo)
```

The report never presents scripted numbers as results. A CSV counts as a real-model run only
when its `.run.json` manifest shows a real backend (`openai` / `hf`) with a model name for every
run behind it; otherwise its section is marked **needs real-model run**, the status line says the
report is not final, and *Still to run* lists the command that redoes it with the same datasets
and systems (or grid). For older CSVs without a manifest, `--model NAME` states which model
produced them; the report shows that as your claim. `--no-figures` skips the charts,
`--metric exact` judges correctness by exact match. [`REPORT.md`](REPORT.md) in this repository
is the template: no real-model runs have been recorded yet.

## Project structure

```
dolphinmind/
  retrieval.py     # sentence-aware chunking + semantic (FAISS), BM25 and hybrid retrievers
  rerank.py        # cross-encoder / LLM rerankers and the retrieve-many-then-rerank wrapper
  models.py        # Qwen2.5-3B / SmolLM3-3B (YaRN) loading and generation
  evaluation.py    # needles, haystack builder, scoring, Cohen's d
  loaders.py       # Markdown / HTML / PDF (optional pypdf) -> sections with titles and pages
  index_store.py   # persistent content-addressed cache of chunk embeddings and loaded documents
  agent/           # DolphinAgent: LLM backends, tools, ReAct loop with citations,
                   # parallel planner/worker/verifier multi-agent, token/cost budgets,
                   # tracing (in-memory spans + OpenTelemetry export), follow-up rewriting
                   # and conversation sessions, CLI
  server/          # FastAPI service: document + response caches, /ask, SSE /ask/stream, sessions, /traces, auth/limits, JSON logs
  eval/            # benchmark JSONL schema, synthetic question generator, metrics + bootstrap CIs,
                   # paired significance tests, error analysis, charts, system comparison runner, ablation grid,
                   # run manifests and the REPORT.md generator
run_benchmark.py   # reproduces the results table
run_agent_eval.py  # truncation vs plain RAG vs DolphinMind vs ReAct agent -> CSV + summary
run_ablation.py    # resumable grid over chunk size, top-k, steps, retriever, reranker -> CSV + table
run_significance.py # paired McNemar / bootstrap tests from a saved eval or ablation CSV
run_error_analysis.py # why wrong answers were wrong, from a saved eval or ablation CSV
run_charts.py      # accuracy-vs-tokens and accuracy-by-type charts (matplotlib optional) from a saved CSV
run_report.py      # REPORT.md from eval + ablation CSVs, marking sections that still need a real-model run
REPORT.md          # the generated report template (no real-model runs recorded yet)
Dockerfile         # CPU-only image of the HTTP service (requirements-server.txt)
tests/             # GPU-free unit tests (pytest)
notebooks/
  01_load_model_and_profile.ipynb
  02_baseline_comparison.ipynb    # truncation, naive chunking, DolphinMind
  03_rlm_and_more_methods.ipynb   # RLM tools, map-reduce, hierarchical
  04_final_evaluation.ipynb
  05_benchmark.ipynb              # full needle-in-a-haystack evaluation
  rlm_core.ipynb                  # recursive LM tool loop
  DolphinMind_demo.ipynb          # Gradio demo
```

## Development

```bash
pip install -r requirements-dev.txt   # or: pip install -e ".[dev]"
pytest
ruff check .                          # pyflakes, pycodestyle, bugbear; settings in pyproject.toml
mypy                                  # type-checks dolphinmind/
```

The tests need no GPU, API key or model download; GitHub Actions runs them on Python 3.10
and 3.13 for every push to `main` and every pull request, plus a lint job (ruff, mypy, and a
`pip install .` that checks the console scripts start) (`.github/workflows/tests.yml`).

> **Note on token counts:** the table above comes from `05_benchmark.ipynb`, which logged a fixed 3,500 / 4,000 tokens for DolphinMind / Truncated rather than measuring them. `run_benchmark.py` records the actual prompt length per query.

## License

MIT, see [LICENSE](LICENSE).
