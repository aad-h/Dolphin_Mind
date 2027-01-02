# DolphinAgent Roadmap

Turning DolphinMind (retrieval for small LMs) into **DolphinAgent**: a deployed, measured,
multi-agent research system over long documents.

**Goal by the end:** a live demo + a benchmark table + a written ablation study, so the
resume bullet can carry real numbers:

> Built a multi-agent long-document research system (planner/worker/verifier, 6 tools)
> achieving X% accuracy on a 400-question benchmark vs Y% for standard RAG at Z× lower
> cost; deployed with tracing and a streaming UI.

---

## Phase 1: Agent core (week 1)
- [x] `LLM` protocol so any backend plugs in (local Qwen, OpenAI/Anthropic API, test fakes)
- [x] Tool registry with typed args: `search_doc`, `grep`, `read_section`, `calculator`
- [x] ReAct loop with JSON tool calls, step budget, error recovery and full trace
- [x] Citations: every answer references chunk ids it actually read
- [x] Unit tests with a scripted fake LLM (no GPU)
- [x] API-model backend (OpenAI-compatible) so the agent runs fast while developing
- [x] `python -m dolphinmind.agent "question" --doc file.txt` CLI

## Phase 2: Evaluation harness (week 2): the part that stands out
- [ ] Benchmark of 200–400 questions over 3–5 long public-domain books:
      single-hop, multi-hop, numeric/aggregation, unanswerable
- [ ] Metrics: accuracy, citation faithfulness (is the claim in the cited chunk?),
      tokens & $ per question, latency, tool calls per question
- [x] Baselines: truncation, plain RAG, DolphinMind retrieval, single ReAct agent
- [x] `run_agent_eval.py` → CSV + summary table with bootstrap confidence intervals

## Phase 3: Multi-agent (week 3)
- [ ] Planner: decomposes question into sub-questions
- [x] Workers: research sub-questions in parallel (asyncio)
- [ ] Verifier: checks each claim against its cited chunk; retries or flags "not found"
- [ ] Compare single vs multi-agent on the benchmark (accuracy vs cost)

## Phase 4: Product (week 4)
- [x] FastAPI backend with streaming (SSE) of agent steps
- [ ] Small Next.js UI: upload doc, ask, watch tool calls live, click citations
- [x] Tracing (OpenTelemetry/Langfuse), response cache, per-query cost budget
- [ ] Deploy (Render/Fly for API, Vercel for UI) + public demo link in README

## Phase 5: Data science write-up (week 5)
- [ ] Ablations: chunk size, top-k, reranker on/off, small vs large model, step budget
- [ ] Error analysis: categorize 100 failures (retrieval miss, reasoning, hallucinated citation…)
- [ ] `REPORT.md` / blog post with charts and honest limitations
- [ ] Final README: architecture diagram, results table, demo GIF, resume-ready summary

---

### Interview talking points this creates
- **SWE:** tool runtime design, async multi-agent orchestration, streaming API, deployment
- **Product:** UX of trust (citations, "I don't know", live steps), cost/latency trade-offs
- **DS:** metric design, ablations, confidence intervals, failure taxonomy

---

## Scheduled backlog (worked top to bottom, 1–2 commits per session)

Each item must ship with GPU-free tests (use `ScriptedLLM` / mocked HTTP; no
API keys or downloads in tests), keep `pytest` green, and update the README if
user-visible. Tick the box in the same commit that finishes it.

- [x] 1. `OpenAICompatLLM` backend (`dolphinmind/agent/llm.py`): any OpenAI-compatible endpoint via `httpx`, key from `DOLPHIN_API_KEY` env var, retries + timeout, token usage tracking; tests with a mocked transport
- [x] 2. CLI: `python -m dolphinmind.agent "question" --doc book.txt [--backend scripted|openai|hf] [--trace]` printing the answer, citations and the step trace
- [x] 3. Eval dataset format + generator: JSONL schema (question, answer, type, evidence chunk text) and a synthetic generator for single-hop, multi-hop, numeric and unanswerable questions over long text
- [x] 4. Metrics (`dolphinmind/eval/metrics.py`): exact/fuzzy accuracy, citation faithfulness (answer evidence present in cited chunks), tool calls, tokens, latency; bootstrap 95% CIs
- [x] 5. `run_agent_eval.py`: compare truncation, plain RAG, DolphinMind retrieval and the ReAct agent on a dataset; CSV + markdown summary table
- [x] 6. Multi-agent: planner (decompose) → workers (research sub-questions) → verifier (check each claim against its cited chunk, retry or answer "not found")
- [x] 7. Run workers in parallel with `asyncio` + per-query token/cost budget enforcement
- [x] 8. FastAPI service: `POST /ask` and `GET /ask/stream` (SSE streaming each agent step), document upload, in-memory doc cache
- [x] 9. Single-page web UI (static HTML/JS served by FastAPI): upload doc, ask, watch tool calls stream live, click citations to highlight chunks
- [x] 10. Tracing (OpenTelemetry spans per LLM/tool call), response caching, Dockerfile, architecture diagram in README

## Scheduled backlog, round 2 (one item per session, 2–3 commits each)

Same rules as above: offline tests, green `pytest`, README updated if user-visible, box
ticked in the commit that finishes the item. Each commit is a self-contained step (feature,
wiring, docs/tests for a real gap); no filler commits.

- [x] 11. CI + hybrid retrieval: GitHub Actions test workflow; `BM25Retriever` and `HybridRetriever` (reciprocal rank fusion); `bm25` / `hybrid` systems in `run_agent_eval.py`
- [x] 12. Keyword search without downloads: BM25-backed `search_doc` as the default in the CLI and HTTP service when `--semantic` is off, hybrid when it is on; tool description matches the retriever in use
- [x] 13. Reranking: `Reranker` protocol, cross-encoder implementation (lazy import) and an LLM-scored one, retrieve-many-then-rerank wrapper, `--rerank` in the eval runner
- [x] 14. Ablation runner (`run_ablation.py`): grid over chunk size, top-k, step budget, retriever and reranker; one CSV plus a markdown table with CIs; resumable after an interruption
- [x] 15. Paired significance tests between systems (paired bootstrap / McNemar on the same questions) in the eval summary
- [x] 16. Error analysis: classify each wrong answer (retrieval miss, evidence seen but wrong answer, wrong abstention, hallucinated citation, backend error) from the eval rows; breakdown table per system
- [x] 17. Charts from eval and ablation CSVs (accuracy vs tokens, accuracy by question type), with matplotlib as an optional dependency
- [x] 18. Harder synthetic questions: 3-hop chains, distractor facts about similar entities, count/aggregate over many mentions; difficulty recorded in metadata and reported per level in the eval summary
- [x] 19. Multi-document support: a `Corpus` of documents with per-document citations, searchable from the toolbox, CLI and `/ask`
- [x] 20. Document loaders for Markdown, HTML and PDF (optional dependency) with section titles and page numbers kept for citations
- [x] 21. Persistent indexes: save/load chunks and embeddings on disk, content-addressed, reused by the CLI and the HTTP service
- [x] 22. Conversation support: follow-up questions rewritten into standalone ones using session history; `/ask` session ids and web UI thread view
- [x] 23. Service hardening: request size limits, per-client rate limiting, concurrency cap, optional bearer token from an environment variable, structured JSON logs
- [x] 24. Packaging: `pyproject.toml` with extras (`gpu`, `server`, `eval`, `dev`), console scripts, ruff + mypy in CI
- [x] 25. `REPORT.md` template generated from eval and ablation outputs (tables, charts, limitations), clearly marked where real-model runs are still needed

## Scheduled backlog, round 3 (one item per session, 2–3 commits each)

Same rules as rounds 1–2. Found by reviewing the harness after round 2: what the report still
cannot tell, where results are noisy or slow to get, and gaps between the eval and real use.

- [x] 26. Token and cost provenance: record whether token counts were estimated, plus total prompt/completion tokens and cost, in the run manifest; `run_report.py` flags estimated tokens and shows the spend per CSV
- [x] 27. Concurrent evaluation: `--workers N` in `run_agent_eval.py` / `run_ablation.py` (thread pool over questions, shared metered backend, row order and resumability unchanged, backend error limit still enforced)
- [x] 28. Repeated runs: `--repeats N` (with per-repeat seeds / temperature) and a report column for run-to-run spread, so CIs cover model variance as well as question sampling
- [ ] 29. LLM-as-judge grading (opt-in): a judge backend scores each answer against the gold answer and evidence; `judge` column next to `fuzzy`, agreement with fuzzy match reported; scripted judge in tests
- [ ] 30. Regression diff between two runs: `run_compare.py OLD.csv NEW.csv` listing per-question flips, paired significance of the change and a non-zero exit when accuracy drops significantly (for CI use)
- [ ] 31. Import existing QA sets from local files (SQuAD-style JSON, simple CSV) into the eval JSONL schema with evidence spans, so the harness runs on real questions; no downloads in tests
- [ ] 32. Durable service state: optional SQLite store for uploaded documents and conversation sessions so `dolphin-serve` survives restarts; same API, in-memory stays the default
