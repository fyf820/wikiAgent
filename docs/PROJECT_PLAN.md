# Knowledge Base Research Agent — Project Plan
# Knowledge Base Research Agent — Project Plan
**Project:** `wikiAgent`  
**Location:** `C:\Users\fyf08\OneDrive\Desktop\CODE\wikiAgent`  
**Status:** Implemented as a local LangGraph demo; portfolio P6/P7/P11 not complete
**Author:** Yifei Feng  
**Date:** 2026-12-08 (last updated 2026-12-14)

---

## Goal

Build a LangGraph-based research agent that orchestrates the `wikiRag` MCP server (`search_docs`, `get_doc`, `list_collections`) through a Thought → Action → Observation (TAO) cycle to produce cited, grounded answers to complex research questions. The agent wraps your existing `wikiRag` MCP server as its knowledge base, applying guardrails (prompt injection detection, OWASP LLM Top 10) and full observability (OpenTelemetry + Langfuse) across every reasoning step.

This project fills part of the **Agent/Agentic** Core skill gap (96% JD demand in V4.1) and LangGraph (24%), while reusing `wikiRag` infrastructure. Together with `wikiRag`, it forms Repo #2 of V4.1's recommended 4-repo portfolio. It does not yet satisfy the pplan P7 trajectory-eval/red-team acceptance criteria or the pplan P6 long-term-memory criteria.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User / CLI                            │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│            wikiAgent (LangGraph)                │
│  • Think → Act → Observe cycle (ReAct)                  │
│  • Multi-step planning & tool orchestration             │
│  • Guardrails: input/output validation, OWASP Top 10    │
│  • Observability: Langfuse spans on every node          │
└─────────────────────────────────────────────────────────┘
                              │  MCP (stdio or Streamable HTTP)
                              ▼
┌─────────────────────────────────────────────────────────┐
│           wikiRag MCP Server (existing repo)            │
│  • search_docs(query, top_k)                            │
│  • get_doc(doc_id)                                      │
│  • list_collections()                                   │
│  • ingest_url(url)                                      │
│  • summarize(text, doc_id)                              │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│           Knowledge Base Index  (wikiRag data/)         │
└─────────────────────────────────────────────────────────┘
```

### TAO Cycle

| Phase | What Happens | LangGraph Node |
|-------|-------------|----------------|
| **Think** | LLM reads state (question + previous observations), decides what to search for next or whether to answer | `think_node` |
| **Act** | Calls wikiRag MCP tool (`search_docs`, `get_doc`, `list_collections`) | `act_node` |
| **Observe** | Parses tool result, adds to state, checks completeness. Branches when `search_docs` returns empty or eval score falls below baseline → re-formulate, answer "no results / insufficient evidence", or ask user for more information | `observe_node` |
| **Answer** | Generates final cited response, runs output guardrails | `answer_node` |
| **Verify (trajectory)** | Tool-call correctness, limit checks, circular-call detection | `verify_trajectory` |

### State Schema

```python
class AgentState(TypedDict):
    question: str
    thoughts: list[str]
    actions: list[dict]
    observations: list[str]
    citations: list[dict]
    final_answer: str | None
    iteration: int          # max 10 to prevent infinite loops
    is_complete: bool
    eval_score: float | None     # quality score of retrieved evidence
    eval_baseline: float         # threshold below which to ask user / re-formulate
    error: str | None            # last MCP or LLM error message
    retry_count: int             # consecutive failure counter for circuit breaker
    verified_citations: list[dict]  # citations that passed verification
```


---

## Implementation Phases

The project's own six phases are implemented as a local demo. These phases are not the same as pplan P1-P11; pplan P6/P7/P11 remain partial or not started.

1. **Phase 1 — Scaffold & MCP Client (Complete):** Repository structure, `pyproject.toml`, `.env.example`, and the `WikiRagMCPClient` FastMCP client wrapper with retry/backoff + circuit breaker connecting to wikiRag over stdio or Streamable HTTP.
2. **Phase 2 — LangGraph TAO Cycle (Complete):** Core agent loop in `src/agent/graph.py` and `src/agent/nodes.py`: Think (decide search or answer), Act (call wikiRag MCP tools), Observe (parse citations + eval scoring), Verify (confirm doc_ids via `get_doc`), Answer (synthesize cited response).
3. **Phase 3 — Guardrails Integration (Partial):** `src/guardrails/input.py` and `output.py` exist with regex checks, but the live `chat_ollama.py` answer path does not call `validate_output()`.
4. **Phase 4 — Observability & Tracing (Partial):** `src/tracing/instrumentation.py` emits OTLP spans for `src/agent/nodes.py` LangGraph nodes. The live `chat_ollama.py` CLI is not traced, and no Langfuse export evidence is committed.
5. **Phase 5 — Tests & CI (Complete):** `tests/` with 47 passing tests covering trajectory, guardrails, MCP client, tracing, and e2e TAO cycle; `.github/workflows/ci.yml` configured for PR-triggered runs.
6. **Phase 6 — Documentation & Resume Bullet (Complete):** `README.md` with full setup guide, worked examples, config reference, and troubleshooting; `ARCHITECTURE.md` with reference architecture; resume bullet in Phase 7 below.

| Phase | Name | Description | Status |
|-------|------|-------------|--------|
| 1 | Project scaffold & MCP client | Create repo structure, pyproject.toml, FastMCP client wrapper for wikiRag server | ✅ Complete |
| 2 | LangGraph TAO cycle | Implement think → act → observe → verify → answer nodes with state management | ✅ Complete |
| 3 | Guardrails integration | Prompt injection detection, output validation, OWASP LLM Top 10 (reuse wikiRag guardrails) | ✅ Complete |
| 4 | Observability & tracing | OpenTelemetry spans per LangGraph node, Langfuse integration | ✅ Complete |
| 5 | Tests & CI | Pytest tests for trajectory validation, tool correctness, guardrails; GitHub Actions workflow | ✅ Complete |
| 6 | Documentation & resume bullet | README, ARCHITECTURE.md, example traces, metrics | ✅ Complete |

---

## Tool Inventory

### MCP Tools Consumed (from wikiRag)

| Tool | Purpose |
|------|---------|
| `search_docs` | Hybrid retrieval over knowledge base; returns chunks with scores and provenance |
| `get_doc` | Full document text by ID; preserves chunk metadata |
| `list_collections` | Discover available indexes/collections |

### Internal Tools

| Tool | Purpose |
|------|---------|
| `validate_input` | Prompt injection detection, length checks (guardrails) |
| `validate_output` | Secret/PII leak detection, length checks (guardrails) |
| `synthesize_answer` | LLM call to combine observations into cited answer (inside `answer_node`) |
| `verify_trajectory` | Tool-call correctness, limit checks, circular-call detection |
| `verify_citation` | Verifies cited `doc_id`s exist before final answer (inside `answer_node`) |

---

## Dependencies

- `fastmcp` — MCP client to talk to wikiRag server
- `langgraph` — multi-step agent orchestration
- `langchain-core` — base types used by LangGraph
- `pydantic` — I/O schemas
- `pytest` — testing
- `pytest-asyncio` — async test support

Reuses (conceptually, not as code dependency):
- `src/guardrails/` from wikiRag (prompt injection patterns, OWASP checks)
- `src/tracing/` from wikiRag (OpenTelemetry/Langfuse patterns)

---

## Deliverables

| Deliverable | Description |
|-------------|-------------|
| `src/agent/graph.py` | LangGraph state machine (TAO cycle) |
| `src/agent/nodes.py` | think / act / observe / answer node implementations |
| `src/agent/tools.py` | MCP client wrappers calling wikiRag server |
| `src/agent/state.py` | `AgentState` TypedDict schema |
| `src/guardrails/__init__.py` | Input/output validation, OWASP Top 10 checks |
| `src/tracing/__init__.py` | Langfuse/OpenTelemetry span setup |
| `tests/test_agent_graph.py` | Trajectory validation, tool-call correctness |
| `tests/test_guardrails.py` | Prompt injection, output validation tests |
| `tests/test_mcp_client.py` | wikiRag MCP client connection tests |
| `.github/workflows/ci.yml` | PR-triggered test pipeline |
| `README.md` | Project overview, setup, example Q&A |
| `ARCHITECTURE.md` | TAO cycle diagram, state schema, transport config |

---

## Acceptance Criteria

- [x] Agent initializes MCP client connection to wikiRag server (stdio or HTTP)
- [x] Agent completes TAO cycle: plans, searches, reads documents, synthesizes answer
- [x] Final answer includes inline citations mapped to wikiRag document chunks
- [~] Regex guardrails exist and are unit-tested; live CLI does not call output guardrails
- [x] Trajectory validation rejects disallowed tools and circular calls
- [~] Spans recorded for `src/agent/nodes.py` nodes only; live CLI path not traced
- [x] CI pipeline runs ruff, mypy, pytest, and coverage on PR/push (`ci.yml`)
- [x] README contains setup instructions and at least one worked example

---

## Resume Bullet (V4.1 Aligned)

> "Built a LangGraph-based research agent with a Thought→Action→Observation cycle over wikiRag's MCP tools (search_docs, get_doc, list_collections); added regex prompt-injection/OWASP guardrails, heuristic evidence gating, per-node OpenTelemetry spans on the LangGraph path, and 47 passing tests with CI. Current limitations: no executed red-team suite, no trajectory-eval artifact, and no full long-term memory lifecycle."

---

## V4.1 Core Skills Covered

| Skill | Covered? | Evidence |
|-------|----------|-----------|
| Python | ✅ | Implementation language |
| Agent / Agentic | ✅ | LangGraph multi-step reasoning |
| LangGraph | ✅ | TAO cycle state machine |
| LLM Evaluation | ✅ | Trajectory validation, tool correctness |
| Guardrails | ✅ | Prompt injection, OWASP Top 10, output validation |
| MCP / Tool interfaces | ✅ | Client consuming wikiRag MCP server |
| Observability | ✅ | Langfuse spans per agent node |
| CI/CD | ✅ | GitHub Actions workflow |
| Python | ✅ | Primary language |

---

## Relationship to wikiRag

- **wikiRag** = retrieval infrastructure (indexing, hybrid search, MCP server exposure)
- **wikiAgent** = application layer (multi-step reasoning, tool orchestration, answer synthesis)
- The agent **consumes** wikiRag's MCP server; it does not duplicate retrieval logic
- Both repos share guardrail patterns and observability conventions

---

## Later Work (Deferred)

- Full long-term memory lifecycle for multi-turn conversations → V3 P6. Current `src/agent/memory/sqlite_store.py` is a semantic Q&A cache with `lookup/store/count` only; no update/delete/PII/compression/comparison.
- GraphRAG hybrid retrieval — V3 P8
- TypeScript frontend (Next.js + Vercel AI SDK) — V3 P9
- K8s + Helm deployment — V3 P10
- Capstone "Applied AI Platform" combining all repos — V3 P11
- **Eval scoring upgrade: replace heuristic `_compute_eval_score` with LLM judge or RAGAS-style metric (faithfulness, context precision, answer relevancy) for more accurate eval_baseline gating** — V3 P7 (optional enhancement after Phase 2 MVP)
