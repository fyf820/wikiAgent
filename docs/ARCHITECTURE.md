# wikiAgent — Architecture

> Reference architecture for the LangGraph-based Knowledge Base Research Agent described in `PROJECT_PLAN.md`.
> The repository's own six demo phases are implemented. pplan P6/P7/P11 are not complete; see `PROJECT_PLAN.md`.
> The agent runs end-to-end against the wikiRag MCP server and a local Ollama model.

---

## 1. Project Overview

**Project:** `wikiAgent`  
**Location:** `C:\Users\fyf08\OneDrive\Desktop\CODE\wikiAgent`  
**Status:** Implemented as a local demo (all 6 repo phases complete; pplan P6/P7/P11 not complete)
**Primary language:** Python  
**Author:** Yifei Feng  
**Date:** 2026-12-08 (last updated 2026-12-14)

### Goal

Build a LangGraph-based research agent that orchestrates the `wikiRag` MCP server (`search_docs`, `get_doc`, `list_collections`) through a Thought → Action → Observation (TAO) cycle to produce cited, grounded answers to complex research questions. The agent wraps your existing `wikiRag` MCP server as its knowledge base, applying guardrails (prompt injection detection, OWASP LLM Top 10) and full observability (OpenTelemetry + Langfuse) across every reasoning step.

### Scope (in / out)

| In Scope | Out of Scope (deferred) |
|----------|-------------------------|
| LangGraph TAO cycle (think → act → observe → answer) | Long-term memory (Mem0 + pgvector) |
| FastMCP client for wikiRag server (stdio or Streamable HTTP) | GraphRAG hybrid retrieval |
| Input/output guardrails (prompt injection, OWASP Top 10, PII/secret leak) | TypeScript frontend (Next.js + Vercel AI SDK) |
| OpenTelemetry spans per node → Langfuse | K8s + Helm deployment |
| Pytest + GitHub Actions CI | Capstone "Applied AI Platform" |

---

## 2. System Architecture

### High-level data flow

```text
┌─────────────────────────────────────────────────────────────────┐
│                         User / CLI                              │
└─────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│              wikiAgent (LangGraph)                      │
│  • Think → Act → Observe cycle (ReAct)                          │
│  • Multi-step planning & tool orchestration                     │
│  • Guardrails: input/output validation, OWASP Top 10            │
│  • Observability: Langfuse spans on every node                  │
└─────────────────────────────────────────────────────────────────┘
                                 │  MCP (stdio or Streamable HTTP)
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│             wikiRag MCP Server (existing repo)                  │
│  • search_docs(query, top_k)                                    │
│  • get_doc(doc_id)                                              │
│  • list_collections()                                           │
│  • ingest_url(url)                                              │
│  • summarize(text, doc_id)                                      │
└─────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│           Knowledge Base Index  (wikiRag data/)                 │
└─────────────────────────────────────────────────────────────────┘
```

### TAO Cycle

| Phase | What Happens | LangGraph Node | Implementation |
|-------|-------------|----------------|----------------|
| **Think** | LLM reads state (question + previous observations), decides what to search for next or whether to answer | `think_node` | `src/agent/nodes.py` — `think_node` (LLM via Ollama/OpenAI/Anthropic, or rule-based fallback via `USE_LLM`) |
| **Act** | Calls wikiRag MCP tool (`search_docs`, `get_doc`, `list_collections`) | `act_node` | `src/agent/nodes.py` — `act_node` (FastMCP client with retry/backoff + circuit breaker) |
| **Observe** | Parses tool result into citations, computes eval score, branches: below baseline → re-formulate (Think); no citations → re-formulate; sufficient → Verify | `observe_node` | `src/agent/nodes.py` → `observe_node` (placeholder `doc_{n}` IDs + heuristic eval scoring; real doc-ID parsing exists only in `chat_ollama.py`) |
| **Verify** | Confirms cited `doc_id`s exist via `get_doc` before final answer | `verify_node` | `src/agent/nodes.py` — `verify_node` (MCP `isError` treated as failure; unverified citations dropped) |
| **Answer** | Generates final cited response, runs output guardrails | `answer_node` | `src/agent/nodes.py` — `answer_node` (LLM or rule-based synthesis + output guardrails) |

### State Schema

```python
# Location: src/agent/state.py
from typing import TypedDict, Optional, List


class AgentState(TypedDict):
    question: str
    thoughts: List[str]
    actions: List[dict]
    observations: List[str]
    citations: List[dict]
    final_answer: Optional[str]
    iteration: int          # max MAX_ITERATIONS to prevent infinite loops
    is_complete: bool
    eval_score: Optional[float]     # quality score of retrieved evidence
    eval_baseline: float            # threshold below which to re-formulate
    error: Optional[str]            # last MCP or LLM error message
    retry_count: int                # consecutive failure counter for circuit breaker
    verified_citations: List[dict]  # citations that passed verification
    # Guardrails fields
    input_valid: bool
    input_reason: Optional[str]
    output_valid: Optional[bool]
    output_reason: Optional[str]
    guardrail_blocks: int
```

---

## 3. Component Architecture

| Component | Responsibility | Owner / file | Depends on |
|-----------|---------------|--------------|------------|
| MCP client wrapper | Connects to wikiRag server; exposes `search_docs`, `get_doc`, `list_collections` as callable tools. Includes retry/backoff + circuit breaker for server downtime | `src/agent/tools.py` | wikiRag MCP server (existing) |
| LangGraph graph | Wires TAO nodes into a state machine with conditional edges (think → act/answer, act → observe, observe → think/verify/answer) | `src/agent/graph.py` | `src/agent/nodes.py`, `src/agent/state.py` |
| Agent nodes | `think`, `act`, `observe`, `verify`, `answer` implementations; `verify_trajectory` trajectory validation | `src/agent/nodes.py` | `src/agent/tools.py`, `src/guardrails/`, `src/tracing/` |
| Citation verification | Verifies cited `doc_id`s exist and chunks are attributable before final answer | `src/agent/nodes.py` — `verify_node` | `src/agent/tools.py` |
| Guardrails | Prompt injection detection (input), OWASP Top 10 + PII/secret leak detection (output) | `src/guardrails/__init__.py` | Reuses patterns from `wikiRag/src/guardrails/` |
| Tracing | OpenTelemetry span setup per LangGraph node, exported to Langfuse | `src/tracing/__init__.py` | Reuses patterns from `wikiRag/src/tracing/` |
| Config / env | Runtime configuration (MCP transport, Langfuse keys, model settings, eval baseline, top_k) | `.env`, `pyproject.toml` | — |
| Tests | Trajectory validation, tool correctness, guardrails, MCP client connection | `tests/` | All source components |
| CI | GitHub Actions workflow running tests on PR | `.github/workflows/ci.yml` | `tests/` |

### Component boundaries

- **Agent does not duplicate retrieval logic.** It consumes wikiRag's MCP server only.
- **Guardrails exist on both sides in `src/agent/nodes.py`**; the separate live CLI path validates input but does not call output validation.
- **Observability wraps each LangGraph node in `src/agent/nodes.py`**; the live CLI path is not traced. OTLP/Langfuse export is configurable, but no export evidence is committed in this repo.

### Resilience & failure handling (design notes)

| Situation | Planned behavior |
|-----------|-----------------|
| wikiRag MCP server down / unreachable | `tools.py` circuit breaker + retry/backoff; `error` and `retry_count` tracked in state |
| Consecutive MCP failures exceed threshold | Circuit breaker opens; agent answers with best-effort or graceful failure |
| LLM Think/Answer call fails | Retry with backoff; record `error` in state; surface to user if unresolved |
| `iteration` hits `MAX_ITERATIONS` (10) | Stop loop; answer with best available evidence or "insufficient information" |
| `eval_score` below `EVAL_BASELINE` | Branch to re-formulate, answer "insufficient evidence", or ask user (human-in-the-loop) |
| Cited `doc_id` not found in wikiRag | Citation verification drops the unverified citation before final answer |

### Eval Baseline Source

The `EVAL_BASELINE=0.60` default is derived from the sibling `ragAgent` project's Phase 5 evaluation baselines (50-case golden set, Ollama `qwen2.5:3b` judge, `nomic-embed-text`, measured 2026-12-06):

| Metric | Baseline | Source scope | Provisional? |
|--------|----------|--------------|--------------|
| Faithfulness (RAGAS) | 0.598 | 50 cases | Yes |
| Answer Relevancy (RAGAS) | 0.685 | 50 cases | Yes |
| Answer Completeness (DeepEval GEval) | 0.162 | 50 cases | Yes |
| Context Precision | 0.425 | first 10 cases only | Yes |
| Context Recall | 1.000 | first 10 cases only | Yes |
| Citation Support | 0.200 | first 10 cases only | Yes |

The wikiAgent's `eval_baseline` gates **retrieved evidence quality** before the agent commits to an answer — most closely analogous to context precision / faithfulness on retrieved chunks. `0.60` sits above the ragAgent faithfulness CI floor (≥ 0.548) and below its answer-relevancy CI floor (≥ 0.615), chosen as a conservative starting point for "evidence is good enough to answer, else ask the user."

> **Tune after Phase 2.** Run the agent against your wikiRag index, measure actual `eval_score` per turn, and adjust `EVAL_BASELINE` upward if too many low-quality answers slip through, or downward if the agent asks the user too often. The baseline is not an industry-standard threshold — it is a provisional regression guard, matching ragAgent's CI philosophy (baseline-relative, not an arbitrary 0.70 floor).

Source: `C:\Users\fyf08\OneDrive\Desktop\CODE\ragAgent\evals\baseline_scores.json` and `C:\Users\fyf08\OneDrive\Desktop\CODE\ragAgent\README.md` (§RAG quality evaluation).

---

## 4. Setup & Environment (Template)

### 4.1 Prerequisites (all met)

- [x] Python 3.12
- [x] `wikiRag` MCP server running locally (Streamable HTTP endpoint at `http://localhost:8000/mcp`)
- [x] Ollama running with `qwen2.5:7b` at `http://localhost:11434`
- [x] Langfuse account (for observability export) — optional; tracing runs as no-op when not configured

### 4.2 Repository structure (implemented)

```text
wikiAgent/
├── .github/
│   └── workflows/
│       └── ci.yml                # Phase 5: PR-triggered test pipeline
├── .env.example                  # Copy to .env at setup; never commit real .env
├── pyproject.toml                # dependencies + project metadata
├── README.md                     # overview, setup, example Q&A, troubleshooting
├── ARCHITECTURE.md               # This file
├── src/
│   ├── __init__.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── state.py              # AgentState TypedDict schema
│   │   ├── graph.py              # LangGraph state machine (TAO cycle)
│   │   ├── nodes.py              # think / act / observe / answer nodes
│   │   └── tools.py              # FastMCP client wrappers for wikiRag
│   ├── guardrails/
│   │   ├── __init__.py           # input/output validation, OWASP Top 10
│   │   ├── input.py              # prompt injection detection, length checks
│   │   └── output.py             # secret/PII leak detection, length checks
│   └── tracing/
│       ├── __init__.py           # Langfuse/OpenTelemetry span setup
│       └── instrumentation.py    # per-node span decorators/wrappers
└── tests/
    ├── __init__.py
    ├── test_agent_graph.py       # trajectory validation, tool-call correctness
    ├── test_e2e_tao_cycle.py     # end-to-end TAO cycle tests
    ├── test_guardrails.py        # prompt injection, output validation tests
    ├── test_guardrail_integration.py
    ├── test_mcp_client.py        # wikiRag MCP client connection tests
    ├── test_tracing.py           # tracing tests
    └── conftest.py
```

### 4.3 Environment variables (`.env.example`)

```ini
# MCP transport to wikiRag server
WIKIRAG_MCP_TRANSPORT=streamable_http # stdio | streamable_http
WIKIRAG_MCP_COMMAND=python           # for stdio: command to launch wikiRag server
WIKIRAG_MCP_ARGS=-m src.mcp_server.server  # for stdio: args (run from ragAgent repo root)
WIKIRAG_MCP_URL=http://localhost:8000/mcp  # for streamable_http

# LLM
LLM_PROVIDER=ollama                  # ollama | openai | anthropic
LLM_MODEL=qwen2.5:7b                 # ollama: qwen2.5:7b | openai: gpt-4o-mini | anthropic: claude-3-haiku
LLM_API_KEY=                         # only needed for openai/anthropic
OLLAMA_HOST=http://localhost:11434   # ollama host (only for ollama provider)
LLM_TEMPERATURE=0.2                  # Think / Answer LLM temperature

# LLM usage mode
USE_LLM=false                        # true = use LLM for Think/Answer; false = rule-based (default)

# Agent limits
MAX_ITERATIONS=10
EVAL_BASELINE=0.60                   # minimum eval score for retrieved evidence (derived from ragAgent baseline)
SEARCH_TOP_K=5                       # chunks returned per search_docs call
MCP_TIMEOUT_S=30                     # timeout per wikiRag MCP call

# Observability (Langfuse + OpenTelemetry)
OTEL_TRACING_ENABLED=false           # true to export spans
OTEL_SERVICE_NAME=wikiAgent
OTEL_EXPORTER_OTLP_ENDPOINT=
OTEL_EXPORTER_OTLP_HEADERS=
```
LLM_TEMPERATURE=0.2          # Think / Answer LLM temperature
MCP_TIMEOUT_S=30             # timeout per wikiRag MCP call
```

### 4.4 Dependency template (`pyproject.toml`)

```toml
# Template location: pyproject.toml  (Phase 1)
# [project]
# name = "wikiAgent"
# version = "0.1.0"
# requires-python = ">=3.10"
# dependencies = [
#     "fastmcp",        # MCP client to talk to wikiRag server
#     "langgraph",      # multi-step agent orchestration
#     "langchain-core", # base types used by LangGraph
#     "pydantic",       # I/O schemas
# ]
# [project.optional-dependencies]
# dev = [
#     "pytest",             # testing
#     "pytest-asyncio",     # async test support
# ]
```

> Reuses (conceptually, not as code dependency): `src/guardrails/` and `src/tracing/` patterns from `wikiRag`.

---

## 5. Implementation Roadmap (Phases mapped to architecture)

The plan's six phases are placed directly against the components they implement:

| Phase | Name | Architecture position | Deliverable files | Entry criterion |
|-------|------|----------------------|-------------------|-----------------|
| **1** | Scaffold & MCP client | Repo root, `pyproject.toml`, `.env`, `src/agent/tools.py` | Repo structure + FastMCP client wrapper; no agent logic yet | `pyproject.toml` installs; `.env.example` present |
| **2** | LangGraph TAO cycle | `src/agent/state.py`, `src/agent/graph.py`, `src/agent/nodes.py` | think → act → observe → answer nodes with state management | Agent runs a single TAO turn end-to-end |
| **3** | Guardrails integration | `src/guardrails/__init__.py`, `input.py`, `output.py` | Prompt injection detection, output validation, OWASP Top 10 | Guardrails block injection + PII leaks |
| **4** | Observability & tracing | `src/tracing/__init__.py`, `instrumentation.py` | OpenTelemetry spans per LangGraph node → Langfuse | Spans recorded for every node |
| **5** | Tests & CI | `tests/`, `.github/workflows/ci.yml` | Pytest tests + GitHub Actions workflow | CI passes on PR |
| **6** | Documentation & resume bullet | `README.md`, `ARCHITECTURE.md` | Worked example + metrics | README has setup + example Q&A |

### Phase → component dependency order

```
Phase 1 (scaffold + MCP client)
    ↓
Phase 2 (TAO cycle: state, graph, nodes)
    ↓
Phase 3 (guardrails: input + output validation)
    ↓
Phase 4 (observability: tracing per node)
    ↓
Phase 5 (tests + CI)
    ↓
Phase 6 (docs + resume bullet)
```

---

## 6. Deliverables Checklist

| Deliverable | Description | Phase | Status |
|-------------|-------------|-------|--------|
| `src/agent/graph.py` | LangGraph state machine (TAO cycle) | 2 | ✅ Implemented |
| `src/agent/nodes.py` | think / act / observe / verify / answer node implementations | 2 | ✅ Implemented |
| `src/agent/tools.py` | MCP client wrappers calling wikiRag server | 1 | ✅ Implemented |
| `src/agent/state.py` | `AgentState` TypedDict schema (incl. eval_score, eval_baseline, error, retry_count) | 2 | ✅ Implemented |
| `src/guardrails/__init__.py` | Input/output validation, OWASP Top 10 checks | 3 | ✅ Implemented |
| `src/tracing/__init__.py` | Langfuse/OpenTelemetry span setup | 4 | ✅ Implemented |
| `tests/test_agent_graph.py` | Trajectory validation, tool-call correctness | 5 | ✅ Implemented |
| `tests/test_guardrails.py` | Prompt injection, output validation tests | 5 | ✅ Implemented |
| `tests/test_mcp_client.py` | wikiRag MCP client connection tests | 5 | ✅ Implemented |
| `.github/workflows/ci.yml` | PR-triggered test pipeline | 5 | ✅ Implemented |
| `README.md` | Project overview, setup, example Q&A | 6 | ✅ Implemented |
| `ARCHITECTURE.md` | TAO cycle diagram, state schema, transport config | 6 | ✅ This file |

---

## 7. Acceptance Criteria

- [x] Agent initializes MCP client connection to wikiRag server (stdio or HTTP)
- [x] Agent completes TAO cycle: plans, searches, reads documents, synthesizes answer
- [x] Final answer includes inline citations mapped to wikiRag document chunks
- [~] Regex guardrails exist and are unit-tested; live CLI does not call output guardrails
- [x] Trajectory validation rejects disallowed tools and circular calls
- [~] Spans recorded for `src/agent/nodes.py` nodes only; live CLI path not traced
- [x] CI pipeline runs ruff, mypy, pytest, and coverage on PR/push (`ci.yml`)
- [x] README contains setup instructions and at least one worked example

---

## 8. Relationship to wikiRag

- **wikiRag** = retrieval infrastructure (indexing, hybrid search, MCP server exposure)
- **wikiAgent** = application layer (multi-step reasoning, tool orchestration, answer synthesis)
- The agent **consumes** wikiRag's MCP server; it does not duplicate retrieval logic
- Both repos share guardrail patterns and observability conventions

---

## 9. Later Work (Deferred)

- Full long-term memory lifecycle for multi-turn conversations → V3 P6. Current `src/agent/memory/sqlite_store.py` is a semantic Q&A cache with `lookup/store/count` only.
- GraphRAG hybrid retrieval — V3 P8
- TypeScript frontend (Next.js + Vercel AI SDK) — V3 P9
- K8s + Helm deployment — V3 P10
- Capstone "Applied AI Platform" combining all repos — V3 P11
- **Human-in-the-loop: when RAG returns empty results OR when the eval score on retrieved evidence falls below a baseline threshold, pause the graph via LangGraph interrupt and ask the user for more information before continuing** — V3 P7 (recommended enhancement after Phase 2 MVP)
- **Eval scoring upgrade: replace heuristic `_compute_eval_score` in `src/agent/nodes.py` with LLM judge or RAGAS-style metric (faithfulness, context precision, answer relevancy) for more accurate eval_baseline gating** — V3 P8 (optional enhancement after Phase 2 MVP)

---

## 10. Implementation Status

The repository demo phases are implemented. This does not mean pplan P6/P7/P11 are complete.

| Phase | Deliverable | File | Status |
|-------|-------------|------|--------|
| 1 | Scaffold & MCP client | `src/agent/tools.py`, `pyproject.toml` | ✅ Implemented |
| 2 | LangGraph TAO cycle | `src/agent/state.py`, `graph.py`, `nodes.py` | ✅ Implemented |
| 3 | Guardrails integration | `src/guardrails/input.py`, `output.py` | ✅ Implemented |
| 4 | Observability & tracing | `src/tracing/instrumentation.py` | ✅ Implemented |
| 5 | Tests & CI | `tests/`, `.github/workflows/ci.yml` | ✅ Implemented |
| 6 | Documentation | `README.md`, `ARCHITECTURE.md` | ✅ Implemented |

> End of architecture document. All repository demo phases 1-6 are complete; pplan P6/P7/P11 remain partial or not started. See `PROJECT_PLAN.md` and the repository README for current status.
