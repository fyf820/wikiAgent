# wikiAgent — Setup Architecture

> Template for implementing the LangGraph-based Knowledge Base Research Agent described in `PROJECT_PLAN.md`.
> This document is the **setup blueprint**. It defines repo layout, environment configuration, component
> boundaries, and the phased implementation roadmap. No runtime code is implemented here — only the structure
> into which the Phase 1–6 code will later be placed.

---

## 1. Project Overview

**Project:** `wikiAgent`  
**Location:** `C:\Users\fyf08\OneDrive\Desktop\CODE\researchAgent` (per `PROJECT_PLAN.md`)  
**Status:** Planned — architecture template only  
**Primary language:** Python  
**Author:** Yifei Feng  
**Date:** 2026-12-08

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

| Phase | What Happens | LangGraph Node | Implementation placeholder |
|-------|-------------|----------------|---------------------------|
| **Think** | LLM reads state (question + previous observations), decides what to search for next or whether to answer | `think_node` | `src/agent/nodes.py` — `think_node` |
| **Act** | Calls wikiRag MCP tool (`search_docs`, `get_doc`, `list_collections`) | `act_node` | `src/agent/nodes.py` — `act_node` |
| **Observe** | Parses tool result, adds to state, checks completeness. Branches when: (a) `search_docs` returns empty, or (b) the eval score on retrieved evidence falls below the baseline threshold → re-formulate query (loop to Think), answer "no results / insufficient evidence" (go to Answer), or **ask user for more information** (human-in-the-loop interrupt) | `observe_node` | `src/agent/nodes.py` — `observe_node` |
| **Answer** | Generates final cited response, runs output guardrails | `answer_node` | `src/agent/nodes.py` — `answer_node` |

> **Note on "ask user for more information":** The re-formulate and "no results / insufficient evidence" branches work inside the normal TAO loop (no user needed). The ask-user branch — whether triggered by empty results or by a sub-baseline eval score — requires LangGraph's **interrupt / break-point** mechanism so the graph can pause, wait for user input, then resume. That is deferred to a post-MVP enhancement (see Later Work) so Phase 2 ships the core loop first. A state field such as `eval_score: float | None` and `eval_baseline: float` should be added to `AgentState` when this is implemented.

### State Schema

```python
# Template location: src/agent/state.py
# from typing import TypedDict, Optional
#
# class AgentState(TypedDict):
#     question: str
#     thoughts: list[str]
#     actions: list[dict]
#     observations: list[str]
#     citations: list[dict]
#     final_answer: Optional[str]
#     iteration: int          # max 10 to prevent infinite loops
#     is_complete: bool
#     eval_score: Optional[float]     # quality score of retrieved evidence
#     eval_baseline: float            # threshold below which to ask user / re-formulate
#     error: Optional[str]            # last MCP or LLM error message
#     retry_count: int                # consecutive failure counter for circuit breaker
#     verified_citations: list[dict]  # citations that passed verification
```

---

## 3. Component Architecture

| Component | Responsibility | Owner / file template | Depends on |
|-----------|---------------|----------------------|------------|
| MCP client wrapper | Connects to wikiRag server; exposes `search_docs`, `get_doc`, `list_collections` as callable tools. Includes retry/backoff + circuit breaker for server downtime | `src/agent/tools.py` | wikiRag MCP server (existing) |
| LangGraph graph | Wires TAO nodes into a state machine with conditional edges (think → act/answer, act → observe, observe → think/answer/verify) | `src/agent/graph.py` | `src/agent/nodes.py`, `src/agent/state.py` |
| Agent nodes | `think`, `act`, `observe`, `answer` implementations; `verify_trajectory` trajectory validation | `src/agent/nodes.py` | `src/agent/tools.py`, `src/guardrails/`, `src/tracing/` |
| Citation verification | Verifies cited `doc_id`s exist and chunks are attributable before final answer | `src/agent/nodes.py` — `verify_node` (or inside `answer_node`) | `src/agent/tools.py` |
| Guardrails | Prompt injection detection (input), OWASP Top 10 + PII/secret leak detection (output) | `src/guardrails/__init__.py` | Reuses patterns from `wikiRag/src/guardrails/` |
| Tracing | OpenTelemetry span setup per LangGraph node, exported to Langfuse | `src/tracing/__init__.py` | Reuses patterns from `wikiRag/src/tracing/` |
| Structured logging | Local debug logging separate from OTel spans; configurable log level | `src/logging_config.py` (optional) | — |
| Config / env | Runtime configuration (MCP transport, Langfuse keys, model settings, eval baseline, top_k) | `.env`, `pyproject.toml` | — |
| Tests | Trajectory validation, tool correctness, guardrails, MCP client connection | `tests/` | All source components |
| CI | GitHub Actions workflow running tests on PR | `.github/workflows/ci.yml` | `tests/` |

### Component boundaries

- **Agent does not duplicate retrieval logic.** It consumes wikiRag's MCP server only.
- **Guardrails are applied on every turn** — input validation before the Think node, output validation before the final answer.
- **Observability wraps every node** — each LangGraph node emits an OpenTelemetry span linked to Langfuse.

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

### 4.1 Prerequisites (to verify at Phase 1)

- [ ] Python 3.10+
- [ ] `wikiRag` MCP server running locally (stdio or Streamable HTTP endpoint known)
- [ ] Langfuse account (for observability export) — optional but recommended
- [ ] LLM provider API key (for the Think/Answer LLM calls)

### 4.2 Repository structure template

```text
wikiAgent/
├── .github/
│   └── workflows/
│       └── ci.yml                # Phase 5: PR-triggered test pipeline
├── .env.example                  # Copy to .env at setup; never commit real .env
├── pyproject.toml                # Phase 1: dependencies + project metadata
├── README.md                     # Phase 6: overview, setup, example Q&A
├── ARCHITECTURE.md               # This file (Phase 6)
├── src/
│   ├── __init__.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── state.py              # AgentState TypedDict template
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
    ├── test_guardrails.py        # prompt injection, output validation
    └── test_mcp_client.py        # wikiRag MCP client connection tests
```

### 4.3 Environment variables template (`.env.example`)

```ini
# MCP transport to wikiRag server
WIKIRAG_MCP_TRANSPORT=stdio          # stdio | streamable_http
WIKIRAG_MCP_COMMAND=python           # for stdio: command to launch wikiRag server
WIKIRAG_MCP_ARGS=-m wikiRag.server   # for stdio: args
WIKIRAG_MCP_URL=http://localhost:8000/mcp  # for streamable_http

# LLM
LLM_PROVIDER=openai                  # or anthropic, etc.
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=your-api-key-here

# Observability (Langfuse + OpenTelemetry)
LANGFUSE_PUBLIC_KEY=your-public-key
LANGFUSE_SECRET_KEY=your-secret-key
LANGFUSE_HOST=https://cloud.langfuse.com
OTEL_EXPORTER_OTLP_ENDPOINT=https://cloud.langfuse.com/api/public/otel

# Agent limits
MAX_ITERATIONS=10
EVAL_BASELINE=0.60           # minimum eval score for retrieved evidence; below = ask user / re-formulate. Derived from ragAgent baseline (see Eval Baseline Source below); provisional, tune after Phase 2.
SEARCH_TOP_K=5               # chunks returned per search_docs call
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
| `src/agent/graph.py` | LangGraph state machine (TAO cycle) | 2 | ⬜ Template only |
| `src/agent/nodes.py` | think / act / observe / answer node implementations | 2 | ⬜ Template only |
| `src/agent/tools.py` | MCP client wrappers calling wikiRag server | 1 | ⬜ Template only |
| `src/agent/state.py` | `AgentState` TypedDict schema (incl. eval_score, eval_baseline, error, retry_count) | 2 | ⬜ Template only |
| `src/guardrails/__init__.py` | Input/output validation, OWASP Top 10 checks | 3 | ⬜ Template only |
| `src/tracing/__init__.py` | Langfuse/OpenTelemetry span setup | 4 | ⬜ Template only |
| `tests/test_agent_graph.py` | Trajectory validation, tool-call correctness | 5 | ⬜ Template only |
| `tests/test_guardrails.py` | Prompt injection, output validation tests | 5 | ⬜ Template only |
| `tests/test_mcp_client.py` | wikiRag MCP client connection tests | 5 | ⬜ Template only |
| `.github/workflows/ci.yml` | PR-triggered test pipeline | 5 | ⬜ Template only |
| `README.md` | Project overview, setup, example Q&A | 6 | ⬜ Template only |
| `ARCHITECTURE.md` | TAO cycle diagram, state schema, transport config | 6 | ✅ This file |

---

## 7. Acceptance Criteria

- [ ] Agent initializes MCP client connection to wikiRag server (stdio or HTTP)
- [ ] Agent completes TAO cycle: plans, searches, reads documents, synthesizes answer
- [ ] Final answer includes inline citations mapped to wikiRag document chunks
- [ ] Guardrails block prompt injection attempts and PII leaks in output
- [ ] Trajectory validation rejects disallowed tools and circular calls
- [ ] OpenTelemetry spans recorded for every LangGraph node
- [ ] CI pipeline runs tests on PR; fails below threshold
- [ ] README contains setup instructions and at least one worked example

---

## 8. Relationship to wikiRag

- **wikiRag** = retrieval infrastructure (indexing, hybrid search, MCP server exposure)
- **wikiAgent** = application layer (multi-step reasoning, tool orchestration, answer synthesis)
- The agent **consumes** wikiRag's MCP server; it does not duplicate retrieval logic
- Both repos share guardrail patterns and observability conventions

---

## 9. Later Work (Deferred)

- Long-term memory (Mem0 + pgvector) for multi-turn conversations — V3 P6
- GraphRAG hybrid retrieval — V3 P8
- TypeScript frontend (Next.js + Vercel AI SDK) — V3 P9
- K8s + Helm deployment — V3 P10
- Capstone "Applied AI Platform" combining all repos — V3 P11
- **Human-in-the-loop: when RAG returns empty results OR when the eval score on retrieved evidence falls below a baseline threshold, pause the graph via LangGraph interrupt and ask the user for more information before continuing** — V3 P7 (recommended enhancement after Phase 2 MVP)
- **Eval scoring upgrade: replace heuristic `_compute_eval_score` in `src/agent/nodes.py` with LLM judge or RAGAS-style metric (faithfulness, context precision, answer relevancy) for more accurate eval_baseline gating** — V3 P8 (optional enhancement after Phase 2 MVP)

---

## 10. Implementation Placeholders (for later phases)

The following code skeletons are reserved for future implementation. Do not fill them in now.

### `src/agent/state.py` (Phase 2)
```python
# from typing import TypedDict, Optional
# from langgraph.graph import StateGraph
#
# class AgentState(TypedDict):
#     question: str
#     thoughts: list[str]
#     actions: list[dict]
#     observations: list[str]
#     citations: list[dict]
#     final_answer: Optional[str]
#     iteration: int
#     is_complete: bool
```

### `src/agent/graph.py` (Phase 2)
```python
# from langgraph.graph import StateGraph, END
# from .state import AgentState
# from .nodes import think_node, act_node, observe_node, answer_node
#
# def build_graph() -> StateGraph:
#     builder = StateGraph(AgentState)
#     builder.add_node("think", think_node)
#     builder.add_node("act", act_node)
#     builder.add_node("observe", observe_node)
#     builder.add_node("answer", answer_node)
#     builder.set_entry_point("think")
#     # TODO: add conditional edges (think → act/answer, act → observe, observe → think/answer)
#     return builder.compile()
```

### `src/agent/nodes.py` (Phase 2)
```python
# TODO: think_node — LLM decides next search or to answer
# TODO: act_node — calls wikiRag MCP tool via src/agent/tools.py
# TODO: observe_node — parses tool result into state, checks completeness,
#           branches on empty results or sub-baseline eval_score
# TODO: verify_node (or inside answer_node) — verifies cited doc_ids exist
# TODO: answer_node — synthesizes cited answer, runs output guardrails
# TODO: verify_trajectory — tool-call correctness, limit checks, circular-call detection
```

### `src/agent/tools.py` (Phase 1)
```python
# TODO: FastMCP client wrapper exposing:
#   - search_docs(query, top_k)
#   - get_doc(doc_id)
#   - list_collections()
#   - retry/backoff + circuit breaker for wikiRag server downtime
#   - MCP_TIMEOUT_S enforcement per call
```

### `src/guardrails/input.py` (Phase 3)
```python
# TODO: validate_input(question: str) -> bool  # prompt injection + length checks
```

### `src/guardrails/output.py` (Phase 3)
```python
# TODO: validate_output(answer: str) -> bool  # PII/secret leak + length checks
```

### `src/tracing/instrumentation.py` (Phase 4)
```python
# TODO: OpenTelemetry span decorator/wrapper per LangGraph node → Langfuse
```

### `tests/` (Phase 5) and `.github/workflows/ci.yml` (Phase 5)
```text
# TODO: pytest tests for trajectory validation, tool correctness, guardrails, MCP client
# TODO: GitHub Actions workflow triggering pytest on every PR
```

### `README.md` (Phase 6)
```text
# TODO: project overview, setup instructions, at least one worked Q&A example
```

---

> End of architecture template. Implement in Phase order (1 → 6), filling in each placeholder as its phase begins.