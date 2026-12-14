# wikiAgent

[![ci](https://github.com/fyf820/wikiAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/fyf820/wikiAgent/actions/workflows/ci.yml)
![tests](https://img.shields.io/badge/tests-47%20passed-brightgreen)
![python](https://img.shields.io/badge/python-3.12-blue)

A LangGraph-based research agent that orchestrates the **wikiRag** MCP server
(`search_docs`, `get_doc`, `list_collections`) through a
**Thought → Action → Observation (TAO)** cycle to produce cited, grounded
answers to research questions.

- **wikiRag** (repo: `ragAgent`) — retrieval infrastructure: indexes documents,
  runs hybrid (dense + BM25 + RRF) search, and exposes them over MCP.
- **wikiAgent** (this repo) — application layer: decides what to search,
  validates evidence, verifies citations, and writes the final answer.

## Project Status

Implemented as a local research-agent demo. The LangGraph path (`chat.py` and
`src/agent/`) has the TAO cycle, regex guardrails, per-node OTel spans, 47 passing
unit/mock tests, and CI. The live CLI (`chat_ollama.py`) uses a separate
hand-written JSON-RPC/MCP loop against a live wikiRag server and Ollama; that CLI
path does not emit OTel spans or call output guardrails. Long-term memory,
trajectory-eval artifacts, promptfoo/garak red teaming, and external evaluation
are not implemented.

## Why this project

A retrieval layer alone does not answer questions — something has to decide
what to search, when the evidence is good enough, and what to do when it is
not. This project is the application layer that makes those decisions explicit:

- **Grounded by construction.** The agent answers only when evidence scores
  above a configurable baseline *and* every cited document can be verified via
  `get_doc`. When it cannot, it returns an explicit abstention instead of
  guessing or returning `null`.
- **Guardrails on both sides.** Prompt-injection and length checks on input;
  PII / secret-leak detection and OWASP LLM Top 10 checks on output.
- **Most library-path steps are observable.** Each LangGraph node in `src/agent/nodes.py`
  emits an OpenTelemetry span (exportable via OTLP/Langfuse). The separate live CLI
  in `chat_ollama.py` is not instrumented.
- **Reuses, does not duplicate.** Retrieval stays in wikiRag and is consumed
  over MCP, so improvements to the retrieval layer immediately benefit the agent.

## Highlights

| Area | What is implemented |
|---|---|
| Orchestration | LangGraph state machine: think → act → observe → verify → answer |
| Tools | FastMCP client over `search_docs` / `get_doc` / `list_collections` |
| Trust gates | Evidence-score baseline (default 0.60), citation verification, duplicate-query detection, 10-iteration cap with explicit abstention |
| Safety | Input guardrails (prompt injection, length) and output guardrails (PII / secrets, OWASP checks) |
| Observability | OpenTelemetry spans per LangGraph node, OTLP/Langfuse-compatible export; live CLI path not traced |
| Tests | 47 passing: unit, integration, guardrail, MCP client, end-to-end TAO, tracing |

## Repository Structure

```text
wikiAgent/
├── chat_ollama.py          # Real CLI: Ollama + live wikiRag MCP server
├── chat.py                 # Mock-only demo (no live server needed)
├── docs/
│   ├── ARCHITECTURE.md     # TAO cycle, state schema, transport config
│   └── PROJECT_PLAN.md     # Goals, phases, acceptance criteria
├── .env.example            # Copy to .env; never commit real secrets
├── pyproject.toml          # Dependencies and project metadata
├── README.md               # This file
├── src/
│   ├── agent/
│   │   ├── state.py        # AgentState TypedDict schema
│   │   ├── graph.py        # LangGraph state machine (TAO cycle)
│   │   ├── nodes.py        # think / act / observe / verify / answer nodes
│   │   ├── tools.py        # FastMCP client wrapper for wikiRag
│   │   └── memory/         # SQLite semantic Q&A cache (lookup/store/count only)
│   ├── guardrails/
│   │   ├── input.py        # Prompt injection + length checks
│   │   └── output.py       # PII/secret leak + OWASP checks
│   └── tracing/
│       └── instrumentation.py  # OpenTelemetry spans → Langfuse
└── tests/
    ├── test_agent_graph.py
    ├── test_e2e_tao_cycle.py
    ├── test_guardrails.py
    ├── test_guardrail_integration.py
    ├── test_mcp_client.py
    ├── test_tracing.py
    └── conftest.py
```

## Prerequisites

| Requirement | Details |
|---|---|
| Python **3.12** | Use `py -3.12`. Python 3.13 (32-bit) has no `torch`/`sentence-transformers` wheels. |
| **Ollama** | Serving `qwen2.5:7b` at `http://localhost:11434`. |
| **wikiRag checkout** | The `ragAgent` repo, with an index under `data/indexes/`. |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, cached in the Hugging Face cache (~90 MB). |
| Ports | `8000` (MCP server), `11434` (Ollama). |

The bundled index is `ragAgent/data/indexes/test-baseline`, built from the
`neural-bridge/rag-dataset-12000` test split. Questions outside that corpus
will correctly trigger the "not enough information" response — that is expected,
not a bug.

---

## Quick Start: run wikiRag + wikiAgent

Use **two terminals**: one for the wikiRag server, one for the wikiAgent CLI.

Set these once per shell (change the paths to your checkouts):

```powershell
$RAG = "C:\path\to\ragAgent"
$WIKI = "C:\path\to\wikiAgent"
```

### Step 1 — Install dependencies

```powershell
# wikiRag
cd $RAG
py -3.12 -m pip install -e .

# wikiAgent
cd $WIKI
py -3.12 -m pip install -e ".[dev]"
```

### Step 2 — Start Ollama and pull the model

```powershell
ollama serve          # skip if the Ollama app/service is already running
ollama pull qwen2.5:7b
```

Verify it is up:

```powershell
curl.exe -s http://localhost:11434/api/tags
```

### Step 3 — Start the wikiRag MCP server (terminal 1)

```powershell
cd $RAG
$env:PYTHONPATH = "$RAG\src"
$env:HF_HUB_OFFLINE = "1"     # use the already-cached embedding model
py -3.12 -m src.mcp_server.server --transport http --host 127.0.0.1 --port 8000
```

Leave this terminal running. You should see
`Uvicorn running on http://127.0.0.1:8000`.

> **Why `PYTHONPATH` matters:** `ragAgent` uses top-level imports such as
> `from tracing import get_langfuse`. If another project (`researchAgent`) is
> also installed in editable mode, its `tracing` package can shadow wikiRag's
> and the server crashes with
> `ImportError: cannot import name 'get_langfuse' from 'tracing'`.
> Setting `PYTHONPATH` to `ragAgent\src` (and running from the repo root)
> guarantees the correct package wins.

**Authentication (optional).** By default no token is configured and all tools
are open, which is what the simple CLI expects. To require a bearer token:

```powershell
$env:MCP_AUTH_TOKEN = "my-dev-token"
# or allow anonymous read-only access while write tools stay locked:
$env:MCP_AUTH_ALLOW_ANON = "1"
# or pass it explicitly:
py -3.12 -m src.mcp_server.server --transport http --port 8000 --token my-dev-token
```

`chat_ollama.py` does not send an `Authorization` header, so leave
`MCP_AUTH_TOKEN` unset (or set `MCP_AUTH_ALLOW_ANON=1`) when using it.

### Step 4 — Start wikiAgent (terminal 2)

```powershell
cd $WIKI
$env:PYTHONPATH = "src"
py -3.12 chat_ollama.py
```

You should see:

```text
[Connected to wikiRag MCP server]
[Connected to Ollama qwen2.5:7b]
```

Then type a question at the `>` prompt. Type `quit` or `exit` to stop.

A successful end-to-end run looks like this:

```text
> Who is the music director of the Quebec Symphony Orchestra?

============================================================
Question:  Who is the music director of the Quebec Symphony Orchestra?
Answer:    The music director of the Quebec Symphony Orchestra is Fabien Gabel. [test-0-0]
Complete:  True
Iterations: 1
Eval Score: 0.880
Eval Baseline: 0.6
Guardrail Blocks: 0

--- Thoughts ---
  1. Decided: search for 'Music director of Quebec Symphony Orchestra'.

--- Verified Citations ---
  [test-0-0] HOUSTON (Jan. 23, 2018) – Fabien Gabel, music director of the Quebec Symphony Orchestra...
  [test-1371-0] Symphony Orchestra, to celebrate the re-opening ... (verified)
============================================================
```

### Step 5 — Stop the server when done

```powershell
Get-Process -Id (Get-NetTCPConnection -LocalPort 8000 -State Listen).OwningProcess | Stop-Process -Force
```

---

## Understanding the output

| Field | Meaning |
|---|---|
| **Answer** | Final synthesized answer with inline citations to real document IDs. |
| **Complete** | Whether the TAO cycle reached a terminal state. |
| **Iterations** | Number of think → act → observe loops performed. |
| **Eval Score** | Heuristic evidence-quality score (0–1): keyword overlap with the question + retrieved-text length. |
| **Eval Baseline** | Minimum score required to answer (`EVAL_BASELINE`, default `0.60`). |
| **Guardrail Blocks** | Number of inputs/outputs blocked by the guardrails. |
| **Thoughts** | The decision the LLM made at each iteration (search vs. answer). |
| **Verified Citations** | Real document IDs confirmed to exist via `get_doc`, with provenance. |

### What happens when evidence is weak

The agent answers **only** when `eval_score >= eval_baseline` *and* at least one
citation verifies. If it stops first (a repeated query, the 10-iteration cap, or
no verifiable citations), it returns an explicit abstention instead of `None` or
a guess:

```text
> who is Gregory Johnson?

Answer: I don't have enough information to answer "who is Gregory Johnson?".
        The available evidence is insufficient (the retrieved evidence scored
        0.400, below the required baseline of 0.60), so I won't guess.
Iterations: 2
Eval Score: 0.400
Eval Baseline: 0.6
```

Lower the bar with `$env:EVAL_BASELINE = "0.1"` to answer sooner on weaker
evidence; raise it for stricter grounding.

## How the TAO loop works

```text
think ──► act (MCP tool call) ──► observe (score evidence)
  ▲                                      │
  │        score < baseline / no citations
  └──────────────────────────────────────┘
                                         │ score ≥ baseline AND citations exist
                                         ▼
                                  verify (get_doc) ──► answer ──► END

repeated query / max iterations ──► "not enough information" answer
```

1. **Think** — the LLM chooses `SEARCH:<query>` or `ANSWER` (it may not answer
   before any evidence exists).
2. **Act** — calls `search_docs` over MCP and records the result.
3. **Observe** — parses real `document_id`s into citations and scores evidence.
4. **Verify** — confirms each cited document exists via `get_doc`; MCP
   `isError` responses are treated as failures.
5. **Answer** — the LLM writes a grounded answer using only verified evidence.

## Configuration

`chat_ollama.py` hardcodes the local MCP URL (`http://localhost:8000/mcp`) and
Ollama model (`qwen2.5:7b`); the only environment variable it reads is
`EVAL_BASELINE`. The LangGraph path (`src/agent`) reads the environment
variables below (the same names are listed in `.env.example`; set them in your
shell — nothing auto-loads `.env`):

| Variable | Default | Purpose |
|---|---|---|
| `EVAL_BASELINE` | `0.60` | Minimum evidence score required to answer. |
| `MAX_ITERATIONS` | `10` | TAO loop cap. |
| `SEARCH_TOP_K` | `5` | Chunks returned per `search_docs` call. |
| `MCP_TIMEOUT_S` | `30` | Per-call MCP timeout. |
| `WIKIRAG_MCP_URL` | `http://localhost:8000/mcp` | MCP endpoint (LangGraph path). |
| `WIKIRAG_MCP_TRANSPORT` | `stdio` | `stdio` or `streamable_http` (LangGraph path). |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, or `anthropic` (LangGraph path). |
| `LLM_MODEL` | `qwen2.5:7b` | Chat model (LangGraph path). |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint (LangGraph path). |
| `USE_LLM` | `false` | `true` enables LLM think/answer; otherwise rule-based (LangGraph path). |
| `MCP_AUTH_TOKEN` | *(unset)* | Server-side bearer token; if set, clients must authenticate. |
| `MCP_AUTH_ALLOW_ANON` | `0` | `1` allows unauthenticated read-only access. |
| `HF_HUB_OFFLINE` | *(unset)* | `1` loads the embedding model from cache without network. |

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ImportError: cannot import name 'get_langfuse' from 'tracing'` | Wrong `tracing` package wins on `sys.path` (another editable install). | Set `PYTHONPATH="$RAG\src"`, `cd $RAG`, and start with `-m src.mcp_server.server`. |
| `POST /mcp ... 404 Not Found` | Server not running, wrong URL, or an old instance on port 8000. | Check `Get-NetTCPConnection -LocalPort 8000 -State Listen`; restart the server. |
| `GET /mcp` returns `406` | Normal — the endpoint speaks JSON-RPC over `POST`. | No action needed. |
| `GET /health` returns `404` | The server has no `/health` route. | Harmless. |
| `[Errno 10048] address already in use` | Another process holds port 8000. | `Get-Process -Id (Get-NetTCPConnection -LocalPort 8000 -State Listen).OwningProcess \| Stop-Process -Force` |
| `Eval Score: 0.000`, no citations | Server unreachable or empty search results. | Verify the server is listening and `search_docs` returns results. |
| Hugging Face `WinError 10060` | No network access to download the embedding model. | Use a cached model with `HF_HUB_OFFLINE=1`, or pre-download it once. |
| `[WARNING] Could not connect to Ollama` | Ollama not running or model missing. | `ollama serve`, then `ollama pull qwen2.5:7b`. |
| First search is slow | The embedding model is loading. | Expected; subsequent calls are fast. |
| Question returns "not enough information" | The answer is not in the index (data coverage). | Try a covered question or ingest/index additional documents in wikiRag. |

## Testing

Static test suite (uses a mocked MCP client, no server needed):

```powershell
cd $WIKI
$env:PYTHONPATH = "src"
py -3.12 -m pytest -q
# 47 passed
```

Live smoke test (requires the wikiRag server + Ollama from the Quick Start):

```powershell
py -3.12 chat_ollama.py
> Who is the music director of the Quebec Symphony Orchestra?
```

The wikiRag repo has its own test suite; run it from `$RAG` with
`$env:PYTHONPATH="$RAG\src"` and `py -3.12 -m pytest -q`.

## Implementation Phases

See `docs/PROJECT_PLAN.md` for the six-phase plan:

1. **Phase 1** — Scaffold & MCP client
2. **Phase 2** — LangGraph TAO cycle
3. **Phase 3** — Guardrails integration
4. **Phase 4** — Observability & tracing
5. **Phase 5** — Tests & CI
6. **Phase 6** — Documentation

See `docs/ARCHITECTURE.md` for the detailed architecture and component map.

## Relationship to wikiRag

- **wikiRag** = retrieval infrastructure (indexing, hybrid search, MCP server exposure).
- **wikiAgent** = application layer (multi-step reasoning, tool orchestration,
  answer synthesis).
- wikiAgent **consumes** wikiRag's MCP server; it does not duplicate retrieval logic.

## Limitations and next steps

Stated plainly, because they are the parts a reviewer should check first:

- **Evidence scoring is heuristic, not semantic.** `eval_score` is keyword
  overlap with the question plus retrieved-text length. It is a transparent
  grounding gate, not a model of answer correctness.
- **Citation verification checks existence, not support.** `get_doc` confirms
  that a cited document ID is real; it does not prove the document actually
  supports the claim sentence by sentence.
- **Local model, small context.** Default runs use `qwen2.5:7b` via Ollama, so
  long multi-hop reasoning and large evidence sets stress the loop quickly.
- **Coverage is bounded by the index.** The bundled index comes from the
  `neural-bridge/rag-dataset-12000` test split; out-of-corpus questions
  correctly return "not enough information" rather than an answer.
- **Not deployed.** The CLI is local (two terminals, localhost MCP + Ollama).
  There is no hosted service, auth flow beyond the optional dev token, or
  benchmark against external datasets.
- **Next steps:** semantic/support-level citation checking, tool-level latency
  and token-cost metrics in the trace, a held-out evaluation set scored through
  the live MCP path rather than mocks, unified CLI path, trajectory export and
  scoring, promptfoo/garak red-team runs, and a real long-term memory lifecycle
  (update/delete/supersede/PII filtering/compression) with controlled comparisons.
- **Current memory scope:** `src/agent/memory/sqlite_store.py` is a semantic
  Q&A cache with `lookup/store/count` only. It has no update/delete/supersede,
  PII filtering, summary compression, multi-turn history, regression cases, or
  comparison experiment; it is not a full long-term memory subsystem.

## License

MIT — see [LICENSE](LICENSE). 中文说明见 [README.zh-CN.md](README.zh-CN.md)。
