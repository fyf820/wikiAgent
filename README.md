# wikiAgent

LangGraph-based Knowledge Base Research Agent that orchestrates the `wikiRag`
MCP server (`search_docs`, `get_doc`, `list_collections`) through a
Thought → Action → Observation (TAO) cycle to produce cited, grounded answers
to complex research questions.

## Project Status

Implemented. The TAO cycle, guardrails, tracing, and MCP client are in place and
covered by the test suite (`pytest -q` → 47 passed). The `chat_ollama.py` CLI
runs the full think → act → observe → verify → answer loop against a live
`wikiRag` MCP server and a local Ollama model.

## Repository Structure

```text
wikiAgent/
├── docs/
│   ├── ARCHITECTURE.md   # TAO cycle, state schema, transport config
│   └── PROJECT_PLAN.md   # Goals, phases, acceptance criteria
├── .github/
│   └── workflows/
│       └── ci.yml        # PR-triggered test pipeline
├── .env.example          # Copy to .env; never commit real secrets
├── .gitignore
├── pyproject.toml        # Dependencies and project metadata
├── README.md             # This file
├── src/
│   ├── __init__.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── state.py      # AgentState TypedDict schema
│   │   ├── graph.py      # LangGraph state machine (TAO cycle)
│   │   ├── nodes.py      # think / act / observe / answer / verify nodes
│   │   └── tools.py      # FastMCP client wrapper for wikiRag
│   ├── guardrails/
│   │   ├── __init__.py
│   │   ├── input.py      # Prompt injection + length checks
│   │   └── output.py     # PII/secret leak + OWASP Top 10
│   └── tracing/
│       ├── __init__.py
│       └── instrumentation.py  # OpenTelemetry spans → Langfuse
└── tests/
    ├── __init__.py
    ├── test_agent_graph.py   # Trajectory validation, tool correctness
    ├── test_guardrails.py    # Prompt injection, output validation
    └── test_mcp_client.py    # wikiRag MCP client connection tests
```

## Setup

1. Copy `.env.example` to `.env` and fill in your values:

   ```powershell
   copy .env.example .env
   ```

2. Install dependencies:

   ```bash
   pip install -e ".[dev]"
   ```

3. Ensure the `wikiRag` MCP server is running locally (stdio or Streamable HTTP).

   Start it from the `ragAgent` checkout with **its own `src` first on
   `PYTHONPATH`**. This matters: if `researchAgent` is also installed in
   editable mode, an unrelated top-level `tracing` package can shadow
   `ragAgent`'s and the server crashes with
   `ImportError: cannot import name 'get_langfuse' from 'tracing'`.

   ```powershell
   cd C:\Users\fyf08\OneDrive\Desktop\CODE\ragAgent
   $env:PYTHONPATH = "$PWD\src"
   $env:HF_HUB_OFFLINE = "1"   # if the embedding model is already cached
   py -3.12 -m src.mcp_server.server --transport http --host 127.0.0.1 --port 8000
   ```

   A `GET /mcp` returning `406` is normal (the endpoint speaks JSON-RPC over
   `POST`); `POST /mcp` should return `200`.

## Running the agent

With the `wikiRag` server on `http://localhost:8000/mcp` and Ollama serving
`qwen2.5:7b` on `http://localhost:11434`:

```powershell
cd C:\Users\fyf08\OneDrive\Desktop\CODE\wikiAgent
$env:PYTHONPATH = "src"
py -3.12 chat_ollama.py
```

Then type any question. The CLI prints the grounded answer, real retrieved
document ids, the eval score, and each verified citation. `EVAL_BASELINE`
controls the evidence-quality threshold (default `0.60`; lower it, e.g.
`$env:EVAL_BASELINE = "0.1"`, to accept weaker evidence and answer sooner).
If the evidence never clears the baseline (repeated query, max iterations, or
no verifiable citations), the agent stops and returns an explicit
"not enough information to answer" message instead of `None` or a guess.

## Implementation Phases

See `docs/PROJECT_PLAN.md` for the six-phase plan:

1. **Phase 1** — Scaffold & MCP client
2. **Phase 2** — LangGraph TAO cycle
3. **Phase 3** — Guardrails integration
4. **Phase 4** — Observability & tracing
5. **Phase 5** — Tests & CI
6. **Phase 6** — Documentation & resume bullet

See `docs/ARCHITECTURE.md` for the detailed setup architecture, component map,
and implementation placeholders.

## Relationship to wikiRag

- **wikiRag** = retrieval infrastructure (indexing, hybrid search, MCP server exposure)
- **wikiAgent** = application layer (multi-step reasoning, tool orchestration, answer synthesis)
- wikiAgent **consumes** wikiRag's MCP server; it does not duplicate retrieval logic

## License

Private / internal use.
