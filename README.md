# wikiAgent

LangGraph-based Knowledge Base Research Agent that orchestrates the `wikiRag`
MCP server (`search_docs`, `get_doc`, `list_collections`) through a
Thought → Action → Observation (TAO) cycle to produce cited, grounded answers
to complex research questions.

## Project Status

Planned — architecture template only. No runtime implementation yet.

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
