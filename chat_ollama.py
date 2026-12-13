"""Interactive CLI for wikiAgent - real LLM + real MCP server.

Uses Ollama (qwen2.5:7b) for LLM reasoning and answer synthesis,
and connects to wikiRag MCP server at http://localhost:8000/mcp.

Usage:
    python chat_ollama.py
    Then type your questions.
"""

import asyncio
import json
import os
import sys
import urllib.request
from typing import Any, Dict, List, Optional

sys.path.insert(0, "src")

from src.agent.state import AgentState
from src.agent.graph import build_graph
from src.agent.nodes import verify_trajectory
from src.agent.memory import MemoStore
from src.guardrails.input import validate_input
from src.guardrails.output import validate_output


# ============================================================================
# Real MCP Client (Streamable HTTP)
# ============================================================================

class RealMCPClient:
    """Real MCP client that talks to wikiRag server via Streamable HTTP."""

    def __init__(self, url: str = "http://localhost:8000/mcp"):
        self.url = url
        self.session_id: Optional[str] = None

    def _request(self, method: str, params: dict) -> dict:
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }
        data = json.dumps(request).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        req = urllib.request.Request(
            self.url, data=data, headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            if not self.session_id:
                self.session_id = resp.headers.get("Mcp-Session-Id")
            for line in body.split("\n"):
                if line.startswith("data: "):
                    return json.loads(line[6:])
            raise ValueError(f"Unexpected MCP response: {body[:200]}")

    async def initialize(self):
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "wikiAgent", "version": "1.0.0"},
            },
        )

    def _call_tool(self, name: str, arguments: dict) -> Any:
        """Call an MCP tool and return its *parsed* payload.

        MCP wraps every tool result as::

            {"result": {"content": [{"type": "text", "text": "<json>"}],
                        "isError": false}}

        so we unwrap the text block and JSON-decode it. Tool-level errors
        (``isError: true``) are raised so callers can react to them instead
        of silently treating an error message as valid evidence.
        """
        response = self._request(
            "tools/call", {"name": name, "arguments": arguments}
        )
        result = response.get("result") or {}

        content = result.get("content") or []
        text = content[0].get("text", "") if content else ""

        if result.get("isError"):
            raise RuntimeError(f"{name} failed: {text or 'unknown tool error'}")

        if not text:
            return None
        try:
            return json.loads(text)
        except (ValueError, TypeError):
            return text

    async def search_docs(self, query: str, top_k: int = 5):
        return await asyncio.to_thread(
            lambda: self._call_tool(
                "search_docs", {"input": {"query": query, "top_k": top_k}}
            ),
        )

    async def get_doc(self, doc_id: str):
        return await asyncio.to_thread(
            lambda: self._call_tool("get_doc", {"input": {"doc_id": doc_id}}),
        )

    async def list_collections(self):
        # The server declares the parameter as ``_input`` (FastMCP keeps the
        # leading underscore), so ``{"input": {}}`` triggers a validation error.
        return await asyncio.to_thread(
            lambda: self._call_tool("list_collections", {"_input": {}}),
        )

    async def is_healthy(self):
        try:
            await self.list_collections()
            return True
        except Exception:
            return False


# ============================================================================
# LLM Client (Ollama)
# ============================================================================

class OllamaClient:
    """Simple Ollama chat client."""

    def __init__(self, host: str = "http://localhost:11434", model: str = "qwen2.5:7b"):
        self.host = host
        self.model = model

    async def chat(self, prompt: str, temperature: float = 0.2) -> str:
        import urllib.request
        import json

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": temperature},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body.get("message", {}).get("content", "")


# ============================================================================
# TAO Cycle Nodes (LLM-powered)
# ============================================================================

async def think_node(state: AgentState, mcp_client: RealMCPClient, llm: OllamaClient) -> AgentState:
    """Think: LLM decides what to search or whether to answer."""
    question = state["question"]
    thoughts = state.get("thoughts", [])
    observations = state.get("observations", [])
    eval_score = state.get("eval_score")
    eval_baseline = state.get("eval_baseline", 0.60)
    iteration = state.get("iteration", 0) + 1

    obs_text = "\n".join(f"- {o[:200]}" for o in observations[-5:]) if observations else "(none yet)"
    thoughts_text = "\n".join(f"- {t}" for t in thoughts[-5:]) if thoughts else "(none)"

    prompt = f"""You are a research agent. Decide what to do next.

Question: {question}

Previous thoughts:
{thoughts_text}

Previous observations:
{obs_text}

Eval score: {eval_score if eval_score is not None else 'N/A'} (baseline: {eval_baseline})
Iteration: {iteration}

Options:
1. If you have enough evidence to answer, reply with: ANSWER
2. If you need more info, reply with: SEARCH:<your search query>

Respond with exactly one line."""

    response = await llm.chat(prompt, temperature=0.2)
    response = response.strip()

    if response.upper().startswith("ANSWER"):
        # Only answer if we have evidence; otherwise search first
        if state.get("observations") or state.get("citations"):
            thought = "Decided: enough evidence, ready to answer."
            is_complete = True
            planned_action = None
        else:
            thought = "Decided: no evidence yet, need to search first."
            is_complete = False
            planned_action = {"tool": "search_docs", "args": {"query": question, "top_k": 5}}
    elif response.upper().startswith("SEARCH:"):
        query = response.split(":", 1)[1].strip()
        thought = f"Decided: search for '{query}'."
        is_complete = False
        planned_action = {"tool": "search_docs", "args": {"query": query, "top_k": 5}}
    else:
        thought = f"Decided: search for '{question}'."
        is_complete = False
        planned_action = {"tool": "search_docs", "args": {"query": question, "top_k": 5}}

    new_thoughts = list(thoughts) + [thought]
    new_actions = list(state.get("actions", []))
    if planned_action:
        new_actions.append(planned_action)

    return {
        **state,
        "thoughts": new_thoughts,
        "actions": new_actions,
        "iteration": iteration,
        "is_complete": is_complete,
        "error": None,
    }


async def act_node(state: AgentState, mcp_client: RealMCPClient) -> AgentState:
    """Act: Call wikiRag MCP tool."""
    actions = state.get("actions", [])
    observations = state.get("observations", [])

    if not actions:
        return {**state, "error": "No action to execute", "observations": list(observations)}

    planned_action = actions[-1]
    tool_name = planned_action.get("tool")
    tool_args = planned_action.get("args", {})

    try:
        if tool_name == "search_docs":
            result = await mcp_client.search_docs(
                query=tool_args.get("query", ""),
                top_k=tool_args.get("top_k", 5),
            )
        elif tool_name == "get_doc":
            result = await mcp_client.get_doc(doc_id=tool_args.get("doc_id", ""))
        elif tool_name == "list_collections":
            result = await mcp_client.list_collections()
        else:
            return {**state, "error": f"Unknown tool: {tool_name}", "observations": list(observations)}

        new_observations = list(observations)
        if isinstance(result, (dict, list)):
            new_observations.append(json.dumps(result))
        else:
            new_observations.append(str(result))

        return {**state, "observations": new_observations, "error": None}

    except Exception as exc:
        retry_count = state.get("retry_count", 0) + 1
        return {
            **state,
            "error": str(exc),
            "retry_count": retry_count,
            "observations": list(observations),
        }


async def observe_node(state: AgentState) -> AgentState:
    """Observe: Parse results, compute eval_score."""
    observations = list(state.get("observations", []))
    citations = list(state.get("citations", []))

    if not observations:
        return {**state, "eval_score": 0.0, "error": "No observations"}

    latest_obs = observations[-1]

    # Parse the raw observation into structured citations. The wikiRag
    # ``search_docs`` tool returns ``{"results": [{document_id, text, ...}]}``
    # and ``get_doc`` returns ``{"doc_id", "text", "metadata"}``.
    try:
        parsed = json.loads(latest_obs)
    except (ValueError, TypeError):
        parsed = None

    new_citations = list(citations)
    seen_ids = {
        c.get("doc_id") for c in new_citations if isinstance(c, dict)
    }

    results = parsed.get("results") if isinstance(parsed, dict) else None
    if isinstance(results, list) and results:
        for chunk in results:
            if not isinstance(chunk, dict):
                continue
            doc_id = (
                chunk.get("document_id")
                or chunk.get("doc_id")
                or chunk.get("id")
                or f"doc_{len(new_citations) + 1}"
            )
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            new_citations.append({
                "doc_id": doc_id,
                "snippet": str(chunk.get("text", ""))[:200],
                "source": "search_docs",
                "verification_status": "pending",
            })
    elif isinstance(parsed, dict) and parsed.get("doc_id"):
        doc_id = parsed.get("doc_id")
        if doc_id not in seen_ids:
            new_citations.append({
                "doc_id": doc_id,
                "snippet": str(parsed.get("text", ""))[:200],
                "source": "get_doc",
                "verification_status": "pending",
            })

    question = state.get("question", "")
    question_words = set(w.lower() for w in question.split() if len(w) > 3)
    obs_words = set(latest_obs.lower().split())
    overlap = len(question_words & obs_words)
    keyword_score = min(overlap / max(len(question_words), 1), 1.0)
    length_score = min(len(latest_obs) / 500.0, 1.0)
    eval_score = round(0.6 * keyword_score + 0.4 * length_score, 3)

    # Keep observations as raw evidence only (no eval markers) so the
    # think/answer prompts are not polluted by our own bookkeeping.
    new_observations = list(observations)

    return {
        **state,
        "observations": new_observations,
        "citations": new_citations,
        "eval_score": eval_score,
        "error": None,
    }


async def verify_node(state: AgentState, mcp_client: RealMCPClient) -> AgentState:
    """Verify: Check cited doc_ids exist."""
    citations = state.get("citations", [])
    verified: List[Dict[str, Any]] = []

    for citation in citations:
        doc_id = citation.get("doc_id") if isinstance(citation, dict) else None
        if doc_id:
            try:
                await mcp_client.get_doc(doc_id=doc_id)
                verified.append({**citation, "verification_status": "verified"})
            except Exception:
                pass
        else:
            verified.append({**citation, "verification_status": "unverifiable"})

    return {**state, "verified_citations": verified}


async def answer_node(state: AgentState, llm: OllamaClient) -> AgentState:
    """Answer: LLM synthesizes final answer."""
    question = state["question"]
    observations = state.get("observations", [])
    verified_citations = state.get("verified_citations", [])
    eval_score = state.get("eval_score")

    # If no evidence at all, generate a clear "cannot answer" message
    if not observations and not verified_citations:
        final_answer = (
            f"The provided evidence does not contain any information about "
            f"{question}. Therefore, based on the given information, "
            f"I cannot answer the question."
        )
        return {
            **state,
            "final_answer": final_answer,
            "is_complete": True,
        }

    obs_text = "\n".join(f"- {o[:300]}" for o in observations) if observations else "(none)"
    cites_text = "\n".join(
        f"- [{c.get('doc_id', 'unknown')}] {c.get('snippet', '')[:150]}"
        for c in verified_citations
    ) if verified_citations else "(none)"

    example_id = (
        verified_citations[0].get("doc_id", "doc_1") if verified_citations else "doc_1"
    )

    prompt = f"""You are a research assistant. Answer the question using only the provided evidence.

Question: {question}

Observations:
{obs_text}

Verified citations:
{cites_text}

Evidence quality: {eval_score if eval_score is not None else 'N/A'}

Instructions:
- Answer directly using only the evidence.
- Cite the actual document ids shown under "Verified citations", e.g. [{example_id}].
- Never invent ids such as doc_1 unless it literally appears in the citations.
- If evidence is insufficient, say so honestly.

Answer:"""

    final_answer = await llm.chat(prompt, temperature=0.2)

    return {
        **state,
        "final_answer": final_answer,
        "is_complete": True,
    }


def _insufficient_evidence_answer(question: str, eval_score, baseline) -> str:
    """Build a clear abstention used when the agent stops below the baseline.

    This keeps the CLI from returning ``None`` when the TAO loop ends because
    the evidence never cleared ``eval_baseline`` (repeated query, max
    iterations, or no verifiable citations).
    """
    if eval_score is None:
        detail = "no usable evidence was retrieved"
    else:
        detail = (
            f"the retrieved evidence scored {eval_score:.3f}, below the "
            f"required baseline of {baseline:.2f}"
        )
    return (
        f'I don\'t have enough information to answer "{question}". '
        f"The available evidence is insufficient ({detail}), "
        f"so I won't guess."
    )


async def run_agent(
    question: str,
    mcp_client: RealMCPClient,
    llm: OllamaClient,
    memo_store: Optional[MemoStore] = None,
) -> dict:
    """Run the full TAO cycle.

    Before searching, checks the memo store for a semantically similar
    cached answer. After a successful answer (eval >= baseline with
    verified citations), stores the Q&A pair to the memo store.
    """
    # --- Memo lookup: return cached answer if similar question exists ---
    if memo_store is not None:
        cached = memo_store.lookup(question)
        if cached is not None:
            return {
                "question": question,
                "thoughts": [
                    f"Decided: answer from memo cache "
                    f"(similarity={cached['similarity']:.3f}, "
                    f"stored eval={cached['eval_score']:.3f})"
                ],
                "actions": [],
                "observations": [],
                "citations": cached.get("citations", []),
                "final_answer": cached["answer"],
                "iteration": 0,
                "is_complete": True,
                "eval_score": cached.get("eval_score"),
                "eval_baseline": float(os.environ.get("EVAL_BASELINE", "0.60")),
                "error": None,
                "retry_count": 0,
                "verified_citations": [
                    {
                        "doc_id": c.get("doc_id", "?"),
                        "verification_status": "from_memo",
                    }
                    for c in cached.get("citations", [])
                ],
                "input_valid": True,
                "input_reason": None,
                "output_valid": None,
                "output_reason": None,
                "guardrail_blocks": 0,
                "from_memo": True,
                "memo_similarity": cached.get("similarity"),
            }

    graph = build_graph()

    state: AgentState = {
        "question": question,
        "thoughts": [],
        "actions": [],
        "observations": [],
        "citations": [],
        "final_answer": None,
        "iteration": 0,
        "is_complete": False,
        "eval_score": None,
        "eval_baseline": float(os.environ.get("EVAL_BASELINE", "0.60")),
        "error": None,
        "retry_count": 0,
        "verified_citations": [],
        "input_valid": True,
        "input_reason": None,
        "output_valid": None,
        "output_reason": None,
        "guardrail_blocks": 0,
    }

    # Input guardrail
    is_valid, reason = validate_input(question)
    if not is_valid:
        state["is_complete"] = True
        state["error"] = reason
        state["guardrail_blocks"] = 1
        return state

    for i in range(10):
        state = await think_node(state, mcp_client, llm)

        # Circular/repeated trajectory means more searching will not help.
        if not verify_trajectory(state):
            state["is_complete"] = True
            break

        if state.get("is_complete") and not state.get("actions"):
            # Think node decided to answer; still run answer_node to generate response
            state = await answer_node(state, llm)
            break

        state = await act_node(state, mcp_client)
        state = await observe_node(state)

        if state.get("eval_score", 0) >= state.get("eval_baseline", 0.60) and state.get("citations"):
            state = await verify_node(state, mcp_client)
            state = await answer_node(state, llm)
            break

        if state.get("iteration", 0) >= 10:
            state["is_complete"] = True
            break

    # Never return a null answer. If the loop stopped without one (repeated
    # query, max iterations, or evidence still below baseline), abstain clearly.
    if not state.get("final_answer"):
        state["is_complete"] = True
        state["final_answer"] = _insufficient_evidence_answer(
            question,
            state.get("eval_score"),
            state.get("eval_baseline", 0.60),
        )

    # --- Memo store: persist successful answers for future reuse ---
    if (
        memo_store is not None
        and state.get("is_complete")
        and state.get("final_answer")
        and state.get("eval_score") is not None
        and state.get("eval_score", 0) >= state.get("eval_baseline", 0.60)
        and not state.get("from_memo", False)
    ):
        memo_store.store(
            question=question,
            answer=state["final_answer"],
            citations=state.get("verified_citations", []),
            eval_score=state["eval_score"],
            session_id=None,
        )

    return state


async def main():
    print("=" * 60)
    print("  wikiAgent - Interactive Research Agent")
    print("  LLM: Ollama qwen2.5:7b | MCP: wikiRag at localhost:8000")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 60)

    # Initialize MCP client
    mcp_client = RealMCPClient("http://localhost:8000/mcp")
    try:
        await mcp_client.initialize()
        print("\n[Connected to wikiRag MCP server]", flush=True)
    except Exception as exc:
        print(f"\n[WARNING] Could not connect to wikiRag MCP server: {exc}", flush=True)
        print("[Make sure wikiRag server is running at localhost:8000]", flush=True)
        return

    # Test LLM connection (optional - continue even if it fails)
    llm = OllamaClient()
    try:
        await llm.chat("Hello", temperature=0.1)
        print("[Connected to Ollama qwen2.5:7b]\n", flush=True)
    except Exception as exc:
        print(f"\n[WARNING] Could not connect to Ollama: {exc}", flush=True)
        print("[Make sure Ollama is running at localhost:11434]", flush=True)
        print("[Falling back to rule-based mode]\n", flush=True)
        llm = None

    # Initialize memo store (SQLite + sentence-transformers, offline)
    memo_store = MemoStore()
    print(f"[Memo store: {memo_store.db_path} ({memo_store.count()} entries)]\n", flush=True)

    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print("\n[Searching and reasoning...]", flush=True)

        try:
            result = await run_agent(question, mcp_client, llm, memo_store)

            print("\n" + "=" * 60)
            print(f"Question:  {result['question']}")
            print(f"Answer:    {result.get('final_answer', 'No answer')}")
            print(f"Complete:  {result.get('is_complete')}")
            print(f"Iterations: {result.get('iteration')}")
            print(f"Eval Score: {result.get('eval_score'):.3f}" if result.get('eval_score') is not None else "Eval Score: N/A")
            print(f"Eval Baseline: {result.get('eval_baseline')}")
            print(f"Guardrail Blocks: {result.get('guardrail_blocks')}")

            if result.get("from_memo"):
                sim = result.get("memo_similarity")
                print(f"From Memo:  Yes (similarity={sim:.3f})")
            else:
                print(f"From Memo:  No")

            if result.get("error"):
                print(f"Error: {result['error']}")

            print("\n--- Thoughts ---")
            for i, t in enumerate(result.get("thoughts", []), 1):
                print(f"  {i}. {t}")

            print("\n--- Verified Citations ---")
            for cit in result.get("verified_citations", []):
                print(f"  [{cit.get('doc_id', '?')}] {cit.get('snippet', cit.get('text', ''))[:100]}... "
                      f"({cit.get('verification_status', 'unknown')})")

            print("=" * 60)

        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
