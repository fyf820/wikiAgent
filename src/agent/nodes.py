"""TAO cycle node implementations: think, act, observe, answer, verify.

Each node receives AgentState and returns an updated AgentState.

Phase 2 implementation: core agent loop with MCP tool integration.
Guardrails (Phase 3) and observability (Phase 4) are called where marked.
"""

import os
from typing import Any, Dict, List, Optional

from .state import AgentState
from .tools import WikiRagMCPClient


def _get_mcp_client() -> WikiRagMCPClient:
    """Build a WikiRagMCPClient from environment configuration.

    Reads WIKIRAG_MCP_TRANSPORT, WIKIRAG_MCP_COMMAND, WIKIRAG_MCP_ARGS,
    WIKIRAG_MCP_URL, and MCP_TIMEOUT_S from the environment.
    """
    transport = os.getenv("WIKIRAG_MCP_TRANSPORT", "stdio")
    timeout_s = int(os.getenv("MCP_TIMEOUT_S", "30"))

    if transport == "stdio":
        command = os.getenv("WIKIRAG_MCP_COMMAND", "python")
        args_str = os.getenv("WIKIRAG_MCP_ARGS", "-m wikiRag.server")
        args = args_str.split() if args_str else []
        return WikiRagMCPClient(
            transport="stdio",
            command=command,
            args=args,
            timeout_s=timeout_s,
        )
    # streamable_http
    url = os.getenv("WIKIRAG_MCP_URL", "http://localhost:8000/mcp")
    return WikiRagMCPClient(
        transport="streamable_http",
        url=url,
        timeout_s=timeout_s,
    )


async def think_node(state: AgentState) -> AgentState:
    """Think: LLM reads state, decides what to search next or whether to answer.

    Phase 2 placeholder: uses rule-based logic instead of an LLM call.
    In production, replace this block with an LLM invocation that:
      1. Reads state.question, state.thoughts, state.observations
      2. Decides the next search query or that the answer is ready
      3. Sets state.is_complete = True when ready to answer

    Args:
        state: Current agent state with question and previous observations.

    Returns:
        Updated state with a new thought appended and planned action set.
    """
    iteration = state.get("iteration", 0) + 1
    question = state.get("question", "")
    observations = state.get("observations", [])
    eval_score = state.get("eval_score")
    eval_baseline = state.get("eval_baseline", 0.60)

    # Determine if we should stop searching
    is_complete = False
    planned_action: Optional[Dict[str, Any]] = None

    if not observations:
        # First turn — always search
        thought = (
            f"Starting research on: {question}. "
            f"No observations yet; initiating first search."
        )
        planned_action = {
            "tool": "search_docs",
            "args": {"query": question, "top_k": 5},
        }
    elif eval_score is not None and eval_score >= eval_baseline:
        # Evidence quality meets baseline — ready to answer
        thought = (
            f"Sufficient evidence gathered (eval_score={eval_score:.3f} >= "
            f"baseline={eval_baseline}). Ready to synthesize answer."
        )
        is_complete = True
    elif iteration >= 10:
        # Iteration limit reached — force answer with best available evidence
        thought = (
            f"Iteration limit reached. Synthesizing best-available answer "
            f"for: {question}."
        )
        is_complete = True
    else:
        # Evidence insufficient — re-formulate and search again
        thought = (
            f"Evidence insufficient (eval_score={eval_score:.3f} < "
            f"baseline={eval_baseline}). Re-formulating search for: {question}."
        )
        planned_action = {
            "tool": "search_docs",
            "args": {"query": f"{question} additional context", "top_k": 5},
        }

    new_thoughts = list(state.get("thoughts", []))
    new_thoughts.append(thought)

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


async def act_node(state: AgentState) -> AgentState:
    """Act: Call wikiRag MCP tool (search_docs, get_doc, list_collections).

    Executes the most recent planned action from state.actions using the
    WikiRagMCPClient. Results are appended to state.observations.

    Args:
        state: Current agent state with planned actions.

    Returns:
        Updated state with the tool result recorded as an observation.
    """
    actions = state.get("actions", [])
    observations = state.get("observations", [])

    if not actions:
        return {
            **state,
            "error": "No action to execute",
            "observations": list(observations),
        }

    # The last action is the one to execute (Think node appends planned actions)
    planned_action = actions[-1]
    tool_name = planned_action.get("tool")
    tool_args = planned_action.get("args", {})

    client = _get_mcp_client()

    try:
        async with client:
            if tool_name == "search_docs":
                result = await client.search_docs(
                    query=tool_args.get("query", ""),
                    top_k=tool_args.get("top_k", 5),
                )
            elif tool_name == "get_doc":
                result = await client.get_doc(doc_id=tool_args.get("doc_id", ""))
            elif tool_name == "list_collections":
                result = await client.list_collections()
            else:
                return {
                    **state,
                    "error": f"Unknown tool: {tool_name}",
                    "observations": list(observations),
                }

        # Store result as an observation
        new_observations = list(observations)
        new_observations.append(str(result))

        return {
            **state,
            "observations": new_observations,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        retry_count = state.get("retry_count", 0) + 1
        return {
            **state,
            "error": str(exc),
            "retry_count": retry_count,
            "observations": list(observations),
        }


async def observe_node(state: AgentState) -> AgentState:
    """Observe: Parse tool result, add to state, check completeness.

    Parses the latest observation into structured citations, computes an
    eval_score for evidence quality, and prepares branching:
        - eval_score < eval_baseline → re-formulate (Think)
        - No citations → re-formulate (Think)
        - Evidence sufficient → Verify

    Phase 2 placeholder: eval_score uses a heuristic. In production, replace
    with an LLM judge or RAGAS-style metric.

    Args:
        state: Current agent state with raw tool observations.

    Returns:
        Updated state with observations, citations, and eval_score.
    """
    observations = list(state.get("observations", []))
    citations = list(state.get("citations", []))

    if not observations:
        return {
            **state,
            "eval_score": 0.0,
            "error": "No observations to evaluate",
        }

    # Get the latest observation
    latest_obs = observations[-1]

    # --- Parse citations from observation (Phase 2 placeholder) ---
    # In production, parse the structured MCP result to extract doc_ids,
    # chunk text, scores, and provenance. Here we create a placeholder
    # citation entry from the raw observation.
    new_citations = list(citations)
    new_citations.append(
        {
            "doc_id": f"doc_{len(citations) + 1}",
            "snippet": latest_obs[:200],
            "source": "search_docs",
        }
    )

    # --- Compute eval_score (Phase 2 placeholder heuristic) ---
    eval_score = _compute_eval_score(latest_obs, state.get("question", ""))

    # Append eval note to observations
    new_observations = list(observations)
    new_observations.append(f"[observe] eval_score={eval_score:.3f}")

    return {
        **state,
        "observations": new_observations,
        "citations": new_citations,
        "eval_score": eval_score,
        "error": None,
    }


def _compute_eval_score(observation: str, question: str) -> float:
    """Placeholder eval score computation.

    In production, this should use an LLM judge or RAGAS-style metric
    (faithfulness, answer relevancy, context precision) to score the
    quality of retrieved evidence against the question.

    Args:
        observation: The raw tool result text.
        question: The original user research question.

    Returns:
        A score between 0.0 and 1.0.
    """
    if not observation:
        return 0.0

    obs_lower = observation.lower()
    if "error" in obs_lower or "none" in obs_lower or "empty" in obs_lower:
        return 0.0

    # Simple heuristic: score based on observation length and keyword overlap
    question_words = set(state_question_words(question))
    obs_words = set(obs_lower.split())
    overlap = len(question_words & obs_words)
    keyword_score = min(overlap / max(len(question_words), 1), 1.0)
    length_score = min(len(observation) / 500.0, 1.0)

    score = round(0.6 * keyword_score + 0.4 * length_score, 3)
    return score


def state_question_words(question: str) -> List[str]:
    """Extract lowercase words from the question for keyword overlap scoring."""
    import re

    return [w for w in re.split(r"\W+", question.lower()) if w]


async def verify_node(state: AgentState) -> AgentState:
    """Verify: Check that cited doc_ids exist in wikiRag before final answer.

    Iterates over state.citations and calls get_doc for each doc_id to
    confirm the citation is valid. Valid citations are moved to
    state.verified_citations.

    Args:
        state: Current agent state with candidate citations.

    Returns:
        Updated state with only verified citations in verified_citations.
    """
    citations = state.get("citations", [])
    verified: List[Dict[str, Any]] = []

    client = _get_mcp_client()

    try:
        async with client:
            for citation in citations:
                doc_id = citation.get("doc_id") if isinstance(citation, dict) else None
                if doc_id:
                    try:
                        await client.get_doc(doc_id=doc_id)
                        verified.append(citation)
                    except Exception:
                        # Doc not found or unreachable — skip this citation
                        pass
                else:
                    # No doc_id to verify — include anyway
                    verified.append(citation)
    except Exception:
        # If the client itself fails, return whatever we have
        pass

    return {
        **state,
        "verified_citations": verified,
    }


async def answer_node(state: AgentState) -> AgentState:
    """Answer: Synthesize final cited response, run output guardrails.

    Combines state.observations and state.verified_citations into a final
    answer. In production, this calls an LLM to generate the answer and
    runs output guardrails (PII/secret leak detection, OWASP Top 10).

    Args:
        state: Current agent state with verified observations/citations.

    Returns:
        Updated state with state.final_answer populated.
    """
    question = state.get("question", "")
    observations = state.get("observations", [])
    verified_citations = state.get("verified_citations", [])
    eval_score = state.get("eval_score")

    # --- Synthesize answer (Phase 2 placeholder) ---
    # In production, replace with an LLM call that:
    #   1. Reads observations and verified_citations
    #   2. Generates a cited answer with inline references to doc_ids
    #   3. Handles "insufficient evidence" cases gracefully
    answer_parts = [f"Research answer for: {question}"]

    if eval_score is not None:
        answer_parts.append(f"(Evidence quality: {eval_score:.3f})")

    if observations:
        answer_parts.append(f"Synthesized from {len(observations)} observation(s).")

    if verified_citations:
        citation_ids = [c.get("doc_id", "unknown") for c in verified_citations]
        answer_parts.append(f"Verified sources: {', '.join(citation_ids)}.")
    else:
        answer_parts.append("No verified citations available.")

    # --- Output guardrails (Phase 3 — placeholder) ---
    # In production, call validate_output() here to check for PII/secret
    # leaks and OWASP Top 10 violations before returning.
    final_answer = " ".join(answer_parts)

    return {
        **state,
        "final_answer": final_answer,
        "is_complete": True,
    }


def verify_trajectory(state: AgentState) -> bool:
    """Validate tool-call correctness, limit checks, circular-call detection.

    Checks:
        - iteration < MAX_ITERATIONS (prevents infinite loops)
        - No consecutive circular calls (same tool + same args repeated)
        - All tools are in the allowed set (search_docs, get_doc, list_collections)

    Args:
        state: Current agent state.

    Returns:
        True if the trajectory is valid, False otherwise.
    """
    actions = state.get("actions", [])
    iteration = state.get("iteration", 0)

    max_iterations = int(os.getenv("MAX_ITERATIONS", "10"))
    if iteration >= max_iterations:
        return False

    allowed_tools = {"search_docs", "get_doc", "list_collections"}

    # Check for disallowed tools
    for action in actions:
        if action.get("tool") not in allowed_tools:
            return False

    # Check for circular calls (same tool + args repeated consecutively)
    if len(actions) >= 2:
        last = actions[-1]
        second_last = actions[-2]
        if (
            last.get("tool") == second_last.get("tool")
            and last.get("args") == second_last.get("args")
        ):
            return False

    return True
