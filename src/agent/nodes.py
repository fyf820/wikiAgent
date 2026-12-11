"""TAO cycle node implementations: think, act, observe, answer, verify.

Each node receives AgentState and returns an updated AgentState (or a
LangGraph Command for interrupt/resume patterns).
"""

from typing import Optional

from .state import AgentState


def think_node(state: AgentState) -> AgentState:
    """Think: LLM reads state, decides what to search next or whether to answer.

    Args:
        state: Current agent state with question and previous observations.

    Returns:
        Updated state with a new thought appended.

    TODO: Call LLM to decide next search query or to finalize answer.
    Update state.thoughts and state.is_complete accordingly.
    """
    raise NotImplementedError


def act_node(state: AgentState) -> AgentState:
    """Act: Call wikiRag MCP tool (search_docs, get_doc, list_collections).

    Args:
        state: Current agent state.

    Returns:
        Updated state with the tool call recorded in state.actions.

    TODO: Dispatch to WikiRagMCPClient based on the planned action.
    Handle timeouts and record state.error / state.retry_count on failure.
    """
    raise NotImplementedError


def observe_node(state: AgentState) -> AgentState:
    """Observe: Parse tool result, add to state, check completeness.

    Branches when:
        (a) search_docs returns empty results, or
        (b) eval_score falls below eval_baseline.

    Args:
        state: Current agent state with raw tool observations.

    Returns:
        Updated state with observations, citations, eval_score appended.

    TODO: Parse tool output into state.observations and state.citations.
    Compute state.eval_score. If below baseline or no results, prepare
    to re-formulate, answer "insufficient evidence", or interrupt for user.
    """
    raise NotImplementedError


def verify_node(state: AgentState) -> AgentState:
    """Verify: Check that cited doc_ids exist in wikiRag before final answer.

    Drops unverified citations from state.citations into
    state.verified_citations.

    Args:
        state: Current agent state with candidate citations.

    Returns:
        Updated state with only verified citations.
    """
    raise NotImplementedError


def answer_node(state: AgentState) -> AgentState:
    """Answer: Synthesize final cited response, run output guardrails.

    Args:
        state: Current agent state with verified observations/citations.

    Returns:
        Updated state with state.final_answer populated.

    TODO: Call LLM to combine observations into a cited answer.
    Run output guardrails (PII/secret leak, OWASP Top 10).
    """
    raise NotImplementedError


def verify_trajectory(state: AgentState) -> bool:
    """Validate tool-call correctness, limit checks, circular-call detection.

    Args:
        state: Current agent state.

    Returns:
        True if the trajectory is valid, False otherwise.

    TODO: Reject disallowed tools, enforce MAX_ITERATIONS, detect
    repeated tool calls with identical arguments (circular calls).
    """
    raise NotImplementedError
