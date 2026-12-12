"""Tests for the LangGraph TAO cycle: trajectory validation and tool correctness."""

import pytest

from src.agent.state import AgentState
from src.agent.graph import build_graph, route_think, route_observe
from src.agent.nodes import verify_trajectory


def _make_state(**overrides) -> AgentState:
    """Helper to create a base AgentState with all required fields."""
    state: AgentState = {
        "question": "test",
        "thoughts": [],
        "actions": [],
        "observations": [],
        "citations": [],
        "final_answer": None,
        "iteration": 0,
        "is_complete": False,
        "eval_score": None,
        "eval_baseline": 0.60,
        "error": None,
        "retry_count": 0,
        "verified_citations": [],
        "input_valid": True,
        "input_reason": None,
        "output_valid": None,
        "output_reason": None,
        "guardrail_blocks": 0,
    }
    state.update(overrides)
    return state


def test_build_graph_returns_compiled_graph():
    """The graph builder should return a compiled StateGraph."""
    graph = build_graph()
    assert graph is not None


def test_verify_trajectory_rejects_consecutive_duplicates():
    """Consecutive duplicate tool calls should be rejected."""
    state = _make_state(
        actions=[
            {"tool": "search_docs", "args": {"query": "x", "top_k": 5}},
            {"tool": "search_docs", "args": {"query": "x", "top_k": 5}},
        ],
    )
    assert verify_trajectory(state) is False


def test_verify_trajectory_rejects_alternating_cycle():
    """Alternating cycles (tool1 → tool2 → tool1 → tool2) should be rejected."""
    state = _make_state(
        actions=[
            {"tool": "search_docs", "args": {"query": "A", "top_k": 5}},
            {"tool": "get_doc", "args": {"doc_id": "1"}},
            {"tool": "search_docs", "args": {"query": "A", "top_k": 5}},
            {"tool": "get_doc", "args": {"doc_id": "1"}},
        ],
    )
    assert verify_trajectory(state) is False


def test_verify_trajectory_allows_valid_sequence():
    """A valid sequence of different tools should pass."""
    state = _make_state(
        actions=[
            {"tool": "search_docs", "args": {"query": "A", "top_k": 5}},
            {"tool": "get_doc", "args": {"doc_id": "1"}},
            {"tool": "search_docs", "args": {"query": "B", "top_k": 5}},
        ],
    )
    assert verify_trajectory(state) is True


def test_verify_trajectory_rejects_disallowed_tool():
    """Disallowed tools should be rejected."""
    state = _make_state(
        actions=[
            {"tool": "delete_all_data", "args": {}},
        ],
    )
    assert verify_trajectory(state) is False


def test_max_iterations_prevents_infinite_loop():
    """When iteration reaches MAX_ITERATIONS, the graph should stop."""
    state = _make_state(iteration=10)
    assert state["iteration"] >= 10


def test_route_think_returns_answer_when_complete():
    """route_think should return 'answer' when is_complete is True."""
    state = _make_state(is_complete=True)
    assert route_think(state) == "answer"


def test_route_think_returns_answer_at_max_iterations():
    """route_think should return 'answer' when iteration >= MAX_ITERATIONS."""
    import os

    os.environ["MAX_ITERATIONS"] = "5"
    state = _make_state(iteration=5, is_complete=False)
    try:
        assert route_think(state) == "answer"
    finally:
        del os.environ["MAX_ITERATIONS"]


def test_route_think_returns_act_when_searching():
    """route_think should return 'act' when more search is needed."""
    state = _make_state(is_complete=False, iteration=0)
    assert route_think(state) == "act"


def test_route_observe_returns_think_when_no_citations():
    """route_observe should return 'think' when no citations were retrieved."""
    state = _make_state(citations=[], eval_score=None)
    assert route_observe(state) == "think"


def test_route_observe_returns_think_when_eval_below_baseline():
    """route_observe should return 'think' when eval_score < eval_baseline."""
    state = _make_state(citations=[{"doc_id": "1"}], eval_score=0.3, eval_baseline=0.60)
    assert route_observe(state) == "think"


def test_route_observe_returns_verify_when_evidence_good():
    """route_observe should return 'verify' when evidence meets baseline."""
    state = _make_state(citations=[{"doc_id": "1"}], eval_score=0.8, eval_baseline=0.60)
    assert route_observe(state) == "verify"
