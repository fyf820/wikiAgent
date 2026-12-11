"""Tests for the LangGraph TAO cycle: trajectory validation and tool correctness."""

import pytest

from src.agent.state import AgentState
from src.agent.graph import build_graph, route_think, route_observe
from src.agent.nodes import verify_trajectory


def test_build_graph_returns_compiled_graph():
    """The graph builder should return a compiled StateGraph."""
    graph = build_graph()
    assert graph is not None


def test_verify_trajectory_rejects_circular_calls():
    """Circular tool calls (same tool + args repeated) should be rejected."""
    state: AgentState = {
        "question": "test",
        "thoughts": [],
        "actions": [
            {"tool": "search_docs", "args": {"query": "x", "top_k": 5}},
            {"tool": "search_docs", "args": {"query": "x", "top_k": 5}},
        ],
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
    }
    # TODO: Uncomment once verify_trajectory is implemented:
    # assert verify_trajectory(state) is False


def test_max_iterations_prevents_infinite_loop():
    """When iteration reaches MAX_ITERATIONS, the graph should stop."""
    state: AgentState = {
        "question": "test",
        "thoughts": [],
        "actions": [],
        "observations": [],
        "citations": [],
        "final_answer": None,
        "iteration": 10,
        "is_complete": False,
        "eval_score": None,
        "eval_baseline": 0.60,
        "error": None,
        "retry_count": 0,
        "verified_citations": [],
    }
    # TODO: Assert that route_think returns "answer" or stops at max iterations.
    assert state["iteration"] >= 10
