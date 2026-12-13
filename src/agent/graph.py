"""LangGraph state machine wiring the TAO cycle nodes together.

Builds a StateGraph over AgentState with conditional edges for:
    think → act / answer
    act → observe
    observe → think / verify / answer
    verify → answer
    answer → END
"""

import os
from typing import Any

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .nodes import (
    act_node,
    answer_node,
    observe_node,
    think_node,
    verify_node,
    verify_trajectory,
)
from .state import AgentState


def route_think(state: AgentState) -> str:
    """Decide whether to search more or proceed to answer.

    Routes based on:
        - state.is_complete: True when the Think node decides enough evidence
          has been gathered.
        - iteration count: forces Answer when MAX_ITERATIONS is reached.
        - verify_trajectory: rejects circular calls, disallowed tools, etc.
    """
    if state.get("is_complete"):
        return "answer"

    max_iterations = int(os.getenv("MAX_ITERATIONS", "10"))
    if state.get("iteration", 0) >= max_iterations:
        return "answer"

    # Reject circular or disallowed tool-call trajectories
    if not verify_trajectory(state):
        return "answer"

    return "act"


def route_observe(state: AgentState) -> str:
    """Decide next step after observing a tool result.

    Routes based on:
        - eval_score vs eval_baseline: below baseline → re-formulate (Think)
        - No citations retrieved: no results → re-formulate (Think)
        - Evidence sufficient: proceed to Verify
    """
    eval_score = state.get("eval_score")
    eval_baseline = state.get("eval_baseline", 0.60)

    if eval_score is not None and eval_score < eval_baseline:
        return "think"

    if not state.get("citations"):
        return "think"

    return "verify"


def build_graph() -> CompiledStateGraph[AgentState, None, AgentState, Any]:
    """Assemble and compile the LangGraph TAO state machine.

    Node execution order:
        Think → Act → Observe → (Think | Verify | Answer)
        Verify → Answer → END

    Returns:
        A compiled StateGraph ready to be invoked with an AgentState.
    """
    builder = StateGraph(AgentState)

    builder.add_node("think", think_node)
    builder.add_node("act", act_node)
    builder.add_node("observe", observe_node)
    builder.add_node("verify", verify_node)
    builder.add_node("answer", answer_node)

    builder.set_entry_point("think")

    # Think → Act (search more) or Answer (ready to respond)
    builder.add_conditional_edges(
        "think",
        route_think,
        {
            "act": "act",
            "answer": "answer",
        },
    )

    # Act → Observe (always)
    builder.add_edge("act", "observe")

    # Observe → Think (re-formulate) / Verify (evidence good) / Answer (give up)
    builder.add_conditional_edges(
        "observe",
        route_observe,
        {
            "think": "think",
            "verify": "verify",
            "answer": "answer",
        },
    )

    # Verify → Answer (always)
    builder.add_edge("verify", "answer")

    # Answer → END
    builder.add_edge("answer", END)

    return builder.compile()
