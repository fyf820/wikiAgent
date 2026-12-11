"""LangGraph state machine wiring the TAO cycle nodes together.

Builds a StateGraph over AgentState with conditional edges for:
    think → act / answer
    act → observe
    observe → think / answer / (human-in-the-loop interrupt)
"""

from langgraph.graph import StateGraph, END

from .state import AgentState
from .nodes import (
    think_node,
    act_node,
    observe_node,
    answer_node,
    verify_node,
)


def build_graph() -> StateGraph:
    """Assemble and compile the LangGraph TAO state machine.

    Returns:
        A compiled StateGraph ready to be invoked with an AgentState.

    TODO: Add conditional edges:
        - think_node → act_node (if more search needed) or answer_node (if ready)
        - act_node → observe_node
        - observe_node → think_node (re-formulate) / answer_node (answer) /
          interrupt (ask user for more info)
    """
    builder = StateGraph(AgentState)

    builder.add_node("think", think_node)
    builder.add_node("act", act_node)
    builder.add_node("observe", observe_node)
    builder.add_node("verify", verify_node)
    builder.add_node("answer", answer_node)

    builder.set_entry_point("think")

    # TODO: Define conditional edges between nodes above.
    # Example skeleton:
    # builder.add_conditional_edges(
    #     "think",
    #     route_think,
    #     {"act": "act", "answer": "answer"},
    # )
    #
    # builder.add_edge("act", "observe")
    # builder.add_conditional_edges(
    #     "observe",
    #     route_observe,
    #     {"think": "think", "verify": "verify", "interrupt": END},
    # )
    # builder.add_edge("verify", "answer")
    # builder.add_edge("answer", END)

    return builder.compile()


def route_think(state: AgentState) -> str:
    """Decide whether to search more or proceed to answer.

    TODO: Implement routing logic based on state.is_complete and iteration count.
    """
    raise NotImplementedError


def route_observe(state: AgentState) -> str:
    """Decide next step after observing a tool result.

    TODO: Implement branching on empty results, sub-baseline eval_score,
    or human-in-the-loop interrupt.
    """
    raise NotImplementedError
