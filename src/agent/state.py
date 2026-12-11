"""Agent state schema for the LangGraph TAO cycle.

This module defines the shared state dictionary that flows through the
think → act → observe → answer nodes of the research agent.
"""

from typing import TypedDict, Optional, List


class AgentState(TypedDict):
    """State carried across every LangGraph node in the TAO cycle.

    Attributes:
        question: The original user research question.
        thoughts: Accumulated reasoning traces from the Think node.
        actions: Tool calls made by the Act node (tool name + arguments).
        observations: Parsed tool results added by the Observe node.
        citations: Raw citations retrieved from wikiRag chunks.
        final_answer: The synthesized answer (set by Answer node).
        iteration: Current turn counter (max MAX_ITERATIONS to prevent loops).
        is_complete: Whether the agent has produced a final answer.
        eval_score: Quality score of retrieved evidence (set by Observe).
        eval_baseline: Threshold below which to ask user / re-formulate.
        error: Last MCP or LLM error message.
        retry_count: Consecutive failure counter for circuit breaker.
        verified_citations: Citations that passed verification before answer.
    """

    question: str
    thoughts: List[str]
    actions: List[dict]
    observations: List[str]
    citations: List[dict]
    final_answer: Optional[str]
    iteration: int  # max MAX_ITERATIONS to prevent infinite loops
    is_complete: bool
    eval_score: Optional[float]
    eval_baseline: float
    error: Optional[str]
    retry_count: int
    verified_citations: List[dict]
