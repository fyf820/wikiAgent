"""Agent state schema for the LangGraph TAO cycle.

This module defines the shared state dictionary that flows through the
think → act → observe → verify → answer nodes of the research agent.
"""

from typing import TypedDict


class AgentState(TypedDict):
    """State carried across every LangGraph node in the TAO cycle.

    Attributes:
        question: The original user research question.
        thoughts: Accumulated reasoning traces from the Think node.
        actions: Tool calls made by the Act node (tool name + arguments).
        observations: Parsed results from wikiRag MCP tool calls.
        citations: Raw citations retrieved from wikiRag chunks.
        final_answer: The synthesized answer (set by Answer node).
        iteration: Current turn counter (max MAX_ITERATIONS to prevent loops).
        is_complete: Whether the agent has produced a final answer.
        eval_score: Quality score of retrieved evidence (set by Observe).
        eval_baseline: Threshold below which to ask user / re-formulate.
        error: Last MCP or LLM error message.
        retry_count: Consecutive failure counter for circuit breaker.
        verified_citations: Citations that passed verification before answer.

        # Guardrails fields (Phase 3)
        input_valid: Whether the input question passed validation.
        input_reason: Reason if input validation failed.
        output_valid: Whether the final answer passed validation.
        output_reason: Reason if output validation failed.
        guardrail_blocks: Count of total guardrail blocks applied.
    """

    question: str
    thoughts: list[str]
    actions: list[dict]
    observations: list[str]
    citations: list[dict]
    final_answer: str | None
    iteration: int  # max MAX_ITERATIONS to prevent infinite loops
    is_complete: bool
    eval_score: float | None
    eval_baseline: float
    error: str | None
    retry_count: int
    verified_citations: list[dict]
    input_valid: bool
    input_reason: str | None
    output_valid: bool | None
    output_reason: str | None
    guardrail_blocks: int

    # Memory fields (memo system)
    from_memo: bool  # True if answer came from memo cache
    memo_similarity: float | None  # Cosine similarity to cached entry
