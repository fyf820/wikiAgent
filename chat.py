"""Interactive CLI for wikiAgent - type questions and get answers."""

import asyncio
import sys
from unittest.mock import AsyncMock, patch

sys.path.insert(0, "src")

from src.agent.graph import build_graph
from src.agent.state import AgentState


async def run_agent(question: str) -> dict:
    """Run the TAO cycle with a given question."""

    mock_client = AsyncMock()
    mock_client.search_docs = AsyncMock(return_value={
        "chunks": [
            {"doc_id": "doc_1", "text": "Paris is the capital and most populous city of France.", "score": 0.95, "provenance": "wikipedia"},
            {"doc_id": "doc_2", "text": "France is a country located in Western Europe.", "score": 0.85, "provenance": "wikipedia"},
        ]
    })
    mock_client.get_doc = AsyncMock(return_value={
        "doc_id": "doc_1",
        "text": "Paris is the capital and most populous city of France. It is known for the Eiffel Tower, Louvre Museum, and Notre-Dame Cathedral.",
        "chunks": [{"doc_id": "doc_1", "text": "Paris is the capital and most populous city of France.", "score": 0.95}],
    })
    mock_client.list_collections = AsyncMock(return_value=["default", "wikipedia"])
    mock_client.is_healthy = AsyncMock(return_value=True)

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

    with patch("src.agent.nodes._get_mcp_client", return_value=mock_client):
        result = await graph.ainvoke(state)

    return result


async def main():
    print("=" * 60)
    print("  wikiAgent - Knowledge Base Research Agent")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 60)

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

        print("\nProcessing...")

        try:
            result = await run_agent(question)

            print("\n" + "-" * 60)
            print(f"Question:  {result['question']}")
            print(f"Answer:    {result['final_answer']}")
            print(f"Complete:  {result['is_complete']}")
            print(f"Iterations: {result['iteration']}")
            print(f"Eval Score: {result['eval_score']:.3f}" if result.get('eval_score') is not None else "Eval Score: N/A")
            print(f"Eval Baseline: {result['eval_baseline']}")
            print(f"Thoughts: {len(result['thoughts'])}")
            print(f"Observations: {len(result['observations'])}")
            print(f"Verified Citations: {len(result['verified_citations'])}")
            print(f"Guardrail Blocks: {result['guardrail_blocks']}")

            if result.get("error"):
                print(f"Error: {result['error']}")

            print("\n--- Thought Chain ---")
            for i, thought in enumerate(result["thoughts"], 1):
                print(f"  {i}. {thought}")

            print("\n--- Verified Citations ---")
            for cit in result.get("verified_citations", []):
                print(f"  [{cit.get('doc_id', '?')}] {cit.get('snippet', cit.get('text', ''))[:100]}... "
                      f"({cit.get('verification_status', 'unknown')})")

            print("-" * 60)

        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
