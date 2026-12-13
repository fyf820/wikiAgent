"""TAO cycle node implementations: think, act, observe, answer, verify.

Each node receives AgentState and returns an updated AgentState.

Phase 3 implementation: core agent loop with MCP tool integration and
guardrails. Guardrails are applied:
    - Input validation before Think node (validate_input)
    - Output validation before Answer node (validate_output)
"""

import json
import os
import re
from typing import Any

from src.guardrails.input import validate_input
from src.guardrails.output import validate_output
from src.tracing import trace_node

from .state import AgentState
from .tools import WikiRagMCPClient


def _ensure_tracing() -> None:
    """Initialize tracing on first use."""
    from src.tracing import setup_tracing

    setup_tracing()


def _use_llm() -> bool:
    """Return True if LLM-based Think/Answer is enabled via USE_LLM env var."""
    return os.getenv("USE_LLM", "false").lower() in ("true", "1", "yes")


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


# ---------------------------------------------------------------------------
# LLM helpers (lazy imports so module imports without langchain packages)
# ---------------------------------------------------------------------------


def _llm_think(
    question: str,
    thoughts: list[str],
    observations: list[str],
    eval_score: float | None,
    eval_baseline: float,
    iteration: int,
) -> dict[str, Any]:
    """Call an LLM to decide the next Think action.

    Returns a dict with keys:
        - "thought": str — reasoning trace
        - "is_complete": bool — whether to stop searching
        - "planned_action": dict | None — {"tool": ..., "args": {...}} or None
    """
    provider = os.getenv("LLM_PROVIDER", "ollama")
    model = os.getenv("LLM_MODEL", "qwen2.5:7b")
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    # Build the prompt
    obs_summary = (
        "\n".join(f"- {o[:200]}" for o in observations[-5:])
        if observations
        else "(none yet)"
    )
    prompt = f"""You are a research agent running a Think → Act → Observe cycle.

Question: {question}

Previous thoughts:
{chr(10).join(f"- {t}" for t in thoughts[-5:]) if thoughts else "(none)"}

Previous observations:
{obs_summary}

Eval score: {eval_score if eval_score is not None else "N/A"} (baseline: {eval_baseline})
Iteration: {iteration}

Decide what to do next:
1. If you have enough evidence to answer the question, set is_complete=true and planned_action=null.
2. If you need more information, set is_complete=false and provide a search query in planned_action.

Respond with valid JSON only:
{{
  "thought": "your reasoning",
  "is_complete": true/false,
  "planned_action": {{"tool": "search_docs", "args": {{"query": "your search query", "top_k": 5}}}} or null
}}"""

    try:
        if provider == "ollama":
            result = _ollama_chat(model, prompt, temperature)
        elif provider == "openai":
            result = _openai_chat(model, prompt, temperature)
        elif provider == "anthropic":
            result = _anthropic_chat(model, prompt, temperature)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

        parsed = json.loads(result)
        return {
            "thought": parsed.get("thought", "LLM decision"),
            "is_complete": bool(parsed.get("is_complete", False)),
            "planned_action": parsed.get("planned_action"),
        }
    except Exception as exc:  # noqa: BLE001
        # Fall back to rule-based on any LLM failure
        return _rule_based_think(
            question,
            thoughts,
            observations,
            eval_score,
            eval_baseline,
            iteration,
            fallback_reason=str(exc),
        )


def _ollama_chat(model: str, prompt: str, temperature: float) -> str:
    """Call Ollama chat API."""
    import urllib.request

    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body.get("message", {}).get("content", "")


def _openai_chat(model: str, prompt: str, temperature: float) -> str:
    """Call OpenAI chat API."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai package not installed. pip install openai") from exc

    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise ValueError("LLM_API_KEY not set for openai provider")

    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""


def _anthropic_chat(model: str, prompt: str, temperature: float) -> str:
    """Call Anthropic chat API."""
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            "anthropic package not installed. pip install anthropic"
        ) from exc

    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise ValueError("LLM_API_KEY not set for anthropic provider")

    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=1000,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    content = resp.content[0] if resp.content else None
    if content is not None and hasattr(content, "text"):
        return content.text  # type: ignore[attr-defined]
    return ""


def _rule_based_think(
    question: str,
    thoughts: list[str],
    observations: list[str],
    eval_score: float | None,
    eval_baseline: float,
    iteration: int,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    """Rule-based Think decision (fallback when LLM is disabled or fails)."""
    is_complete = False
    planned_action: dict[str, Any] | None = None

    if not observations:
        thought = (
            f"Starting research on: {question}. "
            f"No observations yet; initiating first search."
        )
        planned_action = {
            "tool": "search_docs",
            "args": {"query": question, "top_k": 5},
        }
    elif eval_score is not None and eval_score >= eval_baseline:
        thought = (
            f"Sufficient evidence gathered (eval_score={eval_score:.3f} >= "
            f"baseline={eval_baseline}). Ready to synthesize answer."
        )
        is_complete = True
    elif iteration >= 10:
        thought = (
            f"Iteration limit reached. Synthesizing best-available answer "
            f"for: {question}."
        )
        is_complete = True
    else:
        reason = f" (LLM fallback: {fallback_reason})" if fallback_reason else ""
        thought = (
            f"Evidence insufficient (eval_score={eval_score:.3f} < "
            f"baseline={eval_baseline}). Re-formulating search for: {question}.{reason}"
        )
        planned_action = {
            "tool": "search_docs",
            "args": {"query": f"{question} additional context", "top_k": 5},
        }

    return {
        "thought": thought,
        "is_complete": is_complete,
        "planned_action": planned_action,
    }


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


@trace_node("think")
async def think_node(state: AgentState) -> AgentState:
    """Think: Decide what to search next or whether to answer.

    Phase 3: Input validation is applied before reasoning. If input fails
    validation, the agent blocks and records the rejection reason.

    Supports two modes controlled by USE_LLM env var:
        - false (default): rule-based heuristic
        - true: LLM call (provider from LLM_PROVIDER, model from LLM_MODEL)

    Args:
        state: Current agent state with question and previous observations.

    Returns:
        Updated state with a new thought appended and planned action set.
    """
    # --- Phase 3: Input guardrail check ---
    input_valid, input_reason = validate_input(state.get("question", ""))
    guardrail_blocks = state.get("guardrail_blocks", 0)

    if not input_valid:
        # Block the turn: record rejection and mark complete so Answer node
        # can surface the rejection to the user.
        return {
            **state,
            "input_valid": False,
            "input_reason": input_reason,
            "output_valid": None,
            "output_reason": None,
            "guardrail_blocks": guardrail_blocks + 1,
            "is_complete": True,
            "error": input_reason,
        }

    iteration = state.get("iteration", 0) + 1
    question = state.get("question", "")
    thoughts = state.get("thoughts", [])
    observations = state.get("observations", [])
    eval_score = state.get("eval_score")
    eval_baseline = state.get("eval_baseline", 0.60)

    if _use_llm():
        decision = _llm_think(
            question, thoughts, observations, eval_score, eval_baseline, iteration
        )
    else:
        decision = _rule_based_think(
            question, thoughts, observations, eval_score, eval_baseline, iteration
        )

    new_thoughts = list(thoughts)
    new_thoughts.append(decision["thought"])

    new_actions = list(state.get("actions", []))
    if decision.get("planned_action"):
        new_actions.append(decision["planned_action"])

    return {
        **state,
        "input_valid": True,
        "input_reason": None,
        "thoughts": new_thoughts,
        "actions": new_actions,
        "iteration": iteration,
        "is_complete": decision["is_complete"],
        "error": None,
    }


@trace_node("act")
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
            result: Any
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


@trace_node("observe")
async def observe_node(state: AgentState) -> AgentState:
    """Observe: Parse tool result, add to state, check completeness.

    Parses the latest observation into structured citations, computes an
    eval_score for evidence quality, and prepares branching:
        - eval_score < eval_baseline → re-formulate (Think)
        - No citations → re-formulate (Think)
        - Evidence sufficient → Verify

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
    new_citations = list(citations)
    new_citations.append(
        {
            "doc_id": f"doc_{len(citations) + 1}",
            "snippet": latest_obs[:200],
            "source": "search_docs",
            "verification_status": "pending",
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
    question_words = set(_question_words(question))
    obs_words = set(obs_lower.split())
    overlap = len(question_words & obs_words)
    keyword_score = min(overlap / max(len(question_words), 1), 1.0)
    length_score = min(len(observation) / 500.0, 1.0)

    score = round(0.6 * keyword_score + 0.4 * length_score, 3)
    return score


def _question_words(question: str) -> list[str]:
    """Extract lowercase words from the question for keyword overlap scoring."""
    return [w for w in re.split(r"\W+", question.lower()) if w]


@trace_node("verify")
async def verify_node(state: AgentState) -> AgentState:
    """Verify: Check that cited doc_ids exist in wikiRag before final answer.

    Iterates over state.citations and calls get_doc for each doc_id to
    confirm the citation is valid. Valid citations are moved to
    state.verified_citations with verification_status set accordingly.

    Args:
        state: Current agent state with candidate citations.

    Returns:
        Updated state with only verified citations in verified_citations.
    """
    citations = state.get("citations", [])
    verified: list[dict[str, Any]] = []

    client = _get_mcp_client()

    try:
        async with client:
            for citation in citations:
                doc_id = citation.get("doc_id") if isinstance(citation, dict) else None
                if doc_id:
                    try:
                        await client.get_doc(doc_id=doc_id)
                        verified.append({**citation, "verification_status": "verified"})
                    except Exception:  # noqa: S110, BLE001
                        # Doc not found or unreachable — skip this citation
                        pass
                else:
                    # No doc_id to verify — include but mark as unverifiable
                    verified.append({**citation, "verification_status": "unverifiable"})
    except Exception:  # noqa: S110, BLE001
        # If the client itself fails, return whatever we have
        pass

    return {
        **state,
        "verified_citations": verified,
    }


@trace_node("answer")
async def answer_node(state: AgentState) -> AgentState:
    """Answer: Synthesize final cited response, run output guardrails.

    Phase 3: Output validation is applied before finalizing. If output
    fails validation, the agent returns a sanitized message instead.

    Supports two modes controlled by USE_LLM env var:
        - false (default): rule-based string synthesis
        - true: LLM call to generate the final answer

    Args:
        state: Current agent state with verified observations/citations.

    Returns:
        Updated state with state.final_answer populated.
    """
    question = state.get("question", "")
    observations = state.get("observations", [])
    verified_citations = state.get("verified_citations", [])
    eval_score = state.get("eval_score")

    # --- Synthesize answer ---
    if _use_llm():
        final_answer = _llm_answer(
            question, observations, verified_citations, eval_score
        )
    else:
        final_answer = _rule_based_answer(
            question, observations, verified_citations, eval_score
        )

    # --- Phase 3: Output guardrail check ---
    output_valid, output_reason = validate_output(final_answer)
    guardrail_blocks = state.get("guardrail_blocks", 0)

    if not output_valid:
        # Replace the answer with a sanitized message
        final_answer = (
            "I'm unable to provide an answer to this question. "
            "The response was blocked by output guardrails."
        )
        guardrail_blocks += 1

    return {
        **state,
        "final_answer": final_answer,
        "output_valid": output_valid,
        "output_reason": output_reason,
        "guardrail_blocks": guardrail_blocks,
        "is_complete": True,
    }


def _llm_answer(
    question: str,
    observations: list[str],
    verified_citations: list[dict[str, Any]],
    eval_score: float | None,
) -> str:
    """Call an LLM to synthesize the final answer from observations and citations."""
    provider = os.getenv("LLM_PROVIDER", "ollama")
    model = os.getenv("LLM_MODEL", "qwen2.5:7b")
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    obs_text = (
        "\n".join(f"- {o[:300]}" for o in observations) if observations else "(none)"
    )

    truly_verified = [
        c for c in verified_citations if c.get("verification_status") == "verified"
    ]
    unverifiable = [
        c for c in verified_citations if c.get("verification_status") == "unverifiable"
    ]

    verified_text = (
        "\n".join(
            f"- [{c.get('doc_id', 'unknown')}] {c.get('snippet', '')[:150]}"
            for c in truly_verified
        )
        if truly_verified
        else "(none)"
    )
    unverified_text = (
        "\n".join(
            f"- [{c.get('doc_id', 'unknown')}] {c.get('snippet', '')[:150]} (unverifiable)"
            for c in unverifiable
        )
        if unverifiable
        else "(none)"
    )

    prompt = f"""You are a research assistant. Synthesize a final answer to the user's question using only the provided observations and verified citations.

Question: {question}

Observations:
{obs_text}

Verified citations:
{verified_text}

Unverifiable citations (no doc_id, could not be confirmed):
{unverified_text}

Evidence quality score: {eval_score if eval_score is not None else "N/A"}

Instructions:
- Answer the question directly using only the provided evidence.
- Include inline citations referencing doc_ids (e.g., [doc_1]) for verified citations only.
- Do not cite unverifiable citations as confirmed sources.
- If evidence is insufficient, say so honestly.
- Do not fabricate citations or facts.

Answer:"""

    try:
        if provider == "ollama":
            return _ollama_chat(model, prompt, temperature)
        elif provider == "openai":
            return _openai_chat(model, prompt, temperature)
        elif provider == "anthropic":
            return _anthropic_chat(model, prompt, temperature)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")
    except Exception as exc:  # noqa: BLE001
        # Fall back to rule-based answer on any LLM failure
        return _rule_based_answer(
            question,
            observations,
            verified_citations,
            eval_score,
            fallback_reason=str(exc),
        )


def _rule_based_answer(
    question: str,
    observations: list[str],
    verified_citations: list[dict[str, Any]],
    eval_score: float | None,
    fallback_reason: str | None = None,
) -> str:
    """Rule-based answer synthesis (fallback when LLM is disabled or fails)."""
    answer_parts = [f"Research answer for: {question}"]

    if eval_score is not None:
        answer_parts.append(f"(Evidence quality: {eval_score:.3f})")

    if observations:
        answer_parts.append(f"Synthesized from {len(observations)} observation(s).")

    if verified_citations:
        truly_verified = [
            c for c in verified_citations if c.get("verification_status") == "verified"
        ]
        unverifiable = [
            c
            for c in verified_citations
            if c.get("verification_status") == "unverifiable"
        ]

        if truly_verified:
            citation_ids = [c.get("doc_id", "unknown") for c in truly_verified]
            answer_parts.append(f"Verified sources: {', '.join(citation_ids)}.")
        if unverifiable:
            unverifiable_ids = [c.get("doc_id", "unknown") for c in unverifiable]
            answer_parts.append(
                f"Unverifiable sources (no doc_id): {', '.join(unverifiable_ids)}."
            )
    else:
        answer_parts.append("No verified citations available.")

    if fallback_reason:
        answer_parts.append(f"(Note: LLM unavailable — {fallback_reason})")

    return " ".join(answer_parts)


def verify_trajectory(state: AgentState) -> bool:
    """Validate tool-call correctness, limit checks, circular-call detection.

    Checks:
        - iteration < MAX_ITERATIONS (prevents infinite loops)
        - No consecutive circular calls (same tool + same args repeated back-to-back)
        - No alternating cycles (tool1 → tool2 → tool1 → tool2...)
        - No tool+args repeated 3+ times total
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

    # Build (tool, args) signature list for cycle detection
    call_signatures = [(a.get("tool"), str(a.get("args", {}))) for a in actions]

    # Check for consecutive circular calls (tool1 → tool1)
    if len(call_signatures) >= 2 and call_signatures[-1] == call_signatures[-2]:
        return False

    # Check for alternating cycles of length 2 (tool1 → tool2 → tool1 → tool2...)
    if len(call_signatures) >= 4 and (
        call_signatures[-1] == call_signatures[-3]
        and call_signatures[-2] == call_signatures[-4]
    ):
        return False

    # Check for any tool+args repeated 3+ times total
    if len(call_signatures) >= 3:
        from collections import Counter

        call_counts = Counter(call_signatures)
        if any(count >= 3 for count in call_counts.values()):
            return False

    return True
