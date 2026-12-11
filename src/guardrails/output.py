"""Output validation guardrails: PII/secret leak detection and length checks."""

from typing import Tuple


def validate_output(answer: str) -> Tuple[bool, Optional[str]]:
    """Validate a synthesized answer before returning it to the user.

    Checks for:
        - PII / secret leaks (API keys, emails, phone numbers, etc.)
        - OWASP LLM Top 10 violations
        - Output length limits

    Args:
        answer: Candidate final answer string.

    Returns:
        A tuple of (is_valid, reason). If is_valid is False, reason
        explains why the output was rejected.

    TODO: Implement PII/secret pattern detection.
    TODO: Implement OWASP LLM Top 10 checks (reuse wikiRag patterns).
    """
    raise NotImplementedError
