"""Input validation guardrails: prompt injection detection and length checks."""

from typing import Tuple


def validate_input(question: str) -> Tuple[bool, Optional[str]]:
    """Validate a user question before it enters the Think node.

    Checks for:
        - Prompt injection attempts
        - Input length limits

    Args:
        question: Raw user input string.

    Returns:
        A tuple of (is_valid, reason). If is_valid is False, reason
        explains why the input was rejected.

    TODO: Implement prompt injection pattern matching (reuse wikiRag patterns).
    TODO: Add maximum length check.
    """
    raise NotImplementedError
