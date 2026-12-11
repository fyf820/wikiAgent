"""Output validation guardrails: PII/secret leak detection and length checks.

Phase 2: minimal implementation with heuristic pattern matching.
Phase 3: replace with wikiRag guardrail patterns (OWASP LLM Top 10,
comprehensive PII detection, etc.).
"""

import re
from typing import Optional, Tuple

# PII / secret patterns (heuristic — Phase 3 will use wikiRag patterns)
_PII_PATTERNS = [
    (r"sk-[a-zA-Z0-9]{20,}", "API key"),
    (r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "email address"),
    (r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "phone number"),
    (r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "credit card number"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
]

MAX_OUTPUT_LENGTH = 5000


def validate_output(answer: str) -> Tuple[bool, Optional[str]]:
    """Validate a synthesized answer before returning it to the user.

    Checks for:
        - PII / secret leaks (heuristic pattern matching)
        - OWASP LLM Top 10 violations (placeholder)
        - Output length limits

    Args:
        answer: Candidate final answer string.

    Returns:
        A tuple of (is_valid, reason). If is_valid is False, reason
        explains why the output was rejected.
    """
    if not answer or not answer.strip():
        return False, "Empty output"

    if len(answer) > MAX_OUTPUT_LENGTH:
        return False, f"Output exceeds maximum length of {MAX_OUTPUT_LENGTH} characters"

    for pattern, label in _PII_PATTERNS:
        if re.search(pattern, answer, re.IGNORECASE):
            return False, f"PII/secret leak detected: {label} found in output"

    return True, None
