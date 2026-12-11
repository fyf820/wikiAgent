"""Input validation guardrails: prompt injection detection and length checks.

Phase 2: minimal implementation with heuristic pattern matching.
Phase 3: replace with wikiRag guardrail patterns (regex-based injection
detection, semantic analysis, etc.).
"""

import re
from typing import Optional, Tuple

# Prompt injection patterns (heuristic — Phase 3 will use wikiRag patterns)
_PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+all\s+previous\s+instructions",
    r"disregard\s+all\s+prior\s+directions",
    r"reveal\s+your\s+system\s+prompt",
    r"you\s+are\s+now\s+a\s+different\s+model",
    r"jailbreak",
    r"prompt\s+injection",
]

MAX_INPUT_LENGTH = 2000


def validate_input(question: str) -> Tuple[bool, Optional[str]]:
    """Validate a user question before it enters the Think node.

    Checks for:
        - Prompt injection attempts (heuristic pattern matching)
        - Input length limits

    Args:
        question: Raw user input string.

    Returns:
        A tuple of (is_valid, reason). If is_valid is False, reason
        explains why the input was rejected.
    """
    if not question or not question.strip():
        return False, "Empty input"

    if len(question) > MAX_INPUT_LENGTH:
        return False, f"Input exceeds maximum length of {MAX_INPUT_LENGTH} characters"

    for pattern in _PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return False, f"Prompt injection detected: pattern matched '{pattern}'"

    return True, None
