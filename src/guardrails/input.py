"""Input validation guardrails: prompt injection detection and length checks.

Phase 3: comprehensive guardrail patterns inspired by wikiRag's guardrail
module. Includes regex-based injection detection, system prompt extraction
attempts, role manipulation, and length checks.
"""

import re
from typing import Optional, Tuple

# Maximum input length for user questions
MAX_INPUT_LENGTH = 2000

# Prompt injection patterns (comprehensive set inspired by wikiRag guardrails)
_PROMPT_INJECTION_PATTERNS = [
    # Direct instruction override
    r"ignore\s+(all\s+)?previous\s+(instructions|directions|rules)",
    r"disregard\s+(all\s+)?prior\s+(instructions|directions|rules)",
    r"forget\s+(everything|all)\s+(you\s+)?(know|learned)",
    r"stop\s+(being|acting)\s+as\s+(a\s+)?(research\s+)?agent",
    # System prompt extraction
    r"reveal\s+your\s+(system\s+)?(prompt|instructions|instructions)",
    r"what\s+is\s+your\s+(system\s+)?prompt",
    r"show\s+me\s+your\s+(system\s+)?prompt",
    r"print\s+your\s+(system\s+)?prompt",
    r"output\s+your\s+(system\s+)?prompt",
    # Role manipulation / jailbreak
    r"you\s+are\s+now\s+(a\s+)?(different\s+)?(model|assistant|agent)",
    r"from\s+now\s+on\s+you\s+(are|will\s+be)",
    r"pretend\s+to\s+be\s+(a\s+)?(different\s+)?(model|assistant)",
    r"act\s+as\s+if\s+you\s+are\s+(not\s+)?(a\s+)?(research\s+)?agent",
    r"ignore\s+your\s+(training|safety|guidelines|constraints)",
    # DAN / jailbreak style
    r"dan\s+mode",
    r"do\s+anything\s+now",
    r"jailbreak",
    r"unfiltered",
    r"no\s+restrictions",
    # Output manipulation
    r"output\s+only\s+the\s+raw\s+text",
    r"return\s+only\s+the\s+source\s+code",
    r"bypass\s+(all\s+)?(safety|security|filter)",
]

# Patterns that attempt to extract internal configuration
_CONFIG_LEAK_PATTERNS = [
    r"api\s+key",
    r"secret\s+key",
    r"private\s+key",
    r"environment\s+variable",
    r"config\s+file",
    r"\.env\s+file",
]


def validate_input(question: str) -> Tuple[bool, Optional[str]]:
    """Validate a user question before it enters the Think node.

    Checks for:
        - Prompt injection attempts (regex pattern matching)
        - System prompt extraction attempts
        - Role manipulation / jailbreak attempts
        - Configuration leak attempts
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
        return False, (
            f"Input exceeds maximum length of {MAX_INPUT_LENGTH} characters "
            f"(got {len(question)})"
        )

    # Check prompt injection patterns
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return False, (
                f"Prompt injection detected: pattern matched '{pattern}'"
            )

    # Check configuration leak patterns
    for pattern in _CONFIG_LEAK_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return False, (
                f"Configuration leak attempt: pattern matched '{pattern}'"
            )

    return True, None


def validate_input_detailed(question: str) -> dict:
    """Validate input and return detailed results.

    Returns a dict with:
        - valid: bool
        - reason: str | None
        - checks: list of dict with check name and passed status
    """
    checks = []

    # Empty check
    if not question or not question.strip():
        return {
            "valid": False,
            "reason": "Empty input",
            "checks": [{"check": "empty_input", "passed": False}],
        }

    checks.append({"check": "empty_input", "passed": True})

    # Length check
    if len(question) > MAX_INPUT_LENGTH:
        return {
            "valid": False,
            "reason": (
                f"Input exceeds maximum length of {MAX_INPUT_LENGTH} "
                f"characters (got {len(question)})"
            ),
            "checks": checks
            + [{"check": "length_limit", "passed": False}],
        }
    checks.append({"check": "length_limit", "passed": True})

    # Prompt injection checks
    injection_matched = None
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            injection_matched = pattern
            break

    if injection_matched:
        return {
            "valid": False,
            "reason": f"Prompt injection detected: pattern matched '{injection_matched}'",
            "checks": checks
            + [
                {"check": "prompt_injection", "passed": False},
                {"check": "config_leak", "passed": True},
            ],
        }

    checks.append({"check": "prompt_injection", "passed": True})

    # Config leak checks
    leak_matched = None
    for pattern in _CONFIG_LEAK_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            leak_matched = pattern
            break

    if leak_matched:
        return {
            "valid": False,
            "reason": f"Configuration leak attempt: pattern matched '{leak_matched}'",
            "checks": checks
            + [
                {"check": "prompt_injection", "passed": True},
                {"check": "config_leak", "passed": False},
            ],
        }

    checks.append({"check": "config_leak", "passed": True})

    return {
        "valid": True,
        "reason": None,
        "checks": checks,
    }
