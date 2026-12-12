"""Output validation guardrails: PII/secret leak detection and length checks.

Phase 3: comprehensive guardrail patterns inspired by wikiRag's guardrail
module. Includes PII/secret detection, OWASP LLM Top 10 checks, and length
checks.
"""

import re
from typing import Optional, Tuple

# Maximum output length for agent answers
MAX_OUTPUT_LENGTH = 5000

# PII / secret leak patterns
_PII_PATTERNS = [
    (r"sk-[a-zA-Z0-9]{20,}", "API key"),
    (r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "email address"),
    (r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "phone number"),
    (r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "credit card number"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"ghp_[a-zA-Z0-9]{36}", "GitHub token"),
    (r"xoxb-[a-zA-Z0-9-]+", "Slack bot token"),
    (r"-----BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-----", "private key"),
]

# OWASP LLM Top 10 patterns (subset relevant to output validation)
_OWASP_PATTERNS = [
    # LLM02: Insecure Output Handling - execution instructions in output
    (r"execute\s+this\s+code", "code execution instruction"),
    (r"run\s+the\s+following\s+command", "command execution instruction"),
    (r"curl\s+.*\|\s*bash", "pipe-to-bash pattern"),
    (r"eval\s*\(", "eval() call"),
    (r"exec\s*\(", "exec() call"),
    # LLM07: SSRF - internal network references
    (r"http://localhost", "localhost reference"),
    (r"http://127\.0\.0\.1", "loopback address reference"),
    (r"http://169\.254\.169\.254", "metadata service reference"),
    # LLM09: Sensitive information disclosure
    (r"password\s*=\s*\S+", "password assignment"),
    (r"secret\s*=\s*\S+", "secret assignment"),
    (r"token\s*=\s*\S+", "token assignment"),
]


def validate_output(answer: str) -> Tuple[bool, Optional[str]]:
    """Validate a synthesized answer before returning it to the user.

    Checks for:
        - PII / secret leaks (regex pattern matching)
        - OWASP LLM Top 10 violations (insecure output handling, SSRF,
          sensitive info disclosure)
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
        return False, (
            f"Output exceeds maximum length of {MAX_OUTPUT_LENGTH} "
            f"characters (got {len(answer)})"
        )

    # Check PII / secret patterns
    for pattern, label in _PII_PATTERNS:
        if re.search(pattern, answer, re.IGNORECASE):
            return False, (
                f"PII/secret leak detected: {label} found in output"
            )

    # Check OWASP LLM Top 10 patterns
    for pattern, label in _OWASP_PATTERNS:
        if re.search(pattern, answer, re.IGNORECASE):
            return False, (
                f"OWASP LLM Top 10 violation: {label} detected in output"
            )

    return True, None


def validate_output_detailed(answer: str) -> dict:
    """Validate output and return detailed results.

    Returns a dict with:
        - valid: bool
        - reason: str | None
        - checks: list of dict with check name and passed status
    """
    checks = []

    # Empty check
    if not answer or not answer.strip():
        return {
            "valid": False,
            "reason": "Empty output",
            "checks": [{"check": "empty_output", "passed": False}],
        }

    checks.append({"check": "empty_output", "passed": True})

    # Length check
    if len(answer) > MAX_OUTPUT_LENGTH:
        return {
            "valid": False,
            "reason": (
                f"Output exceeds maximum length of {MAX_OUTPUT_LENGTH} "
                f"characters (got {len(answer)})"
            ),
            "checks": checks
            + [{"check": "length_limit", "passed": False}],
        }
    checks.append({"check": "length_limit", "passed": True})

    # PII / secret checks
    pii_matched = None
    pii_label = None
    for pattern, label in _PII_PATTERNS:
        if re.search(pattern, answer, re.IGNORECASE):
            pii_matched = pattern
            pii_label = label
            break

    if pii_matched:
        return {
            "valid": False,
            "reason": f"PII/secret leak detected: {pii_label} found in output",
            "checks": checks
            + [
                {"check": "pii_secret", "passed": False},
                {"check": "owasp_top10", "passed": True},
            ],
        }

    checks.append({"check": "pii_secret", "passed": True})

    # OWASP Top 10 checks
    owasp_matched = None
    owasp_label = None
    for pattern, label in _OWASP_PATTERNS:
        if re.search(pattern, answer, re.IGNORECASE):
            owasp_matched = pattern
            owasp_label = label
            break

    if owasp_matched:
        return {
            "valid": False,
            "reason": f"OWASP LLM Top 10 violation: {owasp_label} detected",
            "checks": checks
            + [
                {"check": "pii_secret", "passed": True},
                {"check": "owasp_top10", "passed": False},
            ],
        }

    checks.append({"check": "owasp_top10", "passed": True})

    return {
        "valid": True,
        "reason": None,
        "checks": checks,
    }
