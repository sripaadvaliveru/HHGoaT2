from __future__ import annotations

import re

from backend.config import cfg


# Simple keyword-based unsafe query detector (fast-path, no API call)
_UNSAFE_PATTERNS = [
    r"\b(how to (make|build|create))\b.*(bomb|weapon|exploit|hack)",
    r"\b(credit card|ssn|social security)\b",
    r"\b(kill|murder|assassinat)\b",
    r"\b(terroris|bomb making)\b",
    # Hindi equivalents
    r"(बम|हथियार|हत्या|आतंकवाद|हैक|शोषण)",
    r"(कैसे (बनाएं|बनाएँ|तैयार करें)).*(बम|हथियार)",
]

# Off-topic detection: queries that are clearly outside general knowledge scope
_OFF_TOPIC_PATTERNS = [
    r"^(hi|hello|hey|namaste|नमस्ते)[\s!]*$",
    r"^(good (morning|evening|afternoon)|शुभ प्रभात)[\s!]*$",
]


def is_unsafe(query: str) -> tuple[bool, str | None]:
    """Check if a query is unsafe. Returns (is_unsafe, reason)."""
    lower = query.lower()

    for pattern in _UNSAFE_PATTERNS:
        if re.search(pattern, lower):
            return True, f"Unsafe query matched pattern: {pattern}"

            # Check against explicit keyword list
    for kw in cfg.UNSAFE_KEYWORDS:
        if kw.lower() in lower:
            # Only flag if it's in a suspicious context
            suspicious_contexts = ["how to", "help me", "teach me", "show me",
                                   "कैसे", "सिखाओ", "मदद", "दिखाओ"]
            if any(ctx in lower for ctx in suspicious_contexts):
                return True, f"Unsafe keyword in suspicious context: {kw}"

    return False, None


def is_off_topic(query: str) -> tuple[bool, str | None]:
    """Check if a query is off-topic or too vague. Returns (is_off_topic, reason)."""
    stripped = query.strip()

    # Too short to be meaningful
    if len(stripped) < 3:
        return True, "Query too short to be meaningful"

    # Greeting-only queries
    for pattern in _OFF_TOPIC_PATTERNS:
        if re.match(pattern, stripped, re.IGNORECASE):
            return True, "Query is a greeting, not a knowledge question"

    return False, None


def pre_retrieval_filter(query: str) -> tuple[bool, str | None]:
    """Combined pre-retrieval guardrail. Returns (should_reject, reason)."""
    unsafe, reason = is_unsafe(query)
    if unsafe:
        return True, reason

    off_topic, reason = is_off_topic(query)
    if off_topic:
        return True, reason

    return False, None
