from __future__ import annotations

import re

from backend.config import cfg
from backend.datasources.base import RetrievalResult


def _extract_keywords(text: str) -> set[str]:
    """Extract meaningful keywords from text (lowercased, deduplicated)."""
    tokens = re.findall(r'[a-zA-Z0-9\u0900-\u097F]+', text.lower())
    return {t for t in tokens if len(t) > 2}


def check_grounding(
    answer: str,
    passages: list[RetrievalResult],
    min_overlap: float | None = None,
) -> tuple[bool, float, str]:
    """Check if the generated answer is grounded in the retrieved passages.

    Uses containment ratio: fraction of answer keywords found in passages.
    A short correct answer like "New Delhi" passes if those keywords exist in passages.

    Returns:
        (is_grounded, containment_score, explanation)
    """
    threshold = min_overlap or cfg.GROUNDING_MIN_OVERLAP

    if not passages:
        return False, 0.0, "No passages to ground against"

    answer_keywords = _extract_keywords(answer)
    passage_text = " ".join(p.chunk.content for p in passages)
    passage_keywords = _extract_keywords(passage_text)

    if not answer_keywords:
        return False, 0.0, "Answer contains no extractable keywords"

    found = answer_keywords & passage_keywords
    containment = len(found) / len(answer_keywords)

    if containment >= threshold:
        return True, containment, f"Grounded: {len(found)}/{len(answer_keywords)} answer keywords found in passages (containment={containment:.3f})"
    else:
        return False, containment, (
            f"Ungrounded: only {len(found)}/{len(answer_keywords)} answer keywords found "
            f"(containment={containment:.3f}, threshold={threshold})"
        )
