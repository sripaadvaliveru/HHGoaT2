from __future__ import annotations

import re

from backend.config import cfg
from backend.datasources.base import RetrievalResult


def _extract_keywords(text: str) -> set[str]:
    """Extract meaningful keywords from text (lowercased, deduplicated)."""
    # Tokenize: keep alphanumeric + Devanagari characters
    tokens = re.findall(r'[a-zA-Z0-9\u0900-\u097F]+', text.lower())
    # Filter very short tokens
    return {t for t in tokens if len(t) > 2}


def check_grounding(
    answer: str,
    passages: list[RetrievalResult],
    min_overlap: float | None = None,
) -> tuple[bool, float, str]:
    """Check if the generated answer is grounded in the retrieved passages.

    Uses keyword Jaccard overlap between the answer and the combined passage text.

    Returns:
        (is_grounded, overlap_score, explanation)
    """
    threshold = min_overlap or cfg.GROUNDING_MIN_OVERLAP

    if not passages:
        return False, 0.0, "No passages to ground against"

    answer_keywords = _extract_keywords(answer)
    passage_text = " ".join(p.chunk.content for p in passages)
    passage_keywords = _extract_keywords(passage_text)

    if not answer_keywords:
        return False, 0.0, "Answer contains no extractable keywords"

    intersection = answer_keywords & passage_keywords
    union = answer_keywords | passage_keywords

    overlap = len(intersection) / len(union) if union else 0.0

    if overlap >= threshold:
        return True, overlap, f"Grounded: {len(intersection)} keywords overlap (Jaccard={overlap:.3f})"
    else:
        return False, overlap, (
            f"Ungrounded: only {len(intersection)} keyword overlap "
            f"(Jaccard={overlap:.3f}, threshold={threshold})"
        )
