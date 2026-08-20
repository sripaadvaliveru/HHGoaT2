from __future__ import annotations

from backend.config import cfg
from backend.datasources.base import RetrievalResult


def check_confidence(results: list[RetrievalResult]) -> tuple[bool, str | None]:
    """Check if retrieval results have sufficient confidence.

    Returns (is_confident, reason).
    If the top-1 similarity score is below the threshold, we consider the
    retrieval insufficient for grounded generation.
    """
    if not results:
        return False, "No retrieval results returned"

    top_score = results[0].score
    if top_score < cfg.CONFIDENCE_THRESHOLD:
        return False, (
            f"Top similarity score {top_score:.3f} is below "
            f"threshold {cfg.CONFIDENCE_THRESHOLD}"
        )

    return True, None
