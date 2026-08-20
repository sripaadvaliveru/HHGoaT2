from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

from backend.datasources.base import Chunk, Document


class Chunker(ABC):
    """Abstract base class for chunking strategies."""

    strategy_name: str = "base"

    @abstractmethod
    def chunk(self, documents: list[Document]) -> list[Chunk]:
        """Chunk a list of documents into smaller pieces."""
        ...

    @staticmethod
    def _make_chunk_id(doc_id: str, index: int, strategy: str) -> str:
        raw = f"{doc_id}_{index}_{strategy}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
