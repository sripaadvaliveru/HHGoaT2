from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A single raw document loaded from a data source."""
    doc_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A chunk produced by a chunking strategy."""
    chunk_id: str
    doc_id: str
    content: str
    strategy: str
    metadata: dict[str, Any] = field(default_factory=dict)
    start_char: int = 0
    end_char: int = 0


@dataclass
class RetrievalResult:
    """A single retrieval hit."""
    chunk: Chunk
    score: float
    collection: str


@dataclass
class PipelineInput:
    """Typed input to the full RAG pipeline."""
    query: str
    audio_bytes: bytes | None = None
    language: str = "hi"
    retrieval_only: bool = False


@dataclass
class PipelineOutput:
    """Typed output from the full RAG pipeline."""
    transcript: str | None = None
    answer: str | None = None
    passages: list[RetrievalResult] = field(default_factory=list)
    grounded: bool = True
    rejected: bool = False
    reject_reason: str | None = None
    timings: dict[str, float] = field(default_factory=dict)


class DataSource(ABC):
    """Abstract base class for data sources.

    Subclass this to plug in a different corpus without changing
    chunking / retrieval / generation code.
    """

    @abstractmethod
    def load(self, max_samples: int | None = None) -> list[Document]:
        """Load documents from the source.

        Args:
            max_samples: Optional cap on number of documents to load.

        Returns:
            List of Document objects ready for chunking.
        """
        ...

    def load_with_timing(self, max_samples: int | None = None) -> tuple[list[Document], float]:
        """Load documents and return the elapsed time in seconds."""
        t0 = time.perf_counter()
        docs = self.load(max_samples)
        elapsed = time.perf_counter() - t0
        return docs, elapsed
