from __future__ import annotations

from backend.chunking.base import Chunker
from backend.config import cfg
from backend.datasources.base import Chunk, Document


class FixedSizeChunker(Chunker):
    """Strategy A: Fixed-size chunking with character-level overlap.

    Splits document content into fixed-size windows measured in characters
    (approximated from token count * 4 chars/token for multilingual text),
    with configurable overlap to preserve cross-boundary context.
    """

    strategy_name = "fixed_size"

    def __init__(
        self,
        chunk_tokens: int | None = None,
        overlap_tokens: int | None = None,
    ):
        # ~4 chars per token is a conservative estimate for Hindi/Devanagari
        chars_per_token = 4
        self.chunk_size = (chunk_tokens or cfg.FIXED_CHUNK_TOKENS) * chars_per_token
        self.overlap = (overlap_tokens or cfg.FIXED_CHUNK_OVERLAP) * chars_per_token

    def chunk(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []

        for doc in documents:
            text = doc.content.strip()
            if not text:
                continue

            start = 0
            idx = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                piece = text[start:end]

                chunks.append(
                    Chunk(
                        chunk_id=self._make_chunk_id(doc.doc_id, idx, self.strategy_name),
                        doc_id=doc.doc_id,
                        content=piece,
                        strategy=self.strategy_name,
                        metadata={**doc.metadata, "chunk_index": idx},
                        start_char=start,
                        end_char=end,
                    )
                )
                start += self.chunk_size - self.overlap
                idx += 1

        return chunks
