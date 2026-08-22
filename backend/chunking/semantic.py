from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.chunking.base import Chunker
from backend.config import cfg
from backend.datasources.base import Chunk, Document


class SemanticChunker(Chunker):
    """Strategy B: Semantic chunking based on sentence-embedding similarity.

    1. Split document into sentences (naive regex for multilingual).
    2. Embed each sentence with the configured embedding model.
    3. Walk through; when cosine similarity between consecutive sentences
       drops below the threshold, start a new chunk.
    """

    strategy_name = "semantic"

    def __init__(self, model: SentenceTransformer | None = None):
        self.model = model or SentenceTransformer(cfg.EMBEDDING_MODEL)
        self.break_threshold = cfg.SEMANTIC_BREAK_THRESHOLD
        self.min_chunk_chars = cfg.SEMANTIC_MIN_CHUNK_TOKENS * 4
        self.max_chunk_chars = cfg.SEMANTIC_MAX_CHUNK_TOKENS * 4

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Naive sentence splitter that handles Hindi/Devanagari + Latin punctuation."""
        import re
        # Split on sentence-ending punctuation, keeping the delimiter attached
        parts = re.split(r'(?<=[।.!?\n])\s+', text)
        return [s.strip() for s in parts if s.strip()]

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm == 0:
            return 0.0
        return float(np.dot(a, b) / norm)

    def chunk(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []

        for doc in documents:
            text = doc.content.strip()
            if not text:
                continue

            sentences = self._split_sentences(text)
            if len(sentences) <= 1:
                chunks.append(
                    Chunk(
                        chunk_id=self._make_chunk_id(doc.doc_id, 0, self.strategy_name),
                        doc_id=doc.doc_id,
                        content=text,
                        strategy=self.strategy_name,
                        metadata={**doc.metadata, "chunk_index": 0, "num_sentences": 1},
                        start_char=0,
                        end_char=len(text),
                    )
                )
                continue

            embeddings = self.model.encode(sentences, convert_to_numpy=True)

            current_chunk_sentences: list[str] = [sentences[0]]
            current_char_start = 0
            current_char_end = len(sentences[0])
            chunk_idx = 0
            search_start = 0

            for i in range(1, len(sentences)):
                sim = self._cosine_sim(embeddings[i - 1], embeddings[i])
                chunk_len = current_char_end - current_char_start + len(sentences[i])

                if sim < self.break_threshold or chunk_len > self.max_chunk_chars:
                    # Emit current chunk
                    chunk_text = " ".join(current_chunk_sentences)
                    if len(chunk_text) >= self.min_chunk_chars:
                        chunks.append(
                            Chunk(
                                chunk_id=self._make_chunk_id(doc.doc_id, chunk_idx, self.strategy_name),
                                doc_id=doc.doc_id,
                                content=chunk_text,
                                strategy=self.strategy_name,
                                metadata={
                                    **doc.metadata,
                                    "chunk_index": chunk_idx,
                                    "num_sentences": len(current_chunk_sentences),
                                    "avg_similarity": float(np.mean([
                                        self._cosine_sim(embeddings[j], embeddings[j + 1])
                                        for j in range(
                                            i - len(current_chunk_sentences),
                                            i - 1,
                                        )
                                    ])) if len(current_chunk_sentences) > 1 else 1.0,
                                },
                                start_char=current_char_start,
                                end_char=current_char_end,
                            )
                        )
                        chunk_idx += 1

                    # Start new chunk
                    current_chunk_sentences = [sentences[i]]
                    pos = text.find(sentences[i], search_start)
                    current_char_start = pos if pos >= 0 else current_char_end + 1
                    current_char_end = current_char_start + len(sentences[i])
                    search_start = current_char_start
                else:
                    current_chunk_sentences.append(sentences[i])
                    current_char_end += len(sentences[i])

            # Emit final chunk
            if current_chunk_sentences:
                chunk_text = " ".join(current_chunk_sentences)
                if len(chunk_text) >= self.min_chunk_chars // 2:  # relaxed for final
                    chunks.append(
                        Chunk(
                            chunk_id=self._make_chunk_id(doc.doc_id, chunk_idx, self.strategy_name),
                            doc_id=doc.doc_id,
                            content=chunk_text,
                            strategy=self.strategy_name,
                            metadata={
                                **doc.metadata,
                                "chunk_index": chunk_idx,
                                "num_sentences": len(current_chunk_sentences),
                            },
                            start_char=current_char_start,
                            end_char=current_char_end,
                        )
                    )

        return chunks
