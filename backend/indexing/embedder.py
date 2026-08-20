from __future__ import annotations

import time

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import cfg


class Embedder:
    """Batched sentence-transformer embedder wrapping multilingual-e5-base."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or cfg.EMBEDDING_MODEL
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        return cfg.EMBEDDING_DIM

    def embed(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Embed a list of texts in batches. Returns (N, dim) array."""
        t0 = time.perf_counter()
        embeddings = self.model.encode(
            texts,
            batch_size=cfg.EMBEDDING_BATCH_SIZE,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2 normalize for cosine via dot product
        )
        elapsed = time.perf_counter() - t0
        print(f"[Embedder] Embedded {len(texts)} texts in {elapsed:.2f}s")
        return embeddings

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single query text (wraps in list)."""
        return self.embed([text])[0]
