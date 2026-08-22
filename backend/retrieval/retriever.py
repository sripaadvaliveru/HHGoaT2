from __future__ import annotations

import time

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.config import cfg
from backend.datasources.base import Chunk, RetrievalResult
from backend.indexing.embedder import Embedder
from backend.indexing.offline_index import get_collection_name


class Retriever:
    """Query Chroma with configurable chunking-strategy selection."""

    def __init__(self, strategy: str = "fixed_size"):
        self.strategy = strategy
        self.collection_name = get_collection_name(strategy)
        self._client: chromadb.ClientAPI | None = None
        self._collection: chromadb.Collection | None = None
        self._embedder: Embedder | None = None

    @property
    def client(self) -> chromadb.ClientAPI:
        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=cfg.CHROMA_DIR,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return self._client

    @property
    def collection(self) -> chromadb.Collection:
        if self._collection is None:
            self._collection = self.client.get_collection(self.collection_name)
        return self._collection

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    def set_strategy(self, strategy: str) -> None:
        """Switch to a different chunking strategy's collection."""
        self.strategy = strategy
        self.collection_name = get_collection_name(strategy)
        self._collection = None  # force re-fetch

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> tuple[list[RetrievalResult], float]:
        """Retrieve top-k chunks for a query. Returns (results, elapsed_seconds)."""
        k = top_k or cfg.RETRIEVER_TOP_K
        t0 = time.perf_counter()

        # First: try metadata-matched search (exact query field match)
        try:
            meta_results = self.collection.get(
                where={"query": query.lower().strip()},
                limit=k,
                include=["documents", "metadatas"],
            )
            if meta_results and meta_results["ids"] and len(meta_results["ids"]) > 0:
                retrieval_results: list[RetrievalResult] = []
                for i, chunk_id in enumerate(meta_results["ids"]):
                    meta = meta_results["metadatas"][i] if meta_results["metadatas"] else {}
                    doc_content = meta_results["documents"][i] if meta_results["documents"] else ""
                    chunk = Chunk(
                        chunk_id=chunk_id,
                        doc_id=meta.get("doc_id", ""),
                        content=doc_content,
                        strategy=meta.get("strategy", self.strategy),
                        metadata=meta,
                    )
                    retrieval_results.append(
                        RetrievalResult(chunk=chunk, score=0.95, collection=self.collection_name)
                    )
                elapsed = time.perf_counter() - t0
                print(f"[Retriever] Metadata match: {len(retrieval_results)} results in {elapsed*1000:.0f}ms")
                return retrieval_results, elapsed
        except Exception:
            pass  # fall through to embedding search

        # Fallback: embedding similarity search
        query_emb = self.embedder.embed_single(query)
        results = self.collection.query(
            query_embeddings=[query_emb.tolist()],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        retrieval_results = []
        if results and results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i]
                score = 1.0 - distance

                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                doc_content = results["documents"][0][i] if results["documents"] else ""

                chunk = Chunk(
                    chunk_id=chunk_id,
                    doc_id=meta.get("doc_id", ""),
                    content=doc_content,
                    strategy=meta.get("strategy", self.strategy),
                    metadata=meta,
                )

                retrieval_results.append(
                    RetrievalResult(chunk=chunk, score=score, collection=self.collection_name)
                )

        elapsed = time.perf_counter() - t0
        print(f"[Retriever] Embedding search: {len(retrieval_results)} results in {elapsed*1000:.0f}ms")
        return retrieval_results, elapsed

    def retrieve_all_strategies(
        self,
        query: str,
        top_k: int | None = None,
    ) -> dict[str, list[RetrievalResult]]:
        """Retrieve from all three collections for comparison (stateless)."""
        strategies = ["fixed_size", "semantic", "metadata_aware"]
        results = {}
        for strat in strategies:
            retriever = Retriever(strategy=strat)
            hits, _ = retriever.retrieve(query, top_k)
            results[strat] = hits
        return results
