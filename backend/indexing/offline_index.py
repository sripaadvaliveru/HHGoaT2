from __future__ import annotations

import json
import time
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.chunking.base import Chunker
from backend.chunking.fixed_size import FixedSizeChunker
from backend.chunking.metadata_aware import MetadataAwareChunker
from backend.chunking.semantic import SemanticChunker
from backend.config import cfg
from backend.datasources.base import DataSource, Document
from backend.datasources.msmarco import MSMARCODataSource
from backend.indexing.embedder import Embedder


def get_chunker(strategy: str) -> Chunker:
    if strategy == "fixed_size":
        return FixedSizeChunker()
    elif strategy == "semantic":
        return SemanticChunker()
    elif strategy == "metadata_aware":
        return MetadataAwareChunker()
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")


def get_collection_name(strategy: str) -> str:
    mapping = {
        "fixed_size": cfg.CHROMA_COLLECTION_FIXED,
        "semantic": cfg.CHROMA_COLLECTION_SEMANTIC,
        "metadata_aware": cfg.CHROMA_COLLECTION_METADATA,
    }
    return mapping[strategy]


def index_strategy(
    client: chromadb.ClientAPI,
    documents: list[Document],
    strategy: str,
    embedder: Embedder,
) -> dict:
    """Run one chunking strategy, embed, and store in Chroma."""
    t0 = time.perf_counter()

    # 1. Chunk
    chunker = get_chunker(strategy)
    chunks = chunker.chunk(documents)
    chunk_time = time.perf_counter() - t0
    print(f"  [{strategy}] Chunked {len(documents)} docs → {len(chunks)} chunks in {chunk_time:.2f}s")

    if not chunks:
        return {"strategy": strategy, "chunks": 0, "chunk_time": chunk_time, "embed_time": 0, "store_time": 0, "total_time": chunk_time}

    # 2. Embed
    t1 = time.perf_counter()
    texts = [c.content for c in chunks]
    embeddings = embedder.embed(texts, show_progress=True)
    embed_time = time.perf_counter() - t1
    print(f"  [{strategy}] Embedded {len(texts)} chunks in {embed_time:.2f}s")

    # 3. Store in Chroma (batch upsert to avoid memory issues)
    collection_name = get_collection_name(strategy)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    t2 = time.perf_counter()
    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_emb = embeddings[i : i + batch_size]

        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.content for c in batch],
            embeddings=batch_emb.tolist(),
            metadatas=[
                {
                    "doc_id": str(c.doc_id),
                    "strategy": str(c.strategy),
                    "chunk_index": int(c.metadata.get("chunk_index", 0)),
                    "query": str(c.metadata.get("query", "")),
                    "query_id": int(c.metadata.get("query_id", -1)),
                    "is_relevant": bool(c.metadata.get("is_relevant", False)),
                    "language": str(c.metadata.get("language", "")),
                    "source": str(c.metadata.get("source", "")),
                }
                for c in batch
            ],
        )
    store_time = time.perf_counter() - t2
    total_time = time.perf_counter() - t0

    print(f"  [{strategy}] Stored {len(chunks)} chunks in Chroma in {store_time:.2f}s")
    print(f"  [{strategy}] Total: {total_time:.2f}s")

    return {
        "strategy": strategy,
        "chunks": len(chunks),
        "chunk_time": chunk_time,
        "embed_time": embed_time,
        "store_time": store_time,
        "total_time": total_time,
    }


def run_offline_indexing(
    datasource: DataSource | None = None,
    strategies: list[str] | None = None,
) -> list[dict]:
    """Full offline indexing pipeline.

    1. Load documents from the data source.
    2. For each strategy, chunk → embed → store in a separate Chroma collection.
    3. Return timing stats.
    """
    datasource = datasource or MSMARCODataSource()
    strategies = strategies or ["fixed_size", "semantic", "metadata_aware"]

    print("=" * 60)
    print("OFFLINE INDEXING PIPELINE")
    print("=" * 60)

    # Load documents
    docs, load_time = datasource.load_with_timing(max_samples=cfg.DATASET_MAX_SAMPLES)
    print(f"Loaded {len(docs)} documents in {load_time:.2f}s")
    print()

    # Prepare Chroma
    client = chromadb.PersistentClient(
        path=cfg.CHROMA_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )

    # Embedder (singleton — reused across strategies)
    embedder = Embedder()

    # Index each strategy
    results = []
    for strategy in strategies:
        print(f"\n--- Indexing: {strategy} ---")
        result = index_strategy(client, docs, strategy, embedder)
        results.append(result)
        print()

    # Write manifest
    manifest = {
        "dataset": cfg.DATASET_NAME,
        "subset": cfg.DATASET_SUBSET,
        "num_documents": len(docs),
        "load_time": load_time,
        "strategies": results,
    }
    manifest_path = Path(cfg.CHROMA_DIR) / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Manifest written to {manifest_path}")

    print("\n" + "=" * 60)
    print("INDEXING COMPLETE")
    print("=" * 60)
    for r in results:
        print(f"  {r['strategy']:20s} → {r['chunks']:6d} chunks  ({r['total_time']:.2f}s)")

    return results


if __name__ == "__main__":
    run_offline_indexing()
