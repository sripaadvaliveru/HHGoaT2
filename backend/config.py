from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
load_dotenv()


@dataclass(frozen=True)
class Config:
    # ── Paths ────────────────────────────────────────────────────────────
    CHROMA_DIR: str = field(
        default_factory=lambda: os.getenv("CHROMA_DIR", "./chroma_db")
    )

    # ── Dataset ──────────────────────────────────────────────────────────
    DATASET_NAME: str = "ai4bharat/MSMARCO-XI"
    DATASET_SUBSET: str = "default"  # HuggingFace config name
    LANGUAGE: str = "hi"             # primary language + Sarvam STT code
    DATASET_SPLIT: str = "train"
    DATASET_MAX_SAMPLES: int = 500  # cap for indexing speed

    # ── Chunking ─────────────────────────────────────────────────────────
    FIXED_CHUNK_TOKENS: int = 512
    FIXED_CHUNK_OVERLAP: int = 128
    SEMANTIC_BREAK_THRESHOLD: float = 0.6  # cosine sim below this → break
    SEMANTIC_MIN_CHUNK_TOKENS: int = 100
    SEMANTIC_MAX_CHUNK_TOKENS: int = 768

    # ── Embeddings ───────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-base"
    EMBEDDING_DIM: int = 768
    EMBEDDING_BATCH_SIZE: int = 64

    # ── Chroma collection names (one per chunking strategy) ──────────────
    CHROMA_COLLECTION_FIXED: str = "chunks_fixed"
    CHROMA_COLLECTION_SEMANTIC: str = "chunks_semantic"
    CHROMA_COLLECTION_METADATA: str = "chunks_metadata"

    # ── Retriever ────────────────────────────────────────────────────────
    RETRIEVER_TOP_K: int = 5
    CONFIDENCE_THRESHOLD: float = 0.35  # top-1 sim below this → "no confident answer"

    # ── Guardrails ───────────────────────────────────────────────────────
    GROUNDING_MIN_OVERLAP: float = 0.05  # Jaccard of keywords between answer & passages
    UNSAFE_KEYWORDS: list[str] = field(default_factory=lambda: [
        "hack", "exploit", "bomb", "kill", "attack",
        "malware", "phishing", "credit card", "ssn",
    ])

    # ── LLM (Groq cloud — free tier, sub-200ms) ──────────────────────────
    GROQ_API_KEY: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "")
    )
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_TIMEOUT: float = 10.0
    GROQ_MAX_RETRIES: int = 3

    SARVAM_API_KEY: str = field(
        default_factory=lambda: os.getenv("SARVAM_API_KEY", "")
    )
    SARVAM_API_URL: str = "https://api.sarvam.ai/speech-to-text"
    SARVAM_TIMEOUT: float = 5.0
    SARVAM_MAX_RETRIES: int = 3

    # ── Pipeline ─────────────────────────────────────────────────────────
    RETRIEVAL_TIMEOUT: float = 1.0
    PIPELINE_TOTAL_TIMEOUT: float = 10.0

    # ── Benchmarking ─────────────────────────────────────────────────────
    BENCHMARK_BATCH_SIZE: int = 30


cfg = Config()
