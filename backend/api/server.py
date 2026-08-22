from __future__ import annotations

import base64
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.datasources.base import PipelineInput
from backend.pipeline.harness import RAGPipeline

app = FastAPI(title="Voice RAG API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Pre-initialize pipelines for each strategy
_pipelines: dict[str, RAGPipeline] = {}


def get_pipeline(strategy: str = "fixed_size") -> RAGPipeline:
    if strategy not in _pipelines:
        _pipelines[strategy] = RAGPipeline(strategy=strategy)
    return _pipelines[strategy]


# ── Request / Response Models ────────────────────────────────────────────

class TextQueryRequest(BaseModel):
    query: str
    strategy: str = "fixed_size"
    retrieval_only: bool = False


class VoiceQueryRequest(BaseModel):
    audio_base64: str
    strategy: str = "fixed_size"
    retrieval_only: bool = False


class PipelineResponse(BaseModel):
    transcript: str | None = None
    answer: str | None = None
    passages: list[dict] = []
    grounded: bool = True
    rejected: bool = False
    reject_reason: str | None = None
    timings: dict[str, float] = {}
    latency_ms: float = 0.0


def _sanitize(value):
    """Convert numpy/pandas types to native Python for JSON serialization."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    return value


def _passage_dict(r):
    return {
        "chunk_id": r.chunk.chunk_id,
        "content": r.chunk.content[:500],
        "score": round(float(r.score), 4),
        "doc_id": r.chunk.doc_id,
        "metadata": {k: _sanitize(v) for k, v in r.chunk.metadata.items()},
    }


# ── Endpoints ────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "strategies": ["fixed_size", "semantic", "metadata_aware"]}


@app.post("/api/query", response_model=PipelineResponse)
async def query_text(req: TextQueryRequest):
    pipeline = get_pipeline(req.strategy)
    pipeline_input = PipelineInput(query=req.query, retrieval_only=req.retrieval_only)

    t0 = time.perf_counter()
    output = pipeline.run(pipeline_input)
    latency = time.perf_counter() - t0

    return PipelineResponse(
        transcript=output.transcript,
        answer=output.answer,
        passages=[_passage_dict(r) for r in output.passages],
        grounded=output.grounded,
        rejected=output.rejected,
        reject_reason=output.reject_reason,
        timings={k: _sanitize(v) for k, v in output.timings.items()},
        latency_ms=round(latency * 1000, 1),
    )


@app.post("/api/voice", response_model=PipelineResponse)
async def query_voice(req: VoiceQueryRequest):
    try:
        audio_bytes = base64.b64decode(req.audio_base64)
        print(f"[VOICE] Received {len(audio_bytes)} bytes of audio")
        if len(audio_bytes) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio too large (max 5MB)")
    except HTTPException:
        raise
    except Exception as e:
        print(f"[VOICE] Failed to decode base64: {e}")
        raise HTTPException(status_code=400, detail="Invalid base64 audio")

    pipeline = get_pipeline(req.strategy)
    pipeline_input = PipelineInput(query="", audio_bytes=audio_bytes, retrieval_only=req.retrieval_only)

    t0 = time.perf_counter()
    try:
        output = pipeline.run(pipeline_input)
    except Exception as e:
        print(f"[VOICE] Pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")
    latency = time.perf_counter() - t0

    print(f"[VOICE] transcript={output.transcript}, rejected={output.rejected}, latency={latency*1000:.0f}ms")

    return PipelineResponse(
        transcript=output.transcript,
        answer=output.answer,
        passages=[_passage_dict(r) for r in output.passages],
        grounded=output.grounded,
        rejected=output.rejected,
        reject_reason=output.reject_reason,
        timings={k: _sanitize(v) for k, v in output.timings.items()},
        latency_ms=round(latency * 1000, 1),
    )


@app.get("/api/strategies")
async def list_strategies():
    return {
        "strategies": [
            {"id": "fixed_size", "name": "Fixed-Size with Overlap"},
            {"id": "semantic", "name": "Semantic Chunking"},
            {"id": "metadata_aware", "name": "Metadata-Aware"},
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
