from __future__ import annotations

import time

from backend.datasources.base import PipelineInput, PipelineOutput
from backend.guardrails.confidence import check_confidence
from backend.guardrails.grounding_check import check_grounding
from backend.guardrails.pre_retrieval import pre_retrieval_filter
from backend.pipeline.llm import generate_answer
from backend.pipeline.stt import transcribe_audio_sync
from backend.retrieval.retriever import Retriever


class RAGPipeline:
    """End-to-end RAG pipeline: STT → retrieval → generation.

    Wraps all stages with typed I/O, timing, retry logic (via sub-modules),
    and guardrails.
    """

    def __init__(self, strategy: str = "fixed_size"):
        self.retriever = Retriever(strategy=strategy)
        self.strategy = strategy

    def run(self, pipeline_input: PipelineInput) -> PipelineOutput:
        """Execute the full pipeline."""
        timings: dict[str, float] = {}
        total_t0 = time.perf_counter()

        output = PipelineOutput()

        # ── Stage 1: Speech-to-Text (if audio provided) ─────────────────
        query = pipeline_input.query
        if pipeline_input.audio_bytes:
            t_stage = time.perf_counter()
            try:
                stt_text, stt_time = transcribe_audio_sync(pipeline_input.audio_bytes)
                timings["stt"] = stt_time
                query = stt_text
                output.transcript = stt_text
            except RuntimeError as e:
                timings["stt"] = time.perf_counter() - t_stage
                output.timings = timings
                output.rejected = True
                output.reject_reason = f"STT failed: {e}"
                return output

        output.transcript = query

        # ── Stage 2: Pre-retrieval guardrails ───────────────────────────
        reject, reason = pre_retrieval_filter(query)
        if reject:
            output.rejected = True
            output.reject_reason = reason
            output.timings = timings
            return output

        # ── Stage 3: Retrieval ──────────────────────────────────────────
        t_stage = time.perf_counter()
        try:
            results, retrieval_time = self.retriever.retrieve(query)
            timings["retrieval"] = retrieval_time
        except Exception as e:
            timings["retrieval"] = time.perf_counter() - t_stage
            output.timings = timings
            output.rejected = True
            output.reject_reason = f"Retrieval failed: {e}"
            return output

        output.passages = results

        # ── Stage 4: Confidence check ───────────────────────────────────
        is_confident, conf_reason = check_confidence(results)
        if not is_confident:
            output.answer = "I don't have grounded information for that."
            output.grounded = False
            output.timings = timings
            return output

        # ── Skip generation if retrieval-only mode ──────────────────────
        if pipeline_input.retrieval_only:
            output.answer = None
            output.grounded = True
            timings["total"] = time.perf_counter() - total_t0
            output.timings = timings
            return output

        # ── Stage 5: Generation ─────────────────────────────────────────
        t_stage = time.perf_counter()
        try:
            context = [r.chunk.content for r in results]
            answer, gen_time = generate_answer(query, context)
            timings["generation"] = gen_time
            output.answer = answer
        except RuntimeError as e:
            timings["generation"] = time.perf_counter() - t_stage
            output.timings = timings
            output.rejected = True
            output.reject_reason = f"Generation failed: {e}"
            return output

        # ── Stage 6: Post-generation grounding check ────────────────────
        # Skip if the LLM already said it doesn't have grounded info
        already_ungrounded = "don't have grounded" in answer.lower() or "no grounded" in answer.lower()
        if already_ungrounded:
            output.grounded = False
        else:
            is_grounded, overlap_score, grounding_note = check_grounding(answer, results)
            output.grounded = is_grounded

            if not is_grounded:
                output.answer = (
                    f"I don't have grounded information for that. "
                    f"(Grounding check: {grounding_note})"
                )

        timings["grounding_check"] = 0.0  # negligible
        timings["total"] = time.perf_counter() - total_t0
        output.timings = timings

        return output

    def run_with_timing(self, pipeline_input: PipelineInput) -> tuple[PipelineOutput, float]:
        """Run and also return total wall-clock time."""
        t0 = time.perf_counter()
        output = self.run(pipeline_input)
        total = time.perf_counter() - t0
        output.timings["total_wall"] = total
        return output, total
