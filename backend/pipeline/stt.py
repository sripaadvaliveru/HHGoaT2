from __future__ import annotations

import asyncio
import time

import httpx

from backend.config import cfg


async def transcribe_audio(audio_bytes: bytes) -> tuple[str, float]:
    """Transcribe audio via Sarvam API with retry logic.

    Returns (transcript_text, elapsed_seconds).
    """
    if not cfg.SARVAM_API_KEY:
        # Stub mode: return a placeholder
        return "[STUB] This is a placeholder transcript. Wire up SARVAM_API_KEY.", 0.0

    t0 = time.perf_counter()
    last_error: Exception | None = None

    for attempt in range(cfg.SARVAM_MAX_RETRIES):
        try:
            async with httpx.AsyncClient(timeout=cfg.SARVAM_TIMEOUT) as client:
                response = await client.post(
                    cfg.SARVAM_API_URL,
                    headers={
                        "api-subscription-key": cfg.SARVAM_API_KEY,
                    },
                    files={
                        "file": ("audio.wav", audio_bytes, "audio/wav"),
                    },
                    data={
                        "language_code": cfg.LANGUAGE,
                    },
                )
                response.raise_for_status()
                data = response.json()
                transcript = data.get("transcript", "")
                elapsed = time.perf_counter() - t0
                return transcript, elapsed

        except (httpx.TimeoutException, httpx.HTTPStatusError) as e:
            last_error = e
            if attempt < cfg.SARVAM_MAX_RETRIES - 1:
                wait = 0.5 * (2 ** attempt)  # exponential backoff
                await asyncio.sleep(wait)

    elapsed = time.perf_counter() - t0
    raise RuntimeError(
        f"Sarvam STT failed after {cfg.SARVAM_MAX_RETRIES} retries: {last_error}"
    )


def transcribe_audio_sync(audio_bytes: bytes) -> tuple[str, float]:
    """Synchronous wrapper around the async Sarvam STT call."""
    import asyncio
    import concurrent.futures

    async def _run():
        return await transcribe_audio(audio_bytes)

    try:
        # Try to get existing running loop (called from async context like FastAPI)
        loop = asyncio.get_running_loop()
        # We're inside an event loop — run in a thread to avoid blocking
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, _run())
            return future.result(timeout=cfg.SARVAM_TIMEOUT + 10)
    except RuntimeError:
        # No running loop — safe to use asyncio.run directly
        return asyncio.run(_run())
