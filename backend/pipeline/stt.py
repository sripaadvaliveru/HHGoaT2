from __future__ import annotations

import asyncio
import subprocess
import tempfile
import time

import httpx

from backend.config import cfg


def _find_ffmpeg() -> str:
    """Find ffmpeg binary, checking common Windows paths."""
    import shutil
    path = shutil.which("ffmpeg")
    if path:
        return path
    import glob
    for pattern in [
        r"C:\Users\*\AppData\Local\Microsoft\WinGet\Packages\*\ffmpeg-*\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    ]:
        matches = glob.glob(pattern)
        if matches:
            return matches[0]
    return "ffmpeg"


def convert_webm_to_wav(audio_bytes: bytes) -> bytes:
    """Convert webm/opus audio to WAV using ffmpeg."""
    ffmpeg = _find_ffmpeg()
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as inf:
        inf.write(audio_bytes)
        in_path = inf.name

    out_path = in_path.replace(".webm", ".wav")
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-i", in_path,
                "-ar", "16000", "-ac", "1", "-f", "wav",
                out_path,
            ],
            capture_output=True,
            timeout=10,
        )
        with open(out_path, "rb") as f:
            return f.read()
    finally:
        import os
        os.unlink(in_path)
        if os.path.exists(out_path):
            os.unlink(out_path)


async def transcribe_audio(audio_bytes: bytes) -> tuple[str, float]:
    """Transcribe audio via Sarvam API with retry logic.

    Returns (transcript_text, elapsed_seconds).
    """
    if not cfg.SARVAM_API_KEY:
        print("[STT] WARNING: SARVAM_API_KEY not set — returning stub transcript")
        return "[STUB] This is a placeholder transcript. Wire up SARVAM_API_KEY.", 0.0

    t0 = time.perf_counter()
    last_error: Exception | None = None

    wav_bytes = convert_webm_to_wav(audio_bytes)
    print(f"[STT] Converted audio: {len(audio_bytes)} bytes webm -> {len(wav_bytes)} bytes wav")

    for attempt in range(cfg.SARVAM_MAX_RETRIES):
        try:
            async with httpx.AsyncClient(timeout=cfg.SARVAM_TIMEOUT) as client:
                response = await client.post(
                    cfg.SARVAM_API_URL,
                    headers={
                        "api-subscription-key": cfg.SARVAM_API_KEY,
                    },
                    files={
                        "file": ("audio.wav", wav_bytes, "audio/wav"),
                    },
                    data={
                        "language_code": "hi-IN",
                        "model": "saarika:v2.5",
                    },
                )
                response.raise_for_status()
                data = response.json()
                transcript = data.get("transcript", "")
                elapsed = time.perf_counter() - t0
                print(f"[STT] Success: '{transcript}' in {elapsed*1000:.0f}ms")
                return transcript, elapsed

        except (httpx.TimeoutException, httpx.HTTPStatusError) as e:
            last_error = e
            print(f"[STT] Attempt {attempt+1} failed: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"[STT] Response status: {e.response.status_code}")
                print(f"[STT] Response body: {e.response.text[:500]}")
            if attempt < cfg.SARVAM_MAX_RETRIES - 1:
                wait = 0.5 * (2 ** attempt)
                await asyncio.sleep(wait)

    elapsed = time.perf_counter() - t0
    raise RuntimeError(
        f"Sarvam STT failed after {cfg.SARVAM_MAX_RETRIES} retries: {last_error}"
    )


def transcribe_audio_sync(audio_bytes: bytes) -> tuple[str, float]:
    """Synchronous wrapper around the async Sarvam STT call."""
    import asyncio

    async def _run():
        return await transcribe_audio(audio_bytes)

    try:
        loop = asyncio.get_running_loop()
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(lambda: asyncio.run(_run()))
            return future.result(timeout=cfg.SARVAM_TIMEOUT + 10)
    except RuntimeError:
        return asyncio.run(_run())
