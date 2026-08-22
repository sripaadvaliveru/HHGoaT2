from __future__ import annotations

import time

import httpx

from backend.config import cfg


def generate_answer(
    query: str,
    context_passages: list[str],
    temperature: float = 0.2,
) -> tuple[str, float]:
    """Generate a grounded answer using Groq API (OpenAI-compatible, free tier).

    Returns (answer_text, elapsed_seconds).
    Retries with exponential backoff on transient errors.
    """
    if not cfg.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not set — add it to .env")

    context_block = "\n\n---\n\n".join(context_passages)

    system_prompt = (
        "/no_think\n"
        "You are a helpful assistant that answers questions ONLY based on the "
        "provided context passages. If the context does not contain enough "
        "information to answer the question, say 'I don't have grounded "
        "information for that.' Do not make up information. Answer concisely "
        "in the same language as the question."
    )

    user_prompt = (
        f"Context passages:\n{context_block}\n\n"
        f"Question: {query}\n\n"
        f"Answer based only on the context above:"
    )

    t0 = time.perf_counter()
    last_error: Exception | None = None

    for attempt in range(cfg.GROQ_MAX_RETRIES):
        try:
            response = httpx.post(
                f"{cfg.GROQ_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {cfg.GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": cfg.GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": 512,
                },
                timeout=cfg.GROQ_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
            answer = data["choices"][0]["message"]["content"]
            # Strip chain-of-thought thinking (handles unclosed tags too)
            import re
            answer = re.sub(r"<think>.*$", "", answer, flags=re.DOTALL).strip()
            answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
            elapsed = time.perf_counter() - t0
            return answer.strip(), elapsed

        except (httpx.TimeoutException, httpx.HTTPStatusError) as e:
            last_error = e
            if attempt < cfg.GROQ_MAX_RETRIES - 1:
                wait = 0.5 * (2 ** attempt)
                time.sleep(wait)

    elapsed = time.perf_counter() - t0
    raise RuntimeError(
        f"Groq generation failed after {cfg.GROQ_MAX_RETRIES} retries: {last_error}"
    )
