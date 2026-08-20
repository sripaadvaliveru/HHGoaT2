from __future__ import annotations

import time

import openai

from backend.config import cfg


def generate_answer(
    query: str,
    context_passages: list[str],
    temperature: float = 0.2,
) -> tuple[str, float]:
    """Generate a grounded answer using OpenAI GPT-4o-mini.

    Returns (answer_text, elapsed_seconds).
    Retries with exponential backoff on transient errors.
    """
    if not cfg.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set")

    client = openai.OpenAI(
        api_key=cfg.OPENAI_API_KEY,
        timeout=cfg.OPENAI_TIMEOUT,
        max_retries=cfg.OPENAI_MAX_RETRIES,
    )

    context_block = "\n\n---\n\n".join(context_passages)

    system_prompt = (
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

    for attempt in range(cfg.OPENAI_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=cfg.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=512,
            )
            answer = response.choices[0].message.content or ""
            elapsed = time.perf_counter() - t0
            return answer.strip(), elapsed

        except openai.APIError as e:
            last_error = e
            if attempt < cfg.OPENAI_MAX_RETRIES - 1:
                wait = 0.5 * (2 ** attempt)
                time.sleep(wait)

    elapsed = time.perf_counter() - t0
    raise RuntimeError(
        f"OpenAI generation failed after {cfg.OPENAI_MAX_RETRIES} retries: {last_error}"
    )
