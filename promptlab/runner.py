"""Async prompt runner — single runs and concurrent variant comparison."""

from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator, Any


async def stream_prompt(
    prompt: str,
    model: str = "claude-haiku-4-5-20251001",
    max_tokens: int = 1024,
    system: str | None = None,
) -> AsyncIterator[str]:
    """Async generator that yields text chunks from a streaming Claude response."""
    import anthropic
    import os

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    client = anthropic.Anthropic(api_key=api_key)
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system

    # anthropic streaming is sync; run in executor to play nicely with asyncio
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    def _run_sync() -> None:
        try:
            with client.messages.stream(**kwargs) as stream:
                for text in stream.text_stream:
                    loop.call_soon_threadsafe(queue.put_nowait, text)
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, f"\n[error: {exc}]")
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = loop.run_in_executor(ex, _run_sync)
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield chunk
        await fut


async def run_variant(
    label: str,
    prompt: str,
    model: str,
    max_tokens: int,
    results: dict[str, dict[str, Any]],
) -> None:
    """Run a single variant and accumulate output into results dict."""
    t0 = time.monotonic()
    collected: list[str] = []
    results[label] = {"status": "running", "text": "", "elapsed_ms": 0}
    try:
        async for chunk in stream_prompt(prompt, model=model, max_tokens=max_tokens):
            collected.append(chunk)
            results[label]["text"] = "".join(collected)
        results[label]["status"] = "done"
    except Exception as exc:
        results[label]["status"] = "error"
        results[label]["text"] = str(exc)
    finally:
        results[label]["elapsed_ms"] = int((time.monotonic() - t0) * 1000)


async def run_variants_concurrent(
    variants: list[tuple[str, str]],
    model: str = "claude-haiku-4-5-20251001",
    max_tokens: int = 512,
) -> dict[str, dict[str, Any]]:
    """Run multiple (label, prompt) variants concurrently using TaskGroup.

    Returns dict mapping label -> {status, text, elapsed_ms}.
    """
    results: dict[str, dict[str, Any]] = {}
    async with asyncio.TaskGroup() as tg:
        for label, prompt in variants:
            tg.create_task(run_variant(label, prompt, model, max_tokens, results))
    return results
