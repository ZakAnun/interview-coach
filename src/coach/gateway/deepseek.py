from __future__ import annotations

import json
import time
from typing import AsyncIterator, Iterator

import httpx

from coach.gateway.base import Message
from coach.gateway.usage import Usage


def _extract(chunk: str) -> tuple[str | None, dict]:
    data = json.loads(chunk)
    usage = data.get("usage") or {}
    choices = data.get("choices") or []
    delta = choices[0]["delta"].get("content") if choices else None
    return delta, usage


def iter_stream_deltas(lines: Iterator[str]):
    """从 OpenAI 兼容 SSE 数据行迭代 (delta, usage)，遇到 [DONE] 停止。"""
    pending_usage: dict = {}
    for line in lines:
        if not line.startswith("data: "):
            continue
        chunk = line[len("data: "):]
        if chunk == "[DONE]":
            break
        delta, chunk_usage = _extract(chunk)
        if chunk_usage:
            pending_usage = chunk_usage
        if delta:
            yield delta, pending_usage
            pending_usage = {}
    if pending_usage:
        yield None, pending_usage


async def aiter_stream_deltas(lines: AsyncIterator[str]):
    """iter_stream_deltas 的异步版本，供 httpx 的 aiter_lines() 使用。"""
    pending_usage: dict = {}
    async for line in lines:
        if not line.startswith("data: "):
            continue
        chunk = line[len("data: "):]
        if chunk == "[DONE]":
            break
        delta, chunk_usage = _extract(chunk)
        if chunk_usage:
            pending_usage = chunk_usage
        if delta:
            yield delta, pending_usage
            pending_usage = {}
    if pending_usage:
        yield None, pending_usage


class DeepSeekChatModel:
    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com"):
        self._api_key = api_key
        self._base_url = base_url
        self._last_usage: Usage | None = None

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

    async def complete(self, messages: list[Message], model: str) -> str:
        body = {"model": model, "messages": [m.__dict__ for m in messages], "stream": False}
        start = time.monotonic()
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(f"{self._base_url}/chat/completions", json=body, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
        latency_ms = int((time.monotonic() - start) * 1000)
        usage = data.get("usage") or {}
        self._last_usage = Usage(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
            provider="deepseek",
        )
        return data["choices"][0]["message"]["content"]

    async def stream(self, messages: list[Message], model: str) -> AsyncIterator[str]:
        body = {
            "model": model,
            "messages": [m.__dict__ for m in messages],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        start = time.monotonic()
        prompt_tokens = 0
        completion_tokens = 0
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", f"{self._base_url}/chat/completions", json=body, headers=self._headers()) as resp:
                resp.raise_for_status()
                async for delta, usage in aiter_stream_deltas(resp.aiter_lines()):
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                    if delta:
                        yield delta
        self._last_usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=int((time.monotonic() - start) * 1000),
            provider="deepseek",
        )

    def last_usage(self) -> Usage | None:
        return self._last_usage
