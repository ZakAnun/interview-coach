from __future__ import annotations

import json
import time
from typing import AsyncIterator

import httpx

from coach.gateway.base import Message
from coach.gateway.usage import Usage


def delta_from_sse_chunk(payload: str) -> str | None:
    if payload == "[DONE]":
        return None
    data = json.loads(payload)
    delta = data["choices"][0]["delta"].get("content")
    return delta or None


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
        body = {"model": model, "messages": [m.__dict__ for m in messages], "stream": True}
        start = time.monotonic()
        prompt_tokens = 0
        completion_tokens = 0
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", f"{self._base_url}/chat/completions", json=body, headers=self._headers()) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    chunk = line[len("data: "):]
                    usage = json.loads(chunk).get("usage") or {}
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                    delta = delta_from_sse_chunk(chunk)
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
