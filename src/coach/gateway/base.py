from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Protocol, runtime_checkable

from coach.config import Settings
from coach.gateway.usage import Usage


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@runtime_checkable
class ChatModel(Protocol):
    async def complete(self, messages: list[Message], model: str) -> str: ...
    async def stream(self, messages: list[Message], model: str) -> AsyncIterator[str]: ...
    def last_usage(self) -> Usage | None: ...


def create_chat_model(settings: Settings) -> ChatModel:
    if settings.llm_provider == "deepseek":
        from coach.gateway.deepseek import DeepSeekChatModel
        return DeepSeekChatModel(settings.deepseek_api_key)
    raise ValueError(f"unknown llm provider: {settings.llm_provider}")
