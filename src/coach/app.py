from __future__ import annotations

from fastapi import FastAPI

from coach.api.routes import health
from coach.config import Settings
from coach.gateway.base import ChatModel, create_chat_model


def create_app(
    settings: Settings,
    chat_model: ChatModel | None = None,
    index=None,
) -> FastAPI:
    app = FastAPI(title="interview-coach")
    app.state.settings = settings
    app.state.chat_model = chat_model or create_chat_model(settings)
    app.state.index = index
    app.include_router(health.router)

    from coach.api.routes import command
    app.include_router(command.router)
    return app
