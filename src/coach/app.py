from __future__ import annotations

from fastapi import FastAPI

from coach.agent.session import SessionStore
from coach.api.routes import command, health, meta, sessions
from coach.config import Settings
from coach.gateway.base import ChatModel, create_chat_model
from coach import tools as _tools  # noqa: F401


def create_app(
    settings: Settings,
    chat_model: ChatModel | None = None,
    index=None,
) -> FastAPI:
    app = FastAPI(title="interview-coach")
    from coach.api.middleware import BodySizeLimitMiddleware, RateLimitMiddleware
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(RateLimitMiddleware, max_requests=settings.rate_limit_requests, window_seconds=settings.rate_limit_window)
    app.state.settings = settings
    app.state.chat_model = chat_model or create_chat_model(settings)
    app.state.index = index
    app.state.sessions = SessionStore()
    app.include_router(health.router)
    app.include_router(meta.router)
    app.include_router(command.router)
    app.include_router(sessions.router)
    return app
