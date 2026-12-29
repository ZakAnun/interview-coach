from __future__ import annotations

from fastapi import Request

from coach.config import Settings


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_chat_model(request: Request):
    return request.app.state.chat_model
