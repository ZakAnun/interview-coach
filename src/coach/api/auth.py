from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, Request


async def require_auth(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    token = (authorization or "").removeprefix("Bearer ").strip()
    settings = request.app.state.settings
    if not token or not secrets.compare_digest(token, settings.coach_api_key):
        raise HTTPException(status_code=401, detail="unauthorized")
