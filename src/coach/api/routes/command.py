from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from coach.api.auth import require_auth
from coach.command import command_messages, parse_command_response
from coach.records.recorder import record_badcase

router = APIRouter(dependencies=[Depends(require_auth)])


class CommandRequest(BaseModel):
    utterance: str
    os: str


@router.post("/v1/command")
async def command(body: CommandRequest, request: Request) -> dict:
    if body.os not in ("android", "ios"):
        raise HTTPException(status_code=422, detail="os must be android or ios")
    model = request.app.state.chat_model
    settings = request.app.state.settings
    try:
        text = await model.complete(command_messages(body.utterance, body.os), settings.command_model)
    except Exception as exc:  # noqa: BLE001
        record_badcase(
            settings.records_path,
            attribution="degradation",
            detail="command model unavailable",
        )
        raise HTTPException(status_code=503, detail="command model unavailable") from exc
    return parse_command_response(text)
