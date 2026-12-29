from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from coach.agent.feedback import build_feedback_messages, chunk_to_citation, public_question
from coach.api.auth import require_auth
from coach.api.sse import sse_event
from coach.gateway.base import Message

router = APIRouter(dependencies=[Depends(require_auth)])


class CreateSessionRequest(BaseModel):
    question_id: str | None = None


class AnswerRequest(BaseModel):
    text: str
    client_answer_id: str


@router.post("/v1/sessions/{session_id}/hint")
async def hint(session_id: str, request: Request) -> dict:
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if session.state != "awaiting_answer":
        raise HTTPException(status_code=409, detail="hint not available in current state")
    index = request.app.state.index
    settings = request.app.state.settings
    card = index.pick_question(session.question_id)
    messages = [
        Message("system", "你是面试陪练。基于题目的提示要点，给用户一句引导性提示，不要给出答案要点原文，也不要评价。"),
        Message("user", f"题干：{card.title}\n提示要点：{card.summary}"),
    ]
    await store.set(session_id, state="hinting")
    try:
        text = await request.app.state.chat_model.complete(messages, settings.chat_model)
    except Exception as exc:  # noqa: BLE001
        await store.set(session_id, state="awaiting_answer")
        raise HTTPException(status_code=502, detail=f"hint generation failed: {exc}") from exc
    await store.set(session_id, state="awaiting_answer")
    return {"hint": text}


@router.post("/v1/sessions", status_code=201)
async def create_session(body: CreateSessionRequest, request: Request) -> dict:
    index = request.app.state.index
    if index is None:
        raise HTTPException(status_code=503, detail="snapshot not loaded")
    settings = request.app.state.settings
    card = index.pick_question(body.question_id or settings.fixed_question_id)
    if card is None:
        raise HTTPException(status_code=422, detail="question not available")
    session = await request.app.state.sessions.create(card.id)
    return {"session_id": session.id, "question": public_question(card)}


@router.post("/v1/sessions/{session_id}/answers")
async def submit_answer(session_id: str, body: AnswerRequest, request: Request):
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if session.state == "done" and session.last_answer_id == body.client_answer_id and session.result:
        return _replay(session)
    if session.state == "evaluating":
        raise HTTPException(status_code=409, detail="answer is being evaluated")

    await store.set(session_id, state="evaluating", last_answer_id=body.client_answer_id)
    index = request.app.state.index
    model = request.app.state.chat_model
    settings = request.app.state.settings

    async def generate():
        seq = 0

        def emit(event: str, data: dict) -> str:
            nonlocal seq
            seq += 1
            return sse_event(seq, event, data)

        try:
            evidence = index.retrieve(session.question_id, body.text)
            yield emit("start", {"session_id": session_id, "question_id": session.question_id, "stream_id": body.client_answer_id})
            parts: list[str] = []
            async for delta in model.stream(build_feedback_messages(evidence, body.text), settings.chat_model):
                parts.append(delta)
                yield emit("delta", {"text": delta})
            citations = [chunk_to_citation(c) for c in evidence]
            for citation in citations:
                yield emit("citation", citation)
            usage = model.last_usage()
            usage_data = None
            if usage:
                usage_data = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens, "latency_ms": usage.latency_ms, "provider": usage.provider}
                yield emit("usage", usage_data)
            summary = "".join(parts)
            result = {"summary": summary, "citations": citations}
            await store.set(session_id, state="done", result=result, usage=usage_data)
            from coach.records.recorder import FeedbackRecord, record_feedback
            record_feedback(
                FeedbackRecord(
                    session_id=session_id,
                    question_id=session.question_id,
                    client_answer_id=body.client_answer_id,
                    evidence=citations,
                    usage={"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens, "latency_ms": usage.latency_ms, "provider": usage.provider} if usage else None,
                    state="done",
                ),
                settings.records_path,
            )
            yield emit("done", result)
        except Exception as exc:  # noqa: BLE001
            await store.set(session_id, state="saved_for_grading")
            yield emit("error", {"code": "llm_unavailable", "message": str(exc), "retryable": True, "saved_for_grading": True})

    return StreamingResponse(generate(), media_type="text/event-stream")


def _replay(session) -> StreamingResponse:
    async def generate():
        seq = 0

        def emit(event: str, data: dict) -> str:
            nonlocal seq
            seq += 1
            return sse_event(seq, event, data)

        yield emit("start", {"session_id": session.id, "question_id": session.question_id, "stream_id": session.last_answer_id})
        for citation in session.result["citations"]:
            yield emit("citation", citation)
        if session.usage:
            yield emit("usage", session.usage)
        yield emit("done", session.result)

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/v1/sessions/{session_id}/next")
async def next_question(session_id: str, request: Request) -> dict:
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if session.state != "awaiting_answer":
        raise HTTPException(status_code=409, detail="next not available in current state")
    index = request.app.state.index
    card = index.pick_next_question(set(session.question_ids))
    if card is None:
        raise HTTPException(status_code=409, detail="no more questions")
    await store.set(session_id, question_id=card.id, question_ids=session.question_ids + [card.id], state="awaiting_answer")
    return {"question": public_question(card)}
