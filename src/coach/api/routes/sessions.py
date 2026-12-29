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
    if session.state == "awaiting_answer" and session.last_answer_id == body.client_answer_id and session.result:
        return _replay(session)
    if session.state == "evaluating":
        raise HTTPException(status_code=409, detail="answer is being evaluated")

    my_generation = session.generation + 1
    await store.set(session_id, state="evaluating", last_answer_id=body.client_answer_id, cancel_requested=False, generation=my_generation)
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
                if session.cancel_requested and session.generation == my_generation:
                    yield emit("error", {"code": "cancelled", "message": "cancelled", "retryable": False, "saved_for_grading": False})
                    await store.set(session_id, state="cancelled")
                    return
                if session.generation != my_generation:
                    return
                parts.append(delta)
                yield emit("delta", {"text": delta})
            if session.generation != my_generation:
                return
            if session.cancel_requested and session.generation == my_generation:
                yield emit("error", {"code": "cancelled", "message": "cancelled", "retryable": False, "saved_for_grading": False})
                await store.set(session_id, state="cancelled")
                return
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
            await store.set(session_id, state="recording")
            from coach.tools.progress_record import progress_record
            await progress_record(
                "recording", settings.records_path,
                session_id=session_id,
                question_id=session.question_id,
                client_answer_id=body.client_answer_id,
                evidence=citations,
                usage=usage_data,
            )
            session.progress.append({"question_id": session.question_id, "summary": summary, "citations": citations})
            await store.set(session_id, state="awaiting_answer", result=result, usage=usage_data)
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


@router.get("/v1/sessions/{session_id}")
async def get_session(session_id: str, request: Request) -> dict:
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    index = request.app.state.index
    card = index.pick_question(session.question_id) if index is not None else None
    return {
        "session_id": session.id,
        "state": session.state,
        "question": public_question(card) if card is not None else None,
        "question_ids": session.question_ids,
        "current_question_id": session.question_id,
        "answered_count": len(session.progress),
        "final_summary": session.final_summary,
        "last_result": session.result,
    }


@router.post("/v1/sessions/{session_id}/finish")
async def finish(session_id: str, request: Request) -> dict:
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if session.state not in ("awaiting_answer", "summarized"):
        raise HTTPException(status_code=409, detail="finish not available in current state")
    if session.final_summary is not None:
        return {"summary": session.final_summary}
    settings = request.app.state.settings
    progress_text = "\n".join(
        f"第{i + 1}题：{p['question_id']} 反馈：{p.get('summary', '')}" for i, p in enumerate(session.progress)
    ) or "本轮没有作答记录。"
    messages = [
        Message("system", "你是面试陪练。根据本轮各题的反馈，给出一段简短的总体评价与改进建议。"),
        Message("user", progress_text),
    ]
    await store.set(session_id, state="summarizing")
    try:
        text = await request.app.state.chat_model.complete(messages, settings.chat_model)
    except Exception as exc:  # noqa: BLE001
        await store.set(session_id, state="awaiting_answer")
        raise HTTPException(status_code=502, detail=f"summary generation failed: {exc}") from exc
    await store.set(session_id, state="summarized", final_summary=text)
    return {"summary": text}


@router.post("/v1/sessions/{session_id}/cancel", status_code=202)
async def cancel(session_id: str, request: Request) -> dict:
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if session.state in ("evaluating", "hinting", "summarizing"):
        await store.set(session_id, cancel_requested=True, state="cancelled")
    return {"status": "accepted"}
