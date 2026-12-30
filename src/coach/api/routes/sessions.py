from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from coach.agent.feedback import citation_to_chunk, public_question, sanitize_hint
from coach.api.auth import require_auth
from coach.api.sse import sse_event
from coach.gateway.base import Message
from coach.records.recorder import record_badcase
from coach.tools.answer_read import answer_read
from coach.tools.evaluate import evaluate_stream
from coach.tools.progress_record import progress_record
from coach.tools.question_query import question_query

router = APIRouter(dependencies=[Depends(require_auth)])


class CreateSessionRequest(BaseModel):
    question_id: str | None = None


class AnswerRequest(BaseModel):
    text: str
    client_answer_id: str


def _replay_events(session, last_event_id: int | None) -> StreamingResponse:
    async def generate():
        for item in session.events:
            if last_event_id is not None and item["id"] <= last_event_id:
                continue
            yield sse_event(item["id"], item["event"], item["data"])

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/v1/sessions/{session_id}/hint")
async def hint(session_id: str, request: Request) -> dict:
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if session.state != "awaiting_answer" or session.answered_current():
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
    return {"hint": sanitize_hint(text, card.summary, card.answer)}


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
async def submit_answer(
    session_id: str,
    body: AnswerRequest,
    request: Request,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
):
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")

    resume_from = None
    if last_event_id:
        try:
            resume_from = int(last_event_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="invalid Last-Event-ID") from exc

    completed = bool(session.events) and session.events[-1]["event"] == "done"
    if session.last_answer_id == body.client_answer_id and completed:
        return _replay_events(session, resume_from)
    if session.state == "evaluating":
        raise HTTPException(status_code=409, detail="answer is being evaluated")
    retryable = session.state in ("awaiting_answer", "saved_for_grading")
    if not retryable or (session.state == "awaiting_answer" and session.answered_current()):
        raise HTTPException(status_code=409, detail="answer not available in current state")

    my_generation = session.generation + 1
    await store.set(
        session_id,
        state="evaluating",
        last_answer_id=body.client_answer_id,
        cancel_requested=False,
        generation=my_generation,
        events=[],
        result=None,
        usage=None,
    )
    index = request.app.state.index
    model = request.app.state.chat_model
    settings = request.app.state.settings

    async def generate():
        seq = 0
        recorded: list[dict] = []

        def emit(event: str, data: dict) -> str:
            nonlocal seq
            seq += 1
            recorded.append({"id": seq, "event": event, "data": data})
            return sse_event(seq, event, data)

        try:
            try:
                yield emit("start", {"session_id": session_id, "question_id": session.question_id, "stream_id": body.client_answer_id})
                yield emit("tool", {"name": "answer_read", "status": "started"})
                retrieved = await answer_read(index, "evaluating", session.question_id, body.text)
                if not retrieved["chunks"]:
                    record_badcase(
                        settings.records_path,
                        attribution="retrieval",
                        session_id=session_id,
                        question_id=session.question_id,
                        detail="empty retrieval",
                    )
                if getattr(index, "last_degradation", None) == "rerank":
                    record_badcase(
                        settings.records_path,
                        attribution="rerank",
                        session_id=session_id,
                        question_id=session.question_id,
                        detail="rerank fallback",
                    )
                evidence = [citation_to_chunk(chunk, order) for order, chunk in enumerate(retrieved["chunks"])]
                citations = retrieved["chunks"]
                yield emit("tool", {"name": "answer_read", "status": "finished"})
                yield emit("tool", {"name": "evaluate", "status": "started"})
                parts: list[str] = []
                async for delta in evaluate_stream(model, settings, "evaluating", evidence, body.text):
                    current = await store.get(session_id)
                    if current is not None and current.cancel_requested and current.generation == my_generation:
                        yield emit("tool", {"name": "evaluate", "status": "failed"})
                        yield emit("error", {"code": "cancelled", "message": "cancelled", "retryable": True, "saved_for_grading": False})
                        await store.set(
                            session_id,
                            state="awaiting_answer",
                            events=recorded,
                            cancel_requested=False,
                            last_answer_id=None,
                        )
                        return
                    if current is not None and current.generation != my_generation:
                        return
                    parts.append(delta)
                    yield emit("delta", {"text": delta})
                current = await store.get(session_id)
                if current is not None and current.generation != my_generation:
                    return
                if current is not None and current.cancel_requested and current.generation == my_generation:
                    yield emit("tool", {"name": "evaluate", "status": "failed"})
                    yield emit("error", {"code": "cancelled", "message": "cancelled", "retryable": True, "saved_for_grading": False})
                    await store.set(
                        session_id,
                        state="awaiting_answer",
                        events=recorded,
                        cancel_requested=False,
                        last_answer_id=None,
                    )
                    return
                yield emit("tool", {"name": "evaluate", "status": "finished"})
                for citation in citations:
                    yield emit("citation", citation)
                usage = model.last_usage()
                usage_data = None
                if usage:
                    usage_data = {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "latency_ms": usage.latency_ms,
                        "provider": usage.provider,
                    }
                    yield emit("usage", usage_data)
                summary = "".join(parts)
                result = {"summary": summary, "citations": citations}
                await store.set(session_id, state="recording")
                yield emit("tool", {"name": "progress_record", "status": "started"})
                await progress_record(
                    "recording", settings.records_path,
                    session_id=session_id,
                    question_id=session.question_id,
                    client_answer_id=body.client_answer_id,
                    evidence=citations,
                    usage=usage_data,
                )
                yield emit("tool", {"name": "progress_record", "status": "finished"})
                latest = await store.get(session_id)
                progress = list(latest.progress) if latest is not None else []
                progress.append({"question_id": session.question_id, "summary": summary, "citations": citations})
                yield emit("done", result)
                await store.set(
                    session_id,
                    state="awaiting_answer",
                    result=result,
                    usage=usage_data,
                    progress=progress,
                    events=recorded,
                )
            except Exception as exc:  # noqa: BLE001
                record_badcase(
                    settings.records_path,
                    attribution="generation",
                    session_id=session_id,
                    question_id=session.question_id,
                    detail=str(exc),
                )
                yield emit("error", {"code": "llm_unavailable", "message": str(exc), "retryable": True, "saved_for_grading": True})
                await store.set(session_id, state="saved_for_grading", events=recorded)
        finally:
            async def persist_incomplete() -> None:
                current = await store.get(session_id)
                if (
                    current is not None
                    and current.generation == my_generation
                    and current.state in ("evaluating", "recording")
                    and current.result is None
                ):
                    await store.set(session_id, state="saved_for_grading", events=list(recorded))

            await asyncio.shield(persist_incomplete())

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/v1/sessions/{session_id}/next")
async def next_question(session_id: str, request: Request) -> dict:
    store = request.app.state.sessions
    session = await store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if session.state != "awaiting_answer" or not session.answered_current():
        raise HTTPException(status_code=409, detail="next not available in current state")
    index = request.app.state.index
    queried = await question_query(index, "awaiting_answer", exclude_ids=session.question_ids)
    if not queried.get("available"):
        raise HTTPException(status_code=409, detail="no more questions")
    card = index.pick_question(queried["question"]["id"])
    await store.set(
        session_id,
        question_id=card.id,
        question_ids=session.question_ids + [card.id],
        state="awaiting_answer",
        last_answer_id=None,
        result=None,
        usage=None,
        events=[],
        cancel_requested=False,
    )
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
