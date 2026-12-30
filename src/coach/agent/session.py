from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class Session:
    id: str
    question_id: str
    state: str = "awaiting_answer"
    question_ids: list[str] = field(default_factory=list)
    last_answer_id: str | None = None
    result: dict | None = None
    usage: dict | None = None
    progress: list[dict] = field(default_factory=list)
    final_summary: str | None = None
    cancel_requested: bool = False
    generation: int = 0
    events: list[dict] = field(default_factory=list)

    def answered_current(self) -> bool:
        return any(item.get("question_id") == self.question_id for item in self.progress)


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    async def create(self, question_id: str) -> Session:
        session = Session(id=uuid4().hex[:12], question_id=question_id, question_ids=[question_id])
        self._sessions[session.id] = session
        return session

    async def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    async def set(self, session_id: str, **kwargs) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        for key, value in kwargs.items():
            setattr(session, key, value)
