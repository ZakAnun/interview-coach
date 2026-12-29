import asyncio
import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from coach.app import create_app
from coach.config import Settings
from coach.gateway.usage import Usage
from coach.retriever.chunker import Chunk
from coach.snapshot import load_snapshot

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot.json"


class FakeModel:
    def __init__(self):
        self.usage = Usage(10, 5, 123, "fake")

    async def complete(self, messages, model):
        return "评价：覆盖了要点 [1]。"

    async def stream(self, messages, model):
        yield "评价：覆盖了要点 [1]。"

    def last_usage(self):
        return self.usage


class PromptEchoModel:
    async def complete(self, messages, model):
        return "\n".join(m.content for m in messages)
    async def stream(self, messages, model):
        yield "\n".join(m.content for m in messages)
    def last_usage(self):
        return Usage(0, 0, 0, "echo")


class RaisingModel:
    async def complete(self, messages, model):
        raise RuntimeError("boom")
    async def stream(self, messages, model):
        yield ""
    def last_usage(self):
        return None


class FakeIndex:
    def __init__(self):
        self.snapshot = load_snapshot(FIXTURE)

    def pick_question(self, fixed_id=None):
        return self.snapshot.active_knowledge_cards()[0] if fixed_id is None else \
            next((c for c in self.snapshot.active_knowledge_cards() if c.id == fixed_id), None)

    def pick_next_question(self, exclude_ids=None):
        excluded = exclude_ids or set()
        return next((c for c in self.snapshot.active_knowledge_cards() if c.id not in excluded), None)

    def retrieve(self, question_id, query, top_k=8):
        card = next(c for c in self.snapshot.cards if c.id == question_id)
        return [
            Chunk(f"{card.id}:answer:0", card.id, "answer", 0, card.answer, card.content_sha256),
            Chunk(f"{card.id}:extras:0", card.id, "extras", 0, card.extras or "无", card.content_sha256),
        ]


def make_app():
    return create_app(
        Settings(coach_api_key="k", deepseek_api_key="ds"),
        chat_model=FakeModel(),
        index=FakeIndex(),
    )


def client() -> TestClient:
    return TestClient(make_app())


def auth() -> dict:
    return {"Authorization": "Bearer k"}


def test_create_session_leaks_no_answer():
    r = client().post("/v1/sessions", json={}, headers=auth())
    assert r.status_code == 201
    body = r.json()
    assert set(body["question"]) == {"id", "type", "title"}
    assert "SECRET_ANSWER_K001" not in r.text
    assert "summary" not in body["question"] and "answer" not in body["question"]


def test_algorithm_question_rejected():
    r = client().post("/v1/sessions", json={"question_id": "A001"}, headers=auth())
    assert r.status_code == 422


def test_answer_streams_sse_events():
    c = client()
    session = c.post("/v1/sessions", json={}, headers=auth()).json()
    r = c.post(f"/v1/sessions/{session['session_id']}/answers", json={"text": "我的回答", "client_answer_id": "a1"}, headers=auth())
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    body = r.text
    for event in ("event: start", "event: delta", "event: citation", "event: usage", "event: done"):
        assert event in body
    ids = [int(m) for m in re.findall(r"^id: (\d+)$", body, re.M)]
    assert ids == sorted(ids) and len(ids) == len(set(ids))
    first_citation = body.index("event: citation")
    assert "SECRET_ANSWER_K001" not in body[:first_citation]
    assert "SECRET_ANSWER_K001" in body[first_citation:]
    data_start = body.index("data: ", first_citation) + len("data: ")
    data_end = body.index("\n\n", data_start)
    citation = json.loads(body[data_start:data_end])
    assert set(citation) == {"card_id", "field", "fragment", "content_sha256"}
    assert citation["field"] in ("answer", "extras")
    assert citation["card_id"] == "K001"
    assert citation["content_sha256"] == "fake-k001"


def test_idempotent_resubmit_replays():
    c = client()
    session = c.post("/v1/sessions", json={}, headers=auth()).json()
    payload = {"text": "我的回答", "client_answer_id": "a1"}
    first = c.post(f"/v1/sessions/{session['session_id']}/answers", json=payload, headers=auth())
    second = c.post(f"/v1/sessions/{session['session_id']}/answers", json=payload, headers=auth())
    assert first.status_code == 200 and second.status_code == 200
    assert "event: done" in second.text


def test_inflight_submit_returns_409():
    app = make_app()
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    asyncio.run(store.set(session.id, state="evaluating"))
    r = TestClient(app).post(f"/v1/sessions/{session.id}/answers", json={"text": "x", "client_answer_id": "a1"}, headers=auth())
    assert r.status_code == 409


def test_fixed_question_id_is_used():
    app = create_app(
        Settings(coach_api_key="k", deepseek_api_key="ds", fixed_question_id="K002"),
        chat_model=FakeModel(),
        index=FakeIndex(),
    )
    r = TestClient(app).post("/v1/sessions", json={}, headers=auth())
    assert r.status_code == 201
    assert r.json()["question"]["id"] == "K002"


def test_hint_uses_summary_not_answer():
    app = create_app(Settings(coach_api_key="k", deepseek_api_key="ds"), chat_model=PromptEchoModel(), index=FakeIndex())
    c = TestClient(app)
    session = c.post("/v1/sessions", json={}, headers=auth()).json()
    r = c.post(f"/v1/sessions/{session['session_id']}/hint", json={}, headers=auth())
    assert r.status_code == 200
    assert set(r.json()) == {"hint"}
    assert "哈希表结构" in r.json()["hint"]       # prompt 确实包含 summary
    assert "SECRET_ANSWER_K001" not in r.json()["hint"]  # prompt 不含 answer


def test_hint_requires_awaiting_answer():
    app = make_app()
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    asyncio.run(store.set(session.id, state="evaluating"))
    r = TestClient(app).post(f"/v1/sessions/{session.id}/hint", json={}, headers=auth())
    assert r.status_code == 409


def test_hint_failure_returns_502_and_restores_state():
    app = create_app(Settings(coach_api_key="k", deepseek_api_key="ds"), chat_model=RaisingModel(), index=FakeIndex())
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    r = TestClient(app).post(f"/v1/sessions/{session.id}/hint", json={}, headers=auth())
    assert r.status_code == 502
    assert asyncio.run(store.get(session.id)).state == "awaiting_answer"


def test_next_returns_second_question_and_excludes_used():
    c = client()
    session = c.post("/v1/sessions", json={}, headers=auth()).json()
    r = c.post(f"/v1/sessions/{session['session_id']}/next", json={}, headers=auth())
    assert r.status_code == 200
    assert set(r.json()["question"]) == {"id", "type", "title"}
    assert r.json()["question"]["id"] == "K002"


def test_next_when_no_more_questions():
    app = make_app()
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    asyncio.run(store.set(session.id, question_ids=["K001", "K002"]))
    r = TestClient(app).post(f"/v1/sessions/{session.id}/next", json={}, headers=auth())
    assert r.status_code == 409


def test_finish_returns_summary_and_closes():
    c = client()
    session = c.post("/v1/sessions", json={}, headers=auth()).json()
    r = c.post(f"/v1/sessions/{session['session_id']}/finish", json={}, headers=auth())
    assert r.status_code == 200
    assert set(r.json()) == {"summary"}
    state = c.get(f"/v1/sessions/{session['session_id']}", headers=auth()).json()
    assert state["state"] == "summarized"


def test_finish_failure_returns_502_and_restores_state():
    app = create_app(Settings(coach_api_key="k", deepseek_api_key="ds"), chat_model=RaisingModel(), index=FakeIndex())
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    r = TestClient(app).post(f"/v1/sessions/{session.id}/finish", json={}, headers=auth())
    assert r.status_code == 502
    assert asyncio.run(store.get(session.id)).state == "awaiting_answer"


def test_answer_records_progress_and_returns_to_awaiting():
    app = make_app()
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    r = TestClient(app).post(f"/v1/sessions/{session.id}/answers", json={"text": "我的回答", "client_answer_id": "p1"}, headers=auth())
    assert r.status_code == 200
    updated = asyncio.run(store.get(session.id))
    assert updated.state == "awaiting_answer"
    assert len(updated.progress) == 1
    assert updated.progress[0]["question_id"] == "K001"


def test_cancel_sets_state_and_flag():
    app = make_app()
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    asyncio.run(store.set(session.id, state="evaluating"))
    r = TestClient(app).post(f"/v1/sessions/{session.id}/cancel", json={}, headers=auth())
    assert r.status_code == 202
    updated = asyncio.run(store.get(session.id))
    assert updated.cancel_requested is True
    assert updated.state == "cancelled"


def test_cancel_when_idle_does_not_poison_next_submit():
    app = make_app()
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    r = TestClient(app).post(f"/v1/sessions/{session.id}/cancel", json={}, headers=auth())
    assert r.status_code == 202
    updated = asyncio.run(store.get(session.id))
    assert updated.cancel_requested is False
    r2 = TestClient(app).post(f"/v1/sessions/{session.id}/answers", json={"text": "我的回答", "client_answer_id": "p1"}, headers=auth())
    assert r2.status_code == 200
    assert "event: done" in r2.text


def test_submit_increments_generation():
    app = make_app()
    store = app.state.sessions
    session = asyncio.run(store.create("K001"))
    gen0 = session.generation
    r = TestClient(app).post(f"/v1/sessions/{session.id}/answers", json={"text": "我的回答", "client_answer_id": "p1"}, headers=auth())
    assert r.status_code == 200
    updated = asyncio.run(store.get(session.id))
    assert updated.generation == gen0 + 1


def test_get_session_returns_question():
    c = client()
    session = c.post("/v1/sessions", json={}, headers=auth()).json()
    state = c.get(f"/v1/sessions/{session['session_id']}", headers=auth()).json()
    assert set(state["question"]) == {"id", "type", "title"}
