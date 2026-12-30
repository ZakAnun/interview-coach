import json

from fastapi.testclient import TestClient

from coach.app import create_app
from coach.command import command_messages, parse_command_response
from coach.config import Settings
from coach.gateway.base import Message
from coach.gateway.usage import Usage


class FakeModel:
    def __init__(self, text: str):
        self.text = text
    async def complete(self, messages, model):
        return self.text
    async def stream(self, messages, model):
        yield self.text
    def last_usage(self):
        return Usage(1, 1, 1, "fake")


def client(model) -> TestClient:
    app = create_app(Settings(coach_api_key="k", deepseek_api_key="ds"), chat_model=model)
    return TestClient(app)


def auth() -> dict:
    return {"Authorization": "Bearer k"}


def test_parse_command_reply():
    assert parse_command_response("随便聊聊") == {"kind": "reply", "text": "随便聊聊"}


def test_parse_command_json():
    text = '{"command": "open_url", "parameters": {"url": "https://x"}}'
    assert parse_command_response(text) == {"kind": "command", "command": "open_url", "parameters": {"url": "https://x"}}


def test_command_endpoint_returns_command():
    model = FakeModel('{"command": "set_timer", "parameters": {"seconds": 60}}')
    r = client(model).post("/v1/command", json={"utterance": "倒计时一分钟", "os": "android"}, headers=auth())
    assert r.status_code == 200
    assert r.json() == {"kind": "command", "command": "set_timer", "parameters": {"seconds": 60}}


def test_command_endpoint_rejects_bad_os_and_requires_auth():
    model = FakeModel("hi")
    c = client(model)
    assert c.post("/v1/command", json={"utterance": "x", "os": "web"}, headers=auth()).status_code == 422
    assert c.post("/v1/command", json={"utterance": "x", "os": "android"}).status_code == 401


def test_command_messages_include_os_and_utterance():
    msgs = command_messages("打开日历", "ios")
    assert len(msgs) == 1 and isinstance(msgs[0], Message)
    assert "iOS" in msgs[0].content and "打开日历" in msgs[0].content

def test_parse_non_object_json_is_reply():
    assert parse_command_response("3") == {"kind": "reply", "text": "3"}
    assert parse_command_response("[1,2]") == {"kind": "reply", "text": "[1,2]"}


def test_parse_unknown_command_is_reply():
    assert parse_command_response('{"command": "rm_rf"}') == {"kind": "reply", "text": '{"command": "rm_rf"}'}


def test_command_endpoint_returns_reply():
    model = FakeModel("今天天气不错")
    r = client(model).post("/v1/command", json={"utterance": "天气如何", "os": "android"}, headers=auth())
    assert r.status_code == 200
    assert r.json() == {"kind": "reply", "text": "今天天气不错"}


class RaisingModel:
    async def complete(self, messages, model):
        raise RuntimeError("boom")
    async def stream(self, messages, model):
        yield ""
    def last_usage(self):
        return None


def test_command_llm_failure_returns_503():
    r = client(RaisingModel()).post("/v1/command", json={"utterance": "打开日历", "os": "android"}, headers=auth())
    assert r.status_code == 503


def test_command_llm_failure_records_badcase(tmp_path):
    app = create_app(
        Settings(coach_api_key="k", deepseek_api_key="ds", records_path=str(tmp_path)),
        chat_model=RaisingModel(),
    )
    r = TestClient(app).post("/v1/command", json={"utterance": "打开日历", "os": "android"}, headers=auth())
    assert r.status_code == 503
    lines = (tmp_path / "badcases.jsonl").read_text(encoding="utf-8").strip().splitlines()
    data = json.loads(lines[0])
    assert data["attribution"] == "degradation"
