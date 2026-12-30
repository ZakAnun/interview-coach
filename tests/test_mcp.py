from pathlib import Path

import numpy as np

from coach.config import Settings
from coach.gateway.usage import Usage
from coach.mcp.server import McpToolError, build_mcp_server
from coach.retriever.index import SearchIndex
from coach.snapshot import load_snapshot

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot.json"


class ZeroEmbedder:
    def embed(self, texts):
        return np.zeros((len(texts), 8), dtype=np.float32)


def build_index() -> SearchIndex:
    return SearchIndex.build(load_snapshot(FIXTURE), ZeroEmbedder())


class FakeModel:
    def __init__(self):
        self.usage = Usage(1, 2, 3, "fake")
    async def complete(self, messages, model):
        return "ok"
    async def stream(self, messages, model):
        yield "好"
        yield "评"
    def last_usage(self):
        return self.usage


def test_mcp_exposes_four_tools():
    server = build_mcp_server(build_index(), FakeModel(), Settings(coach_api_key="k", deepseek_api_key="ds"), "/tmp")
    names = {t.name for t in server.tools()}
    assert names == {"question_query", "answer_read", "evaluate", "progress_record"}


def test_mcp_call_question_query_public_only():
    server = build_mcp_server(build_index(), FakeModel(), Settings(coach_api_key="k", deepseek_api_key="ds"), "/tmp")
    result = server.call_tool("question_query", {"exclude_ids": ["K001"]}, state="awaiting_answer")
    assert set(result) == {"available", "question"}
    assert "answer" not in str(result)


def test_mcp_call_blocked_state_raises():
    server = build_mcp_server(build_index(), FakeModel(), Settings(coach_api_key="k", deepseek_api_key="ds"), "/tmp")
    try:
        server.call_tool("answer_read", {"question_id": "K001", "query": "x"}, state="awaiting_answer")
    except McpToolError:
        pass
    else:
        raise AssertionError("expected McpToolError")


def test_mcp_missing_state_raises():
    server = build_mcp_server(build_index(), FakeModel(), Settings(coach_api_key="k", deepseek_api_key="ds"), "/tmp")
    try:
        server.call_tool("answer_read", {"question_id": "K001", "query": "x"})
    except McpToolError:
        pass
    else:
        raise AssertionError("expected McpToolError")


class RecordingModel(FakeModel):
    def __init__(self):
        super().__init__()
        self.prompts: list[str] = []

    async def stream(self, messages, model):
        self.prompts.append("\n".join(m.content for m in messages))
        yield "好评"


def test_mcp_evaluate_uses_retrieved_evidence():
    model = RecordingModel()
    server = build_mcp_server(build_index(), model, Settings(coach_api_key="k", deepseek_api_key="ds"), "/tmp")
    result = server.call_tool(
        "evaluate",
        {"answer_text": "哈希表", "question_id": "K001", "query": "哈希"},
        state="evaluating",
    )
    assert result["summary"] == "好评"
    assert model.prompts
    assert "SECRET_ANSWER_K001" in model.prompts[0]
