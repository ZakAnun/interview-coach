import asyncio
from pathlib import Path

import pytest

from coach.gateway.usage import Usage
from coach.tools.answer_read import answer_read
from coach.tools.evaluate import evaluate
from coach.tools.gating import StateGateError, require_state
from coach.tools.question_query import question_query
import coach.tools  # noqa: F401
from coach.tools.registry import list_tools
from coach.retriever.chunker import Chunk
from coach.retriever.index import SearchIndex
from coach.retriever.dense import Embedder
from coach.snapshot import load_snapshot
from coach.config import Settings

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot.json"


class ZeroEmbedder:
    def embed(self, texts):
        import numpy as np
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


def test_require_state_allows_and_blocks():
    require_state("evaluating", frozenset({"evaluating"}))
    with pytest.raises(StateGateError):
        require_state("awaiting_answer", frozenset({"evaluating"}))


def test_question_query_gating_and_public_fields():
    idx = build_index()
    with pytest.raises(StateGateError):
        asyncio.run(question_query(idx, "evaluating"))
    result = asyncio.run(question_query(idx, "awaiting_answer", exclude_ids=["K001"]))
    assert result["available"] is True
    assert set(result["question"]) == {"id", "type", "title", "status"}
    assert result["question"]["id"] == "K002"


def test_answer_read_gating_and_fields():
    idx = build_index()
    with pytest.raises(StateGateError):
        asyncio.run(answer_read(idx, "awaiting_answer", "K001", "哈希"))
    result = asyncio.run(answer_read(idx, "evaluating", "K001", "哈希"))
    assert all(c["field"] in ("answer", "extras") for c in result["chunks"])


class ReverseReranker:
    def rerank(self, query, chunks):
        return list(reversed(chunks))


def test_retrieve_rerank_failure_sets_degradation():
    idx = build_index()
    idx.reranker = ReverseReranker()

    class Boom:
        def rerank(self, query, chunks):
            raise RuntimeError("rerank down")

    idx.reranker = Boom()
    chunks = idx.retrieve("K002", "SSE", top_k=2)
    assert chunks
    assert idx.last_degradation == "rerank"


def test_answer_read_uses_index_reranker():
    idx = build_index()
    baseline = asyncio.run(answer_read(idx, "evaluating", "K002", "SSE"))
    assert len(baseline["chunks"]) > 1
    idx.reranker = ReverseReranker()
    reranked = asyncio.run(answer_read(idx, "evaluating", "K002", "SSE"))
    assert [c["fragment"] for c in reranked["chunks"]] == list(reversed([c["fragment"] for c in baseline["chunks"]]))


def test_evaluate_collects_stream():
    settings = Settings(coach_api_key="k", deepseek_api_key="ds")
    result = asyncio.run(evaluate(FakeModel(), settings, "evaluating", [], "我的回答"))
    assert result["summary"] == "好评"
    assert result["usage"]["provider"] == "fake"


def test_list_tools_has_four():
    names = {t["name"] for t in list_tools()}
    assert names == {"question_query", "answer_read", "evaluate", "progress_record"}
    for t in list_tools():
        assert "inputSchema" in t and "description" in t
