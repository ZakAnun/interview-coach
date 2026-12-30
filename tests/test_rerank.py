from pathlib import Path

import numpy as np

from coach.retriever.index import SearchIndex
from coach.retriever.rerank import CrossEncoderReranker
from coach.snapshot import load_snapshot

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot.json"


class ZeroEmbedder:
    def embed(self, texts):
        return np.zeros((len(texts), 8), dtype=np.float32)


class FixedOrderReranker:
    def __init__(self, order: list[str]):
        self.order = order

    def rerank(self, query, chunks):
        by_id = {c.chunk_id: c for c in chunks}
        return [by_id[cid] for cid in self.order if cid in by_id]


def build() -> SearchIndex:
    return SearchIndex.build(load_snapshot(FIXTURE), ZeroEmbedder())


def test_rerank_changes_order():
    idx = build()
    reranked = idx.retrieve(
        "K001", "哈希", top_k=2,
        reranker=FixedOrderReranker(["K002:extras:0", "K002:answer:0", "K001:answer:0"]),
    )
    assert [c.chunk_id for c in reranked] == ["K002:extras:0", "K002:answer:0"]


def test_reranker_default_off():
    idx = build()
    chunks = idx.retrieve("K002", "SSE", top_k=2)
    assert chunks[0].card_id == "K002"


def test_cross_encoder_is_lazy():
    reranker = CrossEncoderReranker()
    assert reranker._model is None


def test_mode_sparse_only_uses_bm25():
    idx = build()
    chunks = idx.retrieve("K002", "SSE 流式推送", top_k=2, mode="sparse_only")
    assert chunks and chunks[0].card_id == "K002"
    assert all(c.field in ("answer", "extras") for c in chunks)


def test_mode_dense_only_with_zero_embedder_is_empty():
    idx = build()  # ZeroEmbedder 稠密分数为空
    assert idx.retrieve("K002", "SSE", top_k=2, mode="dense_only") == []
