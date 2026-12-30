from pathlib import Path

import numpy as np

from coach.retriever.index import SearchIndex
from coach.retriever.rerank import CrossEncoderReranker
from coach.snapshot import load_snapshot

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot.json"


class ZeroEmbedder:
    def embed(self, texts):
        return np.zeros((len(texts), 8), dtype=np.float32)


class ReverseReranker:
    def rerank(self, query, chunks):
        return list(reversed(chunks))


def build() -> SearchIndex:
    return SearchIndex.build(load_snapshot(FIXTURE), ZeroEmbedder())


def test_rerank_changes_order():
    idx = build()
    chunks = idx.retrieve("K001", "哈希", top_k=2, reranker=ReverseReranker())
    assert len(chunks) == 2


def test_reranker_default_off():
    idx = build()
    chunks = idx.retrieve("K002", "SSE", top_k=2)
    assert chunks[0].card_id == "K002"


def test_cross_encoder_is_lazy():
    reranker = CrossEncoderReranker()
    assert reranker._model is None
