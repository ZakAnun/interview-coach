import numpy as np
from pathlib import Path

from coach.retriever.index import SearchIndex
from coach.snapshot import load_snapshot

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot.json"


class ZeroEmbedder:
    def embed(self, texts):
        return np.zeros((len(texts), 8), dtype=np.float32)


def build() -> SearchIndex:
    return SearchIndex.build(load_snapshot(FIXTURE), ZeroEmbedder())


def test_retrieve_scopes_to_question_card_first():
    idx = build()
    chunks = idx.retrieve("K002", "SSE 流式推送", top_k=2)
    assert all(c.field in ("answer", "extras") for c in chunks)
    assert chunks[0].card_id == "K002"


def test_retrieve_expands_to_other_cards():
    idx = build()
    chunks = idx.retrieve("K002", "SSE", top_k=10)
    cards = {c.card_id for c in chunks}
    assert "K001" in cards  # K001 只可能经“扩到其他知识卡”进入，用于验证扩展
    assert "A001" not in cards  # 算法卡不得进入知识题的评价证据


def test_pick_question_returns_active_knowledge():
    idx = build()
    assert idx.pick_question().type == "知识"
    assert idx.pick_question(fixed_id="K002").id == "K002"
    assert idx.pick_question(fixed_id="A001") is None


def test_meta_matches_snapshot():
    idx = build()
    assert idx.meta() == {"source_version": "fake-sha-0001", "cards_sha256": "fake-cards-sha"}
