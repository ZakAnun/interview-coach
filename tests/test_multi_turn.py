import asyncio
from coach.agent.session import Session, SessionStore
from coach.retriever.index import SearchIndex
from coach.retriever.dense import Embedder
from coach.snapshot import load_snapshot
from pathlib import Path
import numpy as np

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot.json"


class ZeroEmbedder:
    def embed(self, texts):
        return np.zeros((len(texts), 8), dtype=np.float32)


def build_index() -> SearchIndex:
    return SearchIndex.build(load_snapshot(FIXTURE), ZeroEmbedder())


def test_session_is_multi_turn():
    s = Session(id="s1", question_id="K001")
    assert s.question_ids == [] and s.progress == [] and s.final_summary is None and s.cancel_requested is False


def test_store_create_records_question():
    store = SessionStore()
    s = asyncio.run(store.create("K001"))
    assert s.question_ids == ["K001"]


def test_pick_next_question_excludes_used():
    idx = build_index()
    assert idx.pick_next_question({"K001"}).id == "K002"
    assert idx.pick_next_question({"K001", "K002"}) is None


def test_pick_next_question_no_exclusion():
    assert build_index().pick_next_question().id == "K001"
