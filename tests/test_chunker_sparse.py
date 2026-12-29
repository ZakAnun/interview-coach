from coach.retriever.chunker import Chunk, chunk_card
from coach.retriever.sparse import BM25Index, tokenize
from coach.snapshot import SnapshotCard


def card(**kw) -> SnapshotCard:
    base = dict(id="K001", type="知识", status="active", title="t", summary="s", answer="a", extras="", content_sha256="h")
    base.update(kw)
    return SnapshotCard(**base)


def test_chunk_preserves_field_and_order():
    chunks = chunk_card(card(answer="第一段。\n\n第二段。"))
    fields = [c.field for c in chunks]
    assert fields == ["answer", "answer"]
    assert chunks[0].text == "第一段。"
    assert chunks[1].text == "第二段。"
    assert chunks[0].chunk_id == "K001:answer:0"
    assert chunks[1].chunk_id == "K001:answer:1"


def test_chunk_skips_empty_fields():
    assert chunk_card(card(summary="", answer="", extras="")) == []


def test_tokenize_cjk_bigrams_and_words():
    tokens = tokenize("HashMap 哈希")
    assert "hashmap" in tokens
    assert "哈希" in tokens


def test_bm25_ranks_relevant_chunk_first():
    idx = BM25Index()
    idx.add(chunk_card(card(id="K001", answer="HashMap 用哈希表")))
    idx.add(chunk_card(card(id="K002", answer="SSE 是流式推送")))
    scores = idx.scores("哈希表")
    assert scores["K001:answer:0"] > scores["K002:answer:0"]
