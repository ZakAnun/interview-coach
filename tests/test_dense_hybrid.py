# interview-coach/tests/test_dense_hybrid.py
import numpy as np

from coach.retriever.chunker import Chunk
from coach.retriever.dense import DenseIndex
from coach.retriever.hybrid import rrf_fuse


def chunk(cid: str) -> Chunk:
    return Chunk(chunk_id=cid, card_id=cid.split(":")[0], field="answer", order=0, text="x", content_sha256="h")


def test_dense_index_cosine_rank():
    idx = DenseIndex()
    a, b = chunk("K001:answer:0"), chunk("K002:answer:0")
    idx.add(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), [a, b])
    scores = idx.scores(np.array([1.0, 0.0], dtype=np.float32))
    assert scores["K001:answer:0"] > scores["K002:answer:0"]


def test_dense_index_zero_query_returns_empty():
    idx = DenseIndex()
    idx.add(np.array([[1.0, 0.0]], dtype=np.float32), [chunk("K001:answer:0")])
    assert idx.scores(np.array([0.0, 0.0], dtype=np.float32)) == {}


def test_rrf_fuse_merges_ranks():
    fused = rrf_fuse([{"a": 5.0, "b": 4.0}, {"b": 9.0, "c": 1.0}])
    assert set(fused) == {"a", "b", "c"}
    assert fused["b"] > fused["a"]


def test_rrf_ignores_empty():
    assert rrf_fuse([{}]) == {}
