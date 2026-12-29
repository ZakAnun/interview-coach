from __future__ import annotations

from typing import Protocol

import numpy as np

from coach.retriever.chunker import Chunk


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        return np.asarray(self._model.encode(texts), dtype=np.float32)


class DenseIndex:
    def __init__(self) -> None:
        self._matrix: np.ndarray | None = None
        self._chunks: list[Chunk] = []

    def add(self, vecs: np.ndarray, chunks: list[Chunk]) -> None:
        self._matrix = np.asarray(vecs, dtype=np.float32)
        self._chunks = list(chunks)

    def scores(self, query_vec: np.ndarray) -> dict[str, float]:
        if self._matrix is None or len(self._matrix) == 0:
            return {}
        q = np.asarray(query_vec, dtype=np.float32)
        qnorm = float(np.linalg.norm(q))
        if qnorm == 0:
            return {}
        sims = self._matrix @ q / qnorm
        norms = np.linalg.norm(self._matrix, axis=1)
        norms[norms == 0] = 1.0
        sims = sims / norms
        return {c.chunk_id: float(s) for c, s in zip(self._chunks, sims)}
