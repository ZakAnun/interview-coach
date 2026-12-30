from __future__ import annotations

import concurrent.futures
from typing import Protocol

from coach.retriever.chunker import Chunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", timeout_ms: int = 300) -> None:
        self._model_name = model_name
        self._model = None
        self._timeout_ms = timeout_ms

    def rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]:
        if not chunks:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_name)
        pairs = [(query, c.text) for c in chunks]
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            scores = pool.submit(self._model.predict, pairs).result(timeout=self._timeout_ms / 1000)
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            return list(chunks)
        pool.shutdown(wait=False)
        ranked = sorted(zip(scores, chunks), key=lambda item: -item[0])
        return [chunk for _, chunk in ranked]
