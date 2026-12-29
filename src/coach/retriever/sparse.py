from __future__ import annotations

import math
import re
from collections import Counter

from coach.retriever.chunker import Chunk

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    words = re.findall(r"[a-z0-9_]+", lowered)
    cjk = re.findall(r"[\u4e00-\u9fff]", lowered)
    bigrams = [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
    return words + bigrams


class BM25Index:
    def __init__(self) -> None:
        self._docs: list[list[str]] = []
        self._chunks: list[Chunk] = []
        self._df: Counter[str] = Counter()
        self._avgdl = 0.0

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            self._docs.append(tokens)
            self._chunks.append(chunk)
            for term in set(tokens):
                self._df[term] += 1
        total = sum(len(d) for d in self._docs)
        self._avgdl = total / len(self._docs) if self._docs else 0.0

    def scores(self, query: str) -> dict[str, float]:
        qtokens = tokenize(query)
        n_docs = len(self._docs)
        out: dict[str, float] = {}
        for chunk, doc in zip(self._chunks, self._docs):
            out[chunk.chunk_id] = self._score(qtokens, doc, n_docs)
        return out

    def _score(self, qtokens: list[str], doc: list[str], n_docs: int) -> float:
        tf = Counter(doc)
        dl = len(doc) or 1
        score = 0.0
        for term in qtokens:
            if term not in tf:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            numerator = tf[term] * (K1 + 1)
            denominator = tf[term] + K1 * (1 - B + B * dl / self._avgdl)
            score += idf * numerator / denominator
        return score
