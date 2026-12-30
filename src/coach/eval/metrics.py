from __future__ import annotations

import math


def recall_at_k(retrieved_keys: list[str], gold_keys: list[str], k: int) -> float:
    if not gold_keys:
        return 0.0
    hits = [g for g in gold_keys if g in retrieved_keys[:k]]
    return len(hits) / len(gold_keys)


def ndcg_at_k(retrieved_keys: list[str], gold_keys: list[str], k: int) -> float:
    gold = set(gold_keys)
    ideal = min(len(gold_keys), k)
    if ideal == 0:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, key in enumerate(retrieved_keys[:k]) if key in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal))
    return dcg / idcg


def citation_correctness(retrieved_keys: list[str], gold_keys: list[str]) -> float:
    if not gold_keys:
        return 0.0
    return len(set(gold_keys) & set(retrieved_keys)) / len(gold_keys)
