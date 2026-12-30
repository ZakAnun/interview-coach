from __future__ import annotations

from dataclasses import dataclass

from coach.eval.metrics import citation_correctness, ndcg_at_k, recall_at_k
from coach.eval.models import EvalSet


def chunk_key(card_id: str, field: str, fragment: str) -> str:
    return f"{card_id}:{field}:{fragment}"


@dataclass(frozen=True)
class EvalResult:
    question_id: str
    retrieved_keys: list[str]
    gold_keys: list[str]


def run_case(index, case, reranker=None, mode: str = "hybrid", top_k: int = 8) -> EvalResult:
    chunks = index.retrieve(case.question_id, case.question, top_k, reranker, mode)
    retrieved = [chunk_key(c.card_id, c.field, c.text) for c in chunks]
    gold = [chunk_key(g.card_id, g.field, g.fragment) for g in case.gold_chunks]
    return EvalResult(case.question_id, retrieved, gold)


def run_ablation(index, eval_set: EvalSet, reranker=None, mode: str = "hybrid", top_k: int = 8) -> dict:
    results = [run_case(index, case, reranker, mode, top_k) for case in eval_set.cases]
    recall = sum(recall_at_k(r.retrieved_keys, r.gold_keys, top_k) for r in results) / len(results) if results else 0.0
    ndcg = sum(ndcg_at_k(r.retrieved_keys, r.gold_keys, top_k) for r in results) / len(results) if results else 0.0
    citation = sum(citation_correctness(r.retrieved_keys, r.gold_keys) for r in results) / len(results) if results else 0.0
    return {
        "cases": len(results),
        "recall_at_k": round(recall, 4),
        "ndcg_at_k": round(ndcg, 4),
        "citation_correctness": round(citation, 4),
    }
