from pathlib import Path

import numpy as np

from coach.eval.harness import run_ablation
from coach.eval.models import load_eval_set
from coach.retriever.index import SearchIndex
from coach.snapshot import load_snapshot

ROOT = Path(__file__).resolve().parents[1]


class ZeroEmbedder:
    def embed(self, texts):
        return np.zeros((len(texts), 8), dtype=np.float32)


def build() -> SearchIndex:
    return SearchIndex.build(load_snapshot(ROOT / "fixtures" / "snapshot.json"), ZeroEmbedder())


def test_run_ablation_on_synthetic_fixture():
    es = load_eval_set(ROOT / "fixtures" / "eval.json")
    report = run_ablation(build(), es, mode="sparse_only", top_k=2)
    assert report["cases"] == 2
    for key in ("recall_at_k", "ndcg_at_k", "citation_correctness"):
        assert 0.0 <= report[key] <= 1.0


def test_decide_rerank_keeps_off_when_gain_small_or_slow():
    from coach.eval.ablation import decide_rerank

    assert decide_rerank(hybrid_ndcg=0.50, rerank_ndcg=0.51, rerank_p50_ms=100)["keep_rerank"] is False
    assert decide_rerank(hybrid_ndcg=0.50, rerank_ndcg=0.60, rerank_p50_ms=350)["keep_rerank"] is False
    kept = decide_rerank(hybrid_ndcg=0.50, rerank_ndcg=0.60, rerank_p50_ms=120)
    assert kept["keep_rerank"] is True
    assert kept["ndcg_gain"] == 0.1


class ReverseReranker:
    def rerank(self, query, chunks):
        return list(reversed(chunks))


def test_run_full_ablation_reports_three_configs_and_decision():
    from coach.eval.ablation import run_full_ablation

    es = load_eval_set(ROOT / "fixtures" / "eval.json")
    report = run_full_ablation(build(), es, ReverseReranker(), top_k=5)
    assert set(report["configs"]) == {"dense_only", "hybrid", "hybrid_rerank"}
    for cfg in report["configs"].values():
        assert cfg["cases"] == 2
        assert "ndcg_at_k" in cfg
    assert "keep_rerank" in report["decision"]
    assert report["decision"]["reason"]


def test_run_case_retrieves_with_question_text():
    from coach.eval.harness import run_case

    class RecordingIndex:
        def __init__(self):
            self.queries = []

        def retrieve(self, question_id, query, top_k=8, reranker=None, mode="hybrid"):
            self.queries.append(query)
            return []

    es = load_eval_set(ROOT / "fixtures" / "eval.json")
    index = RecordingIndex()
    run_case(index, es.cases[0], mode="sparse_only", top_k=2)
    assert index.queries == [es.cases[0].question]
