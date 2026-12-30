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
