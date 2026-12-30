from __future__ import annotations

import argparse
import json
import os
import time

from coach.eval.harness import run_ablation
from coach.eval.models import load_eval_set
from coach.retriever.dense import SentenceTransformerEmbedder
from coach.retriever.index import SearchIndex
from coach.retriever.rerank import CrossEncoderReranker
from coach.snapshot import load_snapshot

NDCG_GAIN_THRESHOLD = 0.02
RERANK_P50_LIMIT_MS = 300


class TimedReranker:
    def __init__(self, inner):
        self.inner = inner
        self.latencies_ms: list[float] = []

    def rerank(self, query, chunks):
        start = time.monotonic()
        result = self.inner.rerank(query, chunks)
        self.latencies_ms.append((time.monotonic() - start) * 1000)
        return result


def p50(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def decide_rerank(*, hybrid_ndcg: float, rerank_ndcg: float, rerank_p50_ms: float | None) -> dict:
    gain = round(rerank_ndcg - hybrid_ndcg, 4)
    if gain < NDCG_GAIN_THRESHOLD:
        return {
            "keep_rerank": False,
            "ndcg_gain": gain,
            "rerank_p50_ms": rerank_p50_ms,
            "reason": f"nDCG@5 提升 {gain} < {NDCG_GAIN_THRESHOLD}，保持关闭",
        }
    if rerank_p50_ms is not None and rerank_p50_ms > RERANK_P50_LIMIT_MS:
        return {
            "keep_rerank": False,
            "ndcg_gain": gain,
            "rerank_p50_ms": rerank_p50_ms,
            "reason": f"重排 p50 {rerank_p50_ms}ms > {RERANK_P50_LIMIT_MS}ms，保持关闭",
        }
    return {
        "keep_rerank": True,
        "ndcg_gain": gain,
        "rerank_p50_ms": rerank_p50_ms,
        "reason": f"nDCG@5 提升 {gain} 且延迟达标，可以开启",
    }


def run_full_ablation(index, eval_set, reranker, top_k: int = 5) -> dict:
    timed = TimedReranker(reranker)
    configs = {
        "dense_only": run_ablation(index, eval_set, None, "dense_only", top_k),
        "hybrid": run_ablation(index, eval_set, None, "hybrid", top_k),
        "hybrid_rerank": run_ablation(index, eval_set, timed, "hybrid", top_k),
    }
    rerank_p50 = p50(timed.latencies_ms)
    decision = decide_rerank(
        hybrid_ndcg=configs["hybrid"]["ndcg_at_k"],
        rerank_ndcg=configs["hybrid_rerank"]["ndcg_at_k"],
        rerank_p50_ms=None if rerank_p50 is None else round(rerank_p50, 2),
    )
    return {
        "top_k": top_k,
        "configs": configs,
        "rerank_p50_ms": decision["rerank_p50_ms"],
        "rerank_calls": len(timed.latencies_ms),
        "decision": decision,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="离线评测消融")
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--eval", default=os.environ.get("EVAL_PATH"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=["dense_only", "sparse_only", "hybrid"], default=None)
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    if not args.eval:
        parser.error("需要 --eval 或环境变量 EVAL_PATH")

    index = SearchIndex.build(load_snapshot(args.snapshot), SentenceTransformerEmbedder("BAAI/bge-small-zh-v1.5"))
    eval_set = load_eval_set(args.eval)

    if args.mode is None and not args.rerank:
        report = run_full_ablation(index, eval_set, CrossEncoderReranker("BAAI/bge-reranker-base"), args.top_k)
    elif args.rerank:
        timed = TimedReranker(CrossEncoderReranker("BAAI/bge-reranker-base"))
        report = run_ablation(index, eval_set, timed, args.mode or "hybrid", args.top_k)
        report["mode"] = args.mode or "hybrid"
        report["rerank"] = True
        report["rerank_p50_ms"] = round(p50(timed.latencies_ms), 2) if timed.latencies_ms else None
        report["rerank_calls"] = len(timed.latencies_ms)
    else:
        report = run_ablation(index, eval_set, None, args.mode or "hybrid", args.top_k)
        report["mode"] = args.mode or "hybrid"
        report["rerank"] = False

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
