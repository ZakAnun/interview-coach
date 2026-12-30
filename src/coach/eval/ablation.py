from __future__ import annotations

import argparse
import json
import time

from coach.eval.harness import run_ablation
from coach.eval.models import load_eval_set
from coach.retriever.dense import SentenceTransformerEmbedder
from coach.retriever.index import SearchIndex
from coach.retriever.rerank import CrossEncoderReranker
from coach.snapshot import load_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="离线评测消融")
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=["dense_only", "sparse_only", "hybrid"], default="hybrid")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()

    index = SearchIndex.build(load_snapshot(args.snapshot), SentenceTransformerEmbedder("BAAI/bge-small-zh-v1.5"))
    eval_set = load_eval_set(args.eval)

    class TimedReranker:
        def __init__(self, inner):
            self.inner = inner
            self.latencies_ms: list[float] = []

        def rerank(self, query, chunks):
            start = time.monotonic()
            result = self.inner.rerank(query, chunks)
            self.latencies_ms.append((time.monotonic() - start) * 1000)
            return result

    def p50(values):
        if not values:
            return None
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    if args.rerank:
        timed = TimedReranker(CrossEncoderReranker("BAAI/bge-reranker-base"))
        report = run_ablation(index, eval_set, timed, args.mode, args.top_k)
        report["rerank_p50_ms"] = round(p50(timed.latencies_ms), 2) if timed.latencies_ms else None
        report["rerank_calls"] = len(timed.latencies_ms)
    else:
        report = run_ablation(index, eval_set, None, args.mode, args.top_k)

    report["mode"] = args.mode
    report["rerank"] = args.rerank
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
