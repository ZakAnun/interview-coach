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

    reranker = None
    rerank_ms = None
    if args.rerank:
        reranker = CrossEncoderReranker("BAAI/bge-reranker-base")
        start = time.monotonic()
        report = run_ablation(index, eval_set, reranker, args.mode, args.top_k)
        rerank_ms = round((time.monotonic() - start) * 1000)
    else:
        report = run_ablation(index, eval_set, None, args.mode, args.top_k)

    report["mode"] = args.mode
    report["rerank"] = args.rerank
    report["rerank_total_ms"] = rerank_ms
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
