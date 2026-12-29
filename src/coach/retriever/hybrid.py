from __future__ import annotations


def rrf_fuse(scores: list[dict[str, float]], k: int = 60) -> dict[str, float]:
    fused: dict[str, float] = {}
    for scored in scores:
        ranked = sorted(scored.items(), key=lambda kv: -kv[1])
        for rank, (chunk_id, _) in enumerate(ranked):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return fused
