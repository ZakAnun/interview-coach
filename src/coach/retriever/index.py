from __future__ import annotations

from coach.retriever.chunker import Chunk, chunk_card
from coach.retriever.dense import DenseIndex, Embedder
from coach.retriever.hybrid import rrf_fuse
from coach.retriever.sparse import BM25Index
from coach.snapshot import Snapshot, SnapshotCard


_UNSET = object()


class SearchIndex:
    def __init__(
        self,
        snapshot: Snapshot,
        chunks: list[Chunk],
        bm25: BM25Index,
        dense: DenseIndex,
        embedder: Embedder,
        reranker=None,
    ) -> None:
        self.snapshot = snapshot
        self.chunks = chunks
        self.bm25 = bm25
        self.dense = dense
        self.embedder = embedder
        self.reranker = reranker
        self.last_degradation: str | None = None

    @classmethod
    def build(cls, snapshot: Snapshot, embedder: Embedder, reranker=None) -> "SearchIndex":
        chunks: list[Chunk] = []
        for card in snapshot.cards:
            chunks.extend(chunk_card(card))
        bm25 = BM25Index()
        bm25.add(chunks)
        dense = DenseIndex()
        if chunks:
            dense.add(embedder.embed([c.text for c in chunks]), chunks)
        return cls(snapshot, chunks, bm25, dense, embedder, reranker=reranker)

    def retrieve(self, question_id: str, query: str, top_k: int = 8, reranker=_UNSET, mode: str = "hybrid") -> list[Chunk]:
        self.last_degradation = None
        scoped = [c for c in self.chunks if c.card_id == question_id and c.field in ("answer", "extras")]
        knowledge_ids = {c.id for c in self.snapshot.cards if c.type == "知识"}
        others = [c for c in self.chunks if c.card_id != question_id and c.card_id in knowledge_ids and c.field in ("answer", "extras")]
        batch = top_k * 2
        picked = self._fuse_rank(scoped, query, batch, mode)
        if len(picked) < batch:
            picked += self._fuse_rank(others, query, batch - len(picked), mode)
        active = self.reranker if reranker is _UNSET else reranker
        if active is not None and len(picked) > 1:
            try:
                picked = active.rerank(query, picked)
            except Exception:
                self.last_degradation = "rerank"
        return picked[:top_k]

    def pick_question(self, fixed_id: str | None = None) -> SnapshotCard | None:
        cards = self.snapshot.active_knowledge_cards()
        if fixed_id:
            return next((c for c in cards if c.id == fixed_id), None)
        return cards[0] if cards else None

    def pick_next_question(self, exclude_ids: set[str] | None = None) -> SnapshotCard | None:
        cards = self.snapshot.active_knowledge_cards()
        excluded = exclude_ids or set()
        return next((c for c in cards if c.id not in excluded), None)

    def meta(self) -> dict:
        return {"source_version": self.snapshot.source_version, "cards_sha256": self.snapshot.cards_sha256}

    def _fuse_rank(self, candidates: list[Chunk], query: str, top_k: int, mode: str = "hybrid") -> list[Chunk]:
        if not candidates:
            return []
        allowed = {c.chunk_id for c in candidates}
        sparse = {k: v for k, v in self.bm25.scores(query).items() if k in allowed}
        dense = {k: v for k, v in self.dense.scores(self.embedder.embed([query])[0]).items() if k in allowed}
        if mode == "dense_only":
            fused = dense
        elif mode == "sparse_only":
            fused = sparse
        else:
            fused = rrf_fuse([s for s in (sparse, dense) if s])
        order = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        by_id = {c.chunk_id: c for c in candidates}
        return [by_id[cid] for cid, _ in order if cid in by_id]
