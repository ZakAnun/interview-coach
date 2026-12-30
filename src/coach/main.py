from __future__ import annotations

import uvicorn

from coach.app import create_app
from coach.config import Settings
from coach.retriever.dense import SentenceTransformerEmbedder
from coach.retriever.index import SearchIndex
from coach.retriever.rerank import CrossEncoderReranker
from coach.snapshot import load_snapshot


def build_app():
    settings = Settings.from_env()
    index = None
    if settings.snapshot_path:
        embedder = SentenceTransformerEmbedder(settings.embedding_model)
        reranker = CrossEncoderReranker() if settings.rerank_enabled else None
        index = SearchIndex.build(load_snapshot(settings.snapshot_path), embedder, reranker=reranker)
    return create_app(settings, index=index)


app = build_app()


if __name__ == "__main__":
    uvicorn.run("coach.main:app", host="0.0.0.0", port=8000, reload=True)
