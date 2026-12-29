from fastapi import APIRouter, Depends, Request

from coach.api.auth import require_auth

router = APIRouter(dependencies=[Depends(require_auth)])


@router.get("/v1/meta")
def meta(request: Request) -> dict:
    settings = request.app.state.settings
    index = request.app.state.index
    return {
        "snapshot_version": index.snapshot.source_version if index is not None else None,
        "cards_sha256": index.snapshot.cards_sha256 if index is not None else None,
        "llm_provider": settings.llm_provider,
        "rerank_enabled": settings.rerank_enabled,
    }
