from __future__ import annotations

import re
from dataclasses import dataclass

from coach.snapshot import SnapshotCard

FIELDS = ("summary", "answer", "extras")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    card_id: str
    field: str
    order: int
    text: str
    content_sha256: str


def _split_pieces(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_card(card: SnapshotCard) -> list[Chunk]:
    chunks: list[Chunk] = []
    for field in FIELDS:
        text = getattr(card, field) or ""
        for order, piece in enumerate(_split_pieces(text)):
            chunks.append(Chunk(
                chunk_id=f"{card.id}:{field}:{order}",
                card_id=card.id,
                field=field,
                order=order,
                text=piece,
                content_sha256=card.content_sha256,
            ))
    return chunks
