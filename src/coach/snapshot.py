from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SnapshotCard:
    id: str
    type: str
    status: str
    title: str
    summary: str
    answer: str
    extras: str
    content_sha256: str


@dataclass(frozen=True)
class Snapshot:
    schema_version: int
    source_version: str
    cards_sha256: str
    generated_at: str
    cards: list[SnapshotCard]

    def active_knowledge_cards(self) -> list[SnapshotCard]:
        return [c for c in self.cards if c.type == "知识" and c.status == "active"]


def load_snapshot(path: str | Path) -> Snapshot:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"不支持的 schema_version: {data.get('schema_version')}")
    cards = [
        SnapshotCard(
            id=c["id"], type=c["type"], status=c["status"], title=c["title"],
            summary=c["summary"], answer=c["answer"], extras=c["extras"],
            content_sha256=c["content_sha256"],
        )
        for c in data["cards"]
    ]
    ids = [c.id for c in cards]
    if len(ids) != len(set(ids)):
        raise ValueError("快照存在重复卡片 id")
    return Snapshot(
        schema_version=data["schema_version"],
        source_version=data["source_version"],
        cards_sha256=data["cards_sha256"],
        generated_at=data["generated_at"],
        cards=cards,
    )
