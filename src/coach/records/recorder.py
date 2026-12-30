from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from coach.records.attribution import attribution_class


@dataclass
class FeedbackRecord:
    session_id: str
    question_id: str
    client_answer_id: str
    evidence: list[dict]
    usage: dict | None
    state: str


def record_feedback(record: FeedbackRecord, records_path: str) -> None:
    path = Path(records_path) / "feedback.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def record_badcase(
    records_path: str,
    *,
    attribution: str,
    session_id: str | None = None,
    question_id: str | None = None,
    detail: str = "",
) -> None:
    payload = {
        "attribution": attribution_class(attribution),
        "session_id": session_id,
        "question_id": question_id,
        "detail": detail,
    }
    path = Path(records_path) / "badcases.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
