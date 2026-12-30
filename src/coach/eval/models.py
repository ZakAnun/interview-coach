from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalChunk:
    card_id: str
    field: str
    fragment: str


@dataclass(frozen=True)
class EvalCase:
    question_id: str
    question: str
    answer: str
    gold_chunks: list[EvalChunk]


@dataclass(frozen=True)
class EvalSet:
    schema_version: int
    cases: list[EvalCase]


def load_eval_set(path: str | Path) -> EvalSet:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"不支持的 schema_version: {data.get('schema_version')}")
    cases = [
        EvalCase(
            question_id=c["question_id"],
            question=c["question"],
            answer=c["answer"],
            gold_chunks=[EvalChunk(**g) for g in c["gold_chunks"]],
        )
        for c in data["cases"]
    ]
    return EvalSet(schema_version=data["schema_version"], cases=cases)
