from __future__ import annotations

from coach.gateway.base import Message
from coach.retriever.chunker import Chunk
from coach.snapshot import SnapshotCard

HINT_FALLBACK = "先抓住题目在问什么，再用自己的话组织要点。"


def public_question(card: SnapshotCard) -> dict:
    return {"id": card.id, "type": card.type, "title": card.title}


def build_feedback_messages(evidence: list[Chunk], answer_text: str) -> list[Message]:
    refs = "\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(evidence))
    system = (
        "你是面试陪练。基于给定参考材料评价用户回答，指出覆盖与遗漏，"
        "引用材料时用 [n] 标注。若材料不足以评价，明确说明未覆盖。"
    )
    user = f"参考材料：\n{refs}\n\n用户回答：\n{answer_text}"
    return [Message("system", system), Message("user", user)]


def chunk_to_citation(chunk: Chunk) -> dict:
    return {
        "card_id": chunk.card_id,
        "field": chunk.field,
        "fragment": chunk.text,
        "content_sha256": chunk.content_sha256,
    }


def citation_to_chunk(citation: dict, order: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{citation['card_id']}:{citation['field']}:{order}",
        card_id=citation["card_id"],
        field=citation["field"],
        order=order,
        text=citation["fragment"],
        content_sha256=citation["content_sha256"],
    )


def sanitize_hint(text: str, summary: str, answer: str) -> str:
    cleaned = text or ""
    for secret in (summary, answer):
        if secret:
            cleaned = cleaned.replace(secret, "")
    cleaned = " ".join(cleaned.split())
    return cleaned or HINT_FALLBACK
