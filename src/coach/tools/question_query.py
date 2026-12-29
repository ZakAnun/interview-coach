from coach.tools.gating import require_state
from coach.tools.registry import ToolSpec, register

SCHEMA = {
    "type": "object",
    "properties": {"exclude_ids": {"type": "array", "items": {"type": "string"}}},
    "additionalProperties": False,
}


async def question_query(index, state: str, exclude_ids: list[str] | None = None) -> dict:
    require_state(state, frozenset({"awaiting_answer"}))
    card = index.pick_next_question(set(exclude_ids or []))
    if card is None:
        return {"available": False}
    return {
        "available": True,
        "question": {"id": card.id, "type": card.type, "title": card.title, "status": card.status},
    }


register(ToolSpec(
    name="question_query",
    description="查询可出题卡片的公开字段（id/type/title/status），可排除已出题目。",
    allowed_states=frozenset({"awaiting_answer"}),
    input_schema=SCHEMA,
    handler=question_query,
))
