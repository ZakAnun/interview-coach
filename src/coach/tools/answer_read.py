from coach.tools.gating import require_state
from coach.tools.registry import ToolSpec, register

SCHEMA = {
    "type": "object",
    "properties": {
        "question_id": {"type": "string"},
        "query": {"type": "string"},
        "top_k": {"type": "integer"},
    },
    "required": ["question_id", "query"],
    "additionalProperties": False,
}


async def answer_read(index, state: str, question_id: str, query: str, top_k: int = 8) -> dict:
    require_state(state, frozenset({"evaluating"}))
    chunks = index.retrieve(question_id, query, top_k)
    return {"chunks": [
        {"card_id": c.card_id, "field": c.field, "fragment": c.text, "content_sha256": c.content_sha256}
        for c in chunks
    ]}


register(ToolSpec(
    name="answer_read",
    description="读取参考答案分片（仅评价阶段可用）。",
    allowed_states=frozenset({"evaluating"}),
    input_schema=SCHEMA,
    handler=answer_read,
))
