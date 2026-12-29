from coach.records.recorder import FeedbackRecord, record_feedback
from coach.tools.gating import require_state
from coach.tools.registry import ToolSpec, register

SCHEMA = {
    "type": "object",
    "properties": {
        "session_id": {"type": "string"},
        "question_id": {"type": "string"},
        "client_answer_id": {"type": "string"},
        "evidence": {"type": "array"},
        "usage": {"type": "object"},
    },
    "required": ["session_id", "question_id", "client_answer_id"],
    "additionalProperties": False,
}


async def progress_record(state: str, records_path: str, *, session_id: str, question_id: str, client_answer_id: str, evidence: list[dict], usage: dict | None) -> None:
    require_state(state, frozenset({"recording"}))
    record_feedback(
        FeedbackRecord(session_id, question_id, client_answer_id, evidence, usage, "done"),
        records_path,
    )


register(ToolSpec(
    name="progress_record",
    description="记录一道题的评价进度（仅记录阶段可用）。",
    allowed_states=frozenset({"recording"}),
    input_schema=SCHEMA,
    handler=progress_record,
))
