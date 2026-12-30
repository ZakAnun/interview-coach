from coach.agent.feedback import build_feedback_messages
from coach.retriever.chunker import Chunk
from coach.tools.gating import require_state
from coach.tools.registry import ToolSpec, register

SCHEMA = {
    "type": "object",
    "properties": {
        "answer_text": {"type": "string"},
        "question_id": {"type": "string"},
        "query": {"type": "string"},
    },
    "required": ["answer_text"],
    "additionalProperties": False,
}


async def evaluate_stream(model, settings, state: str, evidence: list[Chunk], answer_text: str):
    require_state(state, frozenset({"evaluating"}))
    async for delta in model.stream(build_feedback_messages(evidence, answer_text), settings.chat_model):
        yield delta


async def evaluate(model, settings, state: str, evidence: list[Chunk], answer_text: str) -> dict:
    parts: list[str] = []
    async for delta in evaluate_stream(model, settings, state, evidence, answer_text):
        parts.append(delta)
    usage = model.last_usage()
    usage_data = None
    if usage:
        usage_data = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "latency_ms": usage.latency_ms,
            "provider": usage.provider,
        }
    return {"summary": "".join(parts), "usage": usage_data}


register(ToolSpec(
    name="evaluate",
    description="基于参考答案分片生成评价（仅评价阶段可用）。",
    allowed_states=frozenset({"evaluating"}),
    input_schema=SCHEMA,
    handler=evaluate,
))
