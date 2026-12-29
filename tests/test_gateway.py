import json

from coach.config import Settings
from coach.gateway.base import Message, create_chat_model
from coach.gateway.deepseek import DeepSeekChatModel, delta_from_sse_chunk
from coach.gateway.usage import Usage


def test_create_chat_model_selects_deepseek():
    settings = Settings(coach_api_key="k", deepseek_api_key="ds")
    assert isinstance(create_chat_model(settings), DeepSeekChatModel)


def test_create_chat_model_rejects_unknown_provider():
    settings = Settings(coach_api_key="k", deepseek_api_key="ds", llm_provider="nope")
    try:
        create_chat_model(settings)
    except ValueError as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_delta_from_sse_chunk():
    payload = json.dumps({"choices": [{"delta": {"content": "你好"}}]})
    assert delta_from_sse_chunk(payload) == "你好"
    assert delta_from_sse_chunk("[DONE]") is None
    assert delta_from_sse_chunk(json.dumps({"choices": [{"delta": {}}]})) is None


def test_usage_defaults():
    u = Usage()
    assert u.prompt_tokens == 0 and u.completion_tokens == 0 and u.provider == ""
