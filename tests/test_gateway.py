from coach.config import Settings
from coach.gateway.base import create_chat_model
from coach.gateway.deepseek import DeepSeekChatModel, iter_stream_deltas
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


def test_iter_stream_deltas_yields_delta_and_stops_at_done():
    lines = [
        'data: {"choices":[{"delta":{"content":"你"}}]}',
        "data: [DONE]",
    ]
    out = list(iter_stream_deltas(lines))
    assert [(d, u) for d, u in out] == [("你", {})]


def test_iter_stream_deltas_extracts_usage_and_skips_empty_delta():
    lines = [
        'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":5,"completion_tokens":2}}',
        'data: {"choices":[{"delta":{"content":"好"}}]}',
    ]
    out = list(iter_stream_deltas(lines))
    assert [d for d, _ in out] == ["好"]
    assert out[0][1] == {"prompt_tokens": 5, "completion_tokens": 2}


def test_usage_defaults():
    u = Usage()
    assert u.prompt_tokens == 0 and u.completion_tokens == 0 and u.provider == ""
