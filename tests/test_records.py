import json

from coach.records.attribution import attribution_class
from coach.records.recorder import FeedbackRecord, record_feedback


def test_record_feedback_writes_jsonl(tmp_path):
    record_feedback(FeedbackRecord("s1", "K001", "a1", [{"card_id": "K001"}], {"provider": "fake"}, "done"), str(tmp_path))
    lines = (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["session_id"] == "s1" and data["state"] == "done"


def test_record_badcase_writes_jsonl(tmp_path):
    from coach.records.recorder import record_badcase

    record_badcase(
        str(tmp_path),
        attribution="generation",
        session_id="s1",
        question_id="K001",
        detail="llm down",
    )
    lines = (tmp_path / "badcases.jsonl").read_text(encoding="utf-8").strip().splitlines()
    data = json.loads(lines[0])
    assert data["attribution"] == "generation"
    assert data["session_id"] == "s1"


def test_attribution_class():
    assert attribution_class("retrieval") == "retrieval"
    try:
        attribution_class("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
