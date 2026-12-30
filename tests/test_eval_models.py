import json
from pathlib import Path

import pytest

from coach.eval.models import load_eval_set

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "eval.json"


def test_load_eval_fixture():
    es = load_eval_set(FIXTURE)
    assert es.schema_version == 1
    assert len(es.cases) == 2
    assert es.cases[0].question_id == "K001"
    assert es.cases[0].gold_chunks[0].field == "answer"


def test_rejects_wrong_schema(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["schema_version"] = 99
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_eval_set(path)
