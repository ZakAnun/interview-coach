import json
from pathlib import Path

import pytest

from coach.snapshot import load_snapshot

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot.json"


def test_load_fixture():
    snap = load_snapshot(FIXTURE)
    assert snap.schema_version == 1
    assert len(snap.cards) == 3
    assert snap.cards[0].id == "K001"


def test_rejects_wrong_schema_version(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["schema_version"] = 99
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_snapshot(path)


def test_rejects_duplicate_ids(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["cards"].append(dict(data["cards"][0]))
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_snapshot(path)
