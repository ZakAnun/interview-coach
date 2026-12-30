from fastapi.testclient import TestClient

from coach.app import create_app
from coach.config import Settings


def make_settings() -> Settings:
    return Settings(
        coach_api_key="k", deepseek_api_key="ds",
        rate_limit_requests=2, rate_limit_window=60, max_request_bytes=200,
    )


def test_rate_limit_returns_429():
    app = create_app(make_settings())
    c = TestClient(app)
    assert c.get("/v1/health").status_code == 200
    assert c.get("/v1/health").status_code == 200
    assert c.get("/v1/health").status_code == 429


def test_body_size_limit_returns_413():
    app = create_app(make_settings())
    c = TestClient(app)
    r = c.post("/v1/command", json={"utterance": "x" * 300, "os": "android"}, headers={"Authorization": "Bearer k"})
    assert r.status_code == 413
