from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from coach.api.auth import require_auth
from coach.app import create_app
from coach.config import Settings


def make_settings() -> Settings:
    return Settings(coach_api_key="test-key", deepseek_api_key="ds-test")


def test_health_requires_no_auth():
    client = TestClient(create_app(make_settings()))
    r = client.get("/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_require_auth_401_without_token():
    app = create_app(make_settings())

    @app.get("/secret", dependencies=[Depends(require_auth)])
    async def secret():
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/secret").status_code == 401
    assert client.get("/secret", headers={"Authorization": "Bearer test-key"}).status_code == 200
    assert client.get("/secret", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_meta_requires_auth_and_returns_status():
    app = create_app(make_settings())
    client = TestClient(app)
    assert client.get("/v1/meta").status_code == 401
    r = client.get("/v1/meta", headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200
    assert set(r.json()) == {"snapshot_version", "cards_sha256", "llm_provider", "rerank_enabled"}
    assert r.json()["snapshot_version"] is None
    assert r.json()["llm_provider"] == "deepseek"
    assert r.json()["rerank_enabled"] is False
