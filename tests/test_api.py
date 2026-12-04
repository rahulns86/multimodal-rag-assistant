import pytest
from fastapi.testclient import TestClient

from rag import api
from rag.config import get_settings
from tests.conftest import DATA


@pytest.fixture
def client(loaded_pipeline):
    api.app.state.pipeline = loaded_pipeline
    with TestClient(api.app) as c:
        yield c
    api.app.state.pipeline = None


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["chunks"] > 0


def test_query(client):
    r = client.post("/query", json={"question": "How many days of annual leave?"})
    body = r.json()
    assert r.status_code == 200
    assert body["citations"][0]["source"] == "hr_leave_policy.md"


def test_query_rejects_bad_type(client):
    r = client.post("/query", json={"question": "hi", "source_types": ["video"]})
    assert r.status_code == 422


def test_stream(client):
    r = client.post("/query/stream", json={"question": "What is the warranty?"})
    assert r.status_code == 200
    assert "event: sources" in r.text and "event: done" in r.text


def test_upload_and_reject_types(client):
    with open(DATA / "knowledge" / "text" / "product_faq.txt", "rb") as f:
        r = client.post("/ingest/files", files=[("files", ("faq_copy.txt", f.read()))])
    assert r.status_code == 200 and r.json()["chunks"] > 0
    r = client.post("/ingest/files", files=[("files", ("virus.exe", b"MZ"))])
    assert r.status_code == 415


def test_ssrf_via_api(client):
    r = client.post("/ingest/url", json={"url": "http://127.0.0.1:6333"})
    assert r.status_code == 400


def test_api_key_required(client, monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", "secret")
    get_settings.cache_clear()
    try:
        assert client.post("/query", json={"question": "hi"}).status_code == 401
        r = client.post("/query", json={"question": "warranty"}, headers={"X-API-Key": "secret"})
        assert r.status_code == 200
    finally:
        monkeypatch.delenv("RAG_API_KEY")
        get_settings.cache_clear()
