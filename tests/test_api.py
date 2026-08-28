import pytest
from fastapi.testclient import TestClient

from agentkit.api import create_app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PROVIDER", "scripted")
    from agentkit.config import get_settings

    get_settings.cache_clear()
    with TestClient(create_app()) as test_client:
        yield test_client


def test_status_lists_tools_and_budgets(client):
    body = client.get("/api/status").json()
    assert body["status"] == "ok"
    assert "issue_refund" in body["tools"]
    assert body["budgets"]["max_steps"] > 0


def test_run_returns_a_full_trace(client):
    body = client.post(
        "/api/run", json={"question": "What is the shipping lead time for pallets?"}
    ).json()
    assert body["completed"]
    assert any(step["kind"] == "tool_call" for step in body["steps"])
    assert body["elapsed_ms"] >= 0


def test_run_rejects_an_empty_question(client):
    assert client.post("/api/run", json={"question": ""}).status_code == 422


def test_side_effect_suspends_and_can_be_approved(client):
    pending = client.post("/api/run", json={"question": "Refund order ORD-1004 please"}).json()
    assert pending["completed"] is False
    assert pending["awaiting_approval"]["tool"] == "issue_refund"

    resumed = client.post(
        "/api/approve", json={"run_id": pending["run_id"], "approved": True, "note": "ok"}
    ).json()
    assert resumed["completed"]
    assert any(step["kind"] == "approval_decision" for step in resumed["steps"])


def test_side_effect_can_be_denied(client):
    pending = client.post("/api/run", json={"question": "Refund order ORD-1004 please"}).json()
    resumed = client.post(
        "/api/approve",
        json={"run_id": pending["run_id"], "approved": False, "note": "Manager review"},
    ).json()

    assert not any(
        step["kind"] == "tool_call" and step["tool"] == "issue_refund" for step in resumed["steps"]
    )


def test_approving_an_unknown_run_is_404(client):
    response = client.post("/api/approve", json={"run_id": "nope", "approved": True})
    assert response.status_code == 404


def test_openapi_is_served(client):
    schema = client.get("/openapi.json").json()
    assert "/api/run" in schema["paths"]
