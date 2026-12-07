from fastapi.testclient import TestClient

from src.api.main import app
from src.bandit import CATALOG_BY_ID

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_recommend_endpoint_returns_valid_response():
    r = client.post("/recommend", json={
        "task_description": "Write a Python function that reverses a linked list.",
        "cost_weight": 0.3, "latency_weight": 0.3, "confidence_weight": 0.4,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["task_type"] == "code_generation"
    assert len(body["ranked"]) == len(CATALOG_BY_ID)
    assert body["recommendation"] == body["ranked"][0]["model_id"]


def test_recommend_filters_by_context_tokens():
    r = client.post("/recommend", json={
        "task_description": "Summarize this entire multi-repository codebase.",
        "cost_weight": 0.3, "latency_weight": 0.3, "confidence_weight": 0.4,
        "context_tokens": 2_000_000,
    })
    assert r.status_code == 200
    body = r.json()
    assert len(body["ranked"]) >= 1
    assert all(row["context_window"] >= 2_000_000 for row in body["ranked"])


def test_recommend_rejects_short_description():
    r = client.post("/recommend", json={"task_description": "a"})
    assert r.status_code == 422


def test_feedback_loop_updates_bandit_posterior():
    rec = client.post("/recommend", json={"task_description": "Summarize this article about AI safety."}).json()
    r = client.post("/feedback", json={
        "task_type": rec["task_type"],
        "model_id": rec["recommendation"],
        "quality": 0.9, "confidence": 0.9, "cost_usd": 0.001, "latency_ms": 400,
    })
    assert r.status_code == 200
    assert r.json()["n_pulls"] >= 1


def test_feedback_rejects_unknown_task_type():
    r = client.post("/feedback", json={
        "task_type": "not_a_real_task_type_xyz",
        "model_id": next(iter(CATALOG_BY_ID)),
        "quality": 0.9, "confidence": 0.9, "cost_usd": 0.001, "latency_ms": 400,
    })
    assert r.status_code == 400


def test_list_models_returns_catalog():
    r = client.get("/models")
    assert r.status_code == 200
    assert len(r.json()) == len(CATALOG_BY_ID)
