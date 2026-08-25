from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings


def _local_app():
    return create_app(settings=Settings(api_auth_mode="disabled"))


def test_health_returns_ok():
    client = TestClient(_local_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_missing_message_returns_invalid_request():
    client = TestClient(_local_app())

    response = client.post("/chat", json={"user_id": "user-123"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_chat_returns_contract_shape_with_spans_and_session():
    client = TestClient(_local_app())

    response = client.post(
        "/chat",
        json={
            "message": "我是新手，预算1000以内推荐网球拍",
            "user_id": "user-123",
            "locale": "zh",
            "metadata": {"debug": True},
        },
    )

    assert response.status_code == 200
    payload = response.json()
    for key in [
        "session_id",
        "answer",
        "route",
        "confidence",
        "clarification",
        "handoff_required",
        "metadata",
        "tool_results",
        "retrieved_docs",
        "trace_id",
    ]:
        assert key in payload
    assert payload["route"] == "product_recommendation"
    assert isinstance(payload["metadata"]["llm_calls"], int)
    assert isinstance(payload["metadata"]["spans"], list)
    assert payload["tool_results"]


def test_chat_reuses_session_history_count():
    client = TestClient(_local_app())

    first = client.post(
        "/chat", json={"message": "你好", "user_id": "user-123", "metadata": {"debug": True}}
    ).json()
    second = client.post(
        "/chat",
        json={
            "message": "继续推荐",
            "user_id": "user-123",
            "session_id": first["session_id"],
            "metadata": {"debug": True},
        },
    ).json()

    assert second["session_id"] == first["session_id"]
    assert second["metadata"]["session_message_count"] >= 3
