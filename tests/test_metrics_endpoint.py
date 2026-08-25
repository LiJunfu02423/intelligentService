from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings


def test_metrics_endpoint_contract_and_secret_redaction():
    client = TestClient(create_app(settings=Settings(api_auth_mode="disabled")))
    client.post("/chat", json={"message": "新手预算1000以内推荐网球拍", "user_id": "user-123"})

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "chat_requests_total 1" in response.text
    assert "llm_calls_total" in response.text
    assert "tool_calls_total" in response.text
    assert "quality_gate_blocks_total" in response.text
    assert "sk-" not in response.text
