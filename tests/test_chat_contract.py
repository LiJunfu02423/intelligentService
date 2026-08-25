from fastapi.testclient import TestClient

from agent.runner import AgentRunner
from api.main import create_app
from core.config import Settings


def test_chat_response_contract_contains_runtime_fields():
    client = TestClient(create_app(settings=Settings(api_auth_mode="disabled")))

    response = client.post(
        "/chat",
        json={
            "message": "新手预算1000以内推荐网球拍",
            "user_id": "user-123",
            "locale": "zh",
            "metadata": {"debug": True},
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"]
    assert body["trace_id"]
    assert body["route"]
    assert isinstance(body["confidence"], float)
    assert body["answer"]
    assert "timings" in body["metadata"]
    assert "spans" in body["metadata"]
    assert "memory" in body["metadata"]
    assert "detected_routes" in body["metadata"]
    assert "executed_routes" in body["metadata"]
    assert "business_agents" in body["metadata"]
    assert "business_agent_stats" in body["metadata"]
    assert body["metadata"]["business_agents"]["executed"]
    assert isinstance(body["tool_results"], list)
    assert isinstance(body["retrieved_docs"], list)


def test_default_auto_backend_does_not_use_chroma_embedding_on_chat():
    settings = Settings(llm_backend="fake", model_server="fake-server", model_judge="fake-judge", rag_backend="auto")
    runner = AgentRunner(settings=settings)

    response = runner.chat("退货政策是什么", user_id="user-123")

    assert response.metadata["retrieval_backend"] == "jsonl"
    assert response.metadata["timings"]["total_ms"] < 8000
