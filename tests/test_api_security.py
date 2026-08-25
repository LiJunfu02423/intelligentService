import json

from fastapi.testclient import TestClient
from pydantic import SecretStr

from api.main import create_app
from core.config import Settings


def _secure_app():
    return create_app(
        settings=Settings(
            llm_backend="fake",
            model_server="fake-server",
            model_judge="fake-judge",
            api_auth_mode="required",
            api_auth_tokens_json=SecretStr(
                json.dumps(
                    {
                        "customer-token": {"subject": "customer-1", "roles": ["chat"]},
                        "ops-token": {"subject": "operator-1", "roles": ["chat", "ops", "debug"]},
                    }
                )
            ),
        )
    )


def test_protected_api_rejects_missing_or_unknown_bearer_token():
    client = TestClient(_secure_app())

    missing = client.post("/chat", json={"message": "你好"})
    unknown = client.post("/chat", headers={"Authorization": "Bearer unknown"}, json={"message": "你好"})

    assert missing.status_code == 401
    assert unknown.status_code == 401
    assert missing.json()["error"]["code"] == "authentication_required"
    assert missing.json()["error"]["trace_id"]


def test_unconfigured_required_auth_returns_controlled_service_unavailable():
    app = create_app(
        settings=Settings(
            llm_backend="fake",
            model_server="fake-server",
            model_judge="fake-judge",
            api_auth_mode="required",
        )
    )
    client = TestClient(app)

    response = client.post("/chat", json={"message": "你好"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "auth_not_configured"
    assert response.json()["error"]["trace_id"]


def test_chat_role_cannot_access_ops_metrics():
    client = TestClient(_secure_app())

    response = client.get("/metrics", headers={"Authorization": "Bearer customer-token"})

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "permission_denied"


def test_ops_role_can_access_metrics():
    client = TestClient(_secure_app())

    response = client.get("/metrics", headers={"Authorization": "Bearer ops-token"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")


def test_authenticated_principal_cannot_override_user_id():
    client = TestClient(_secure_app())

    response = client.post(
        "/chat",
        headers={"Authorization": "Bearer customer-token"},
        json={"message": "你好", "user_id": "another-customer"},
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "tenant_forbidden"


def test_non_debug_chat_response_hides_internal_runtime_data():
    client = TestClient(_secure_app())

    response = client.post(
        "/chat",
        headers={"Authorization": "Bearer customer-token"},
        json={"message": "新手预算1000以内推荐网球拍"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["metadata"] == {"channel": "chat"}
    assert body["tool_results"] == []
    assert body["retrieved_docs"] == []


def test_debug_role_must_explicitly_request_internal_runtime_data():
    client = TestClient(_secure_app())

    hidden = client.post(
        "/chat",
        headers={"Authorization": "Bearer ops-token"},
        json={"message": "新手预算1000以内推荐网球拍"},
    )
    revealed = client.post(
        "/chat",
        headers={"Authorization": "Bearer ops-token"},
        json={"message": "新手预算1000以内推荐网球拍", "metadata": {"debug": True}},
    )

    assert hidden.status_code == 200
    assert hidden.json()["metadata"] == {"channel": "chat"}
    assert revealed.status_code == 200
    assert revealed.json()["metadata"]["spans"]
    assert revealed.json()["tool_results"]


def test_workflow_exception_is_deidentified_for_clients():
    class BrokenRunner:
        def chat(self, **kwargs):
            raise RuntimeError("internal database password=secret")

    app = create_app(settings=Settings(api_auth_mode="disabled"))
    app.state.runner = BrokenRunner()
    client = TestClient(app)

    response = client.post("/chat", json={"message": "你好"})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "workflow_failed"
    assert response.json()["error"]["message"] == "服务内部错误，请稍后再试。"
    assert response.json()["error"]["trace_id"]
    assert "secret" not in response.text
