import pytest
from fastapi.testclient import TestClient

from agent.workflow.answer_synthesis import EvidenceConstrainedAnswerSynthesisAgent
from agent.workflow.route_planner import LLMRoutePlanner
from api.main import create_app
from core.config import Settings
from core.llm_client import LLMClientError, LLMServiceUnavailable
from monitor.span_recorder import SpanRecorder


class BrokenLLM:
    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
        raise LLMClientError("llm_http_error")

    def text_completion(self, system_prompt, user_prompt, timeout_s=8):
        raise LLMClientError("llm_http_error")


def test_route_llm_failure_raises_service_unavailable_instead_of_heuristic_plan():
    recorder = SpanRecorder("trace-strict-route")
    planner = LLMRoutePlanner(llm=BrokenLLM(), span_recorder=recorder, timeout_s=1.0)

    with pytest.raises(LLMServiceUnavailable) as raised:
        planner.plan("查询订单T20260726001")

    assert raised.value.error_code == "llm_http_error"
    fallback_span = next(span for span in recorder.summary()["spans"] if span["name"] == "route_fallback")
    assert fallback_span["success"] is False


def test_answer_llm_failure_raises_service_unavailable_instead_of_template():
    agent = EvidenceConstrainedAnswerSynthesisAgent(llm=BrokenLLM(), timeout_s=1.0)

    with pytest.raises(LLMServiceUnavailable) as raised:
        agent.synthesize_with_metadata(
            route="general_chat",
            slots={},
            tool_results=[],
            locale="zh",
            message="你好",
        )

    assert raised.value.error_code == "llm_http_error"


def test_answer_synthesis_without_llm_raises_service_unavailable_instead_of_template():
    agent = EvidenceConstrainedAnswerSynthesisAgent()

    with pytest.raises(LLMServiceUnavailable) as raised:
        agent.synthesize_with_metadata(
            route="product_recommendation",
            slots={"category": "racket"},
            tool_results=[],
            locale="zh",
            message="推荐一支球拍",
        )

    assert raised.value.error_code == "answer_synthesis_requires_llm"


def test_chat_returns_503_with_safe_llm_error_contract():
    app = create_app(settings=Settings(api_auth_mode="disabled"))

    class FailingRunner:
        def chat(self, **kwargs):
            raise LLMServiceUnavailable("llm_api_overloaded", trace_id="trace-api-503")

    app.state.runner = FailingRunner()
    client = TestClient(app)

    response = client.post("/chat", json={"message": "你好", "user_id": "user-123"})

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "code": "llm_api_overloaded",
            "message": "服务暂时不可用，请稍后再试。",
            "trace_id": "trace-api-503",
        }
    }
