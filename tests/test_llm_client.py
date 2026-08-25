import httpx
import json
import pytest

from core.config import Settings
from core.llm_client import FakeLLMClient, LLMClientError, OfficialAPIClient, make_llm_client
from core.llm_circuit_breaker import LLMCircuitBreaker
from monitor.span_recorder import SpanRecorder


def test_fake_structured_json_returns_route_slot_dict_and_records_span():
    recorder = SpanRecorder(trace_id="trace-llm")
    client = FakeLLMClient(model="fake-model", span_recorder=recorder)

    result = client.structured_json("", "我是新手，预算1000以内推荐网球拍", "route_slot_v1")

    assert result["route"] == "product_recommendation"
    assert result["slots"]["budget"] == "1000"
    assert recorder.summary()["llm_calls"] == 1
    assert recorder.summary()["spans"][0]["schema_name"] == "route_slot_v1"
    assert recorder.summary()["spans"][0]["structured_output"] is True
    assert recorder.summary()["spans"][0]["schema_valid"] is True


def test_fake_structured_json_validates_its_generated_contract_before_recording_success(monkeypatch):
    recorder = SpanRecorder(trace_id="trace-fake-schema-contract")
    client = FakeLLMClient(model="fake-server", span_recorder=recorder)

    monkeypatch.setattr("core.llm_client._fake_retrieval_rerank", lambda user_prompt: {"ranked_doc_ids": []})

    with pytest.raises(LLMClientError, match="llm_schema_invalid"):
        client.structured_json("", '{"candidates":[{"doc_id":"a"}]}', "retrieval_rerank_v1")

    assert recorder.summary()["spans"][-1]["structured_output"] is True
    assert recorder.summary()["spans"][-1]["schema_valid"] is False
    assert recorder.summary()["spans"][-1]["error_code"] == "llm_schema_invalid"


def test_fake_answer_synthesis_v3_returns_the_full_native_contract():
    result = FakeLLMClient().structured_json(
        "",
        '{"route":"general_chat","action":"answer_with_evidence","evidence":[]}',
        "answer_synthesis_v3",
    )

    assert {
        "answer",
        "handoff_required",
        "handoff_reason",
        "used_evidence_ids",
        "used_memory_ids",
        "refused_claims",
        "missing_fields",
        "claims",
        "referenced_product_ids",
        "obligation_coverage",
    } <= result.keys()
    assert isinstance(result["claims"], list)


@pytest.mark.parametrize("schema_name", ["answer_synthesis_v1", "answer_synthesis_v2"])
def test_legacy_answer_synthesis_schemas_are_not_supported(schema_name):
    with pytest.raises(LLMClientError, match="unsupported schema"):
        FakeLLMClient().structured_json("", "{}", schema_name)


def test_answer_synthesis_native_schema_requires_product_reference_ledger():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    payload = OfficialAPIClient(settings=settings).build_structured_payload("system", "user", "answer_synthesis_v3")
    schema = payload["tools"][0]["function"]["parameters"]

    assert "referenced_product_ids" in schema["properties"]
    assert "referenced_product_ids" in schema["required"]
    assert "obligation_coverage" in schema["required"]


def test_fake_text_completion_returns_string_and_records_span():
    recorder = SpanRecorder(trace_id="trace-text")
    client = FakeLLMClient(model="fake-model", span_recorder=recorder)

    result = client.text_completion("", "回答用户")

    assert isinstance(result, str)
    assert recorder.summary()["llm_calls"] == 1


def test_fake_text_completion_returns_valid_json_for_retrieval_prompts():
    client = FakeLLMClient(model="fake-model")

    rewrites = client.text_completion("你是网球商城知识库检索查询改写器。只输出 JSON 数组。", "用户查询: 退货政策")
    ranking = client.text_completion("你是网球商城知识库检索重排器。只输出 JSON 数组。", "候选文档: []")

    assert rewrites == "[]"
    assert ranking == "[]"


def test_invalid_schema_name_raises_clear_error():
    client = FakeLLMClient(model="fake-model")

    with pytest.raises(LLMClientError, match="unsupported schema"):
        client.structured_json("", "x", "unknown_v1")


def test_official_structured_json_payload_prefers_tool_calling():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    client = OfficialAPIClient(settings=settings)

    payload = client.build_structured_payload("system", "user", "route_slot_v1")

    assert payload["model"] == "deepseek-v4-flash"
    assert "tools" in payload
    assert payload["tool_choice"]["function"]["name"] == "route_slot_v1"
    assert payload["tools"][0]["function"]["parameters"]["type"] == "object"
    assert "api" not in str(payload).lower()


def test_official_client_ignores_ambient_proxy_by_default(monkeypatch):
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    captured: dict[str, object] = {}

    class CapturingClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def post(self, url, headers, json):
            request = httpx.Request("POST", url, headers=headers, json=json)
            return httpx.Response(
                200,
                request=request,
                json={
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "route_slot_v1",
                                            "arguments": '{"route":"product_recommendation","slots":{},"confidence":0.8}',
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr("core.llm_client.httpx.Client", CapturingClient)

    result = OfficialAPIClient(settings=settings).structured_json("system", "user", "route_slot_v1")

    assert result["route"] == "product_recommendation"
    assert captured.get("trust_env") is False


def test_official_function_calling_validates_schema_and_records_a_protocol_span():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    recorder = SpanRecorder(trace_id="trace-structured-contract")

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, span_recorder=recorder)

        def _post_chat(self, payload, timeout_s):
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "route_slot_v1",
                                        "arguments": '{"route":"product_recommendation","slots":{},"confidence":0.8}',
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    result = Client().structured_json_variant("system", "user", "route_slot_v1", provider_mode="function_calling")

    assert result["route"] == "product_recommendation"
    span = recorder.summary()["spans"][-1]
    assert span["structured_output"] is True
    assert span["schema_valid"] is True
    assert span["structured_output_mode"] == "function_calling"


def test_official_function_calling_rejects_schema_invalid_arguments_and_records_failure():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    recorder = SpanRecorder(trace_id="trace-structured-invalid")

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, span_recorder=recorder)

        def _post_chat(self, payload, timeout_s):
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "route_slot_v1",
                                        "arguments": '{"route":"not-a-route","slots":{},"confidence":0.8}',
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    with pytest.raises(LLMClientError, match="llm_schema_invalid"):
        Client().structured_json_variant("system", "user", "route_slot_v1", provider_mode="function_calling")

    span = recorder.summary()["spans"][-1]
    assert span["structured_output"] is True
    assert span["schema_valid"] is False
    assert span["error_code"] == "llm_schema_invalid"


def test_official_structured_json_marks_json_mode_when_provider_omits_tool_call():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    recorder = SpanRecorder(trace_id="trace-structured-fallback")

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, span_recorder=recorder)
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"route":"product_recommendation","slots":{},"confidence":0.8}'
                        }
                    }
                ]
            }

    result = Client().structured_json("system", "user", "route_slot_v1")

    assert result["route"] == "product_recommendation"
    assert len(recorder.summary()["spans"]) == 1
    span = recorder.summary()["spans"][0]
    assert span["structured_output_mode"] == "json_mode"
    assert span["structured_output_fallback"] is True
    assert span["schema_valid"] is True


def test_official_structured_json_falls_back_when_tool_arguments_are_not_json_text():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    recorder = SpanRecorder(trace_id="trace-null-tool-arguments")

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, span_recorder=recorder)
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            if len(self.calls) == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {"function": {"name": "route_slot_v1", "arguments": None}}
                                ]
                            }
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"route":"product_recommendation","slots":{},"confidence":0.8}'
                        }
                    }
                ]
            }

    client = Client()
    result = client.structured_json("system", "user", "route_slot_v1")

    assert result["route"] == "product_recommendation"
    assert len(client.calls) == 2
    assert client.calls[1]["response_format"]["type"] == "json_object"
    span = recorder.summary()["spans"][-1]
    assert span["structured_output_mode"] == "json_mode"
    assert span["schema_valid"] is True


def test_official_structured_json_reports_controlled_error_when_all_modes_have_malformed_tool_arguments():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    recorder = SpanRecorder(trace_id="trace-malformed-all-modes")

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, span_recorder=recorder)
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "route_slot_v1", "arguments": None}}
                            ]
                        }
                    }
                ]
            }

    client = Client()
    with pytest.raises(LLMClientError, match="llm_json_parse_failed"):
        client.structured_json("system", "user", "route_slot_v1")

    assert len(client.calls) == 3
    span = recorder.summary()["spans"][-1]
    assert span["structured_output_mode"] == "prompt_json"
    assert span["schema_valid"] is False
    assert span["error_code"] == "llm_json_parse_failed"


def test_official_structured_json_uses_prompt_json_only_after_json_mode_fails():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    recorder = SpanRecorder(trace_id="trace-prompt-json-falls-through")

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, span_recorder=recorder)
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            if len(self.calls) == 1:
                request = httpx.Request("POST", "https://example.test/v1/chat/completions")
                response = httpx.Response(
                    400,
                    request=request,
                    json={"error": {"message": "tools are unsupported"}},
                )
                raise httpx.HTTPStatusError("tools are unsupported", request=request, response=response)
            if len(self.calls) == 2:
                return {"choices": [{"message": {"content": "not json"}}]}
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"route":"product_recommendation","slots":{},"confidence":0.8}'
                        }
                    }
                ]
            }

    client = Client()
    result = client.structured_json("system", "user", "route_slot_v1")

    assert result["route"] == "product_recommendation"
    assert len(client.calls) == 3
    assert client.calls[1]["response_format"]["type"] == "json_object"
    assert "response_format" not in client.calls[2]
    assert len(recorder.summary()["spans"]) == 1
    span = recorder.summary()["spans"][0]
    assert span["structured_output_mode"] == "prompt_json"
    assert span["structured_output_fallback"] is True


def test_official_judge_client_uses_separate_endpoint_and_key():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://server.example.test",
        llm_api_key="server-secret",
        llm_judge_base_url="https://judge.example.test",
        llm_judge_api_key="judge-secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-flash",
    )

    client = make_llm_client(settings, use_judge=True)

    assert client.base_url == "https://judge.example.test"
    assert client._headers()["Authorization"] == "Bearer judge-secret"
    assert client.backend_key.startswith("https://judge.example.test::")


def test_official_structured_json_falls_back_to_json_mode_after_invalid_tool_result():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings)
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            if len(self.calls) == 1:
                return {"choices": [{"message": {"content": "不是JSON"}}]}
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"route":"product_recommendation","slots":{"budget":"1000"},"confidence":0.8}'
                        }
                    }
                ]
            }

    client = Client()

    result = client.structured_json("system", "user", "route_slot_v1")

    assert result["route"] == "product_recommendation"
    assert "tools" in client.calls[0]
    assert client.calls[1]["response_format"]["type"] == "json_object"


def test_official_structured_json_prefers_json_mode_when_tool_payload_is_rejected():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    recorder = SpanRecorder(trace_id="trace-tool-to-json-mode")

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(
                settings=settings,
                span_recorder=recorder,
                circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60),
            )
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            if len(self.calls) == 1:
                request = httpx.Request("POST", "https://example.test/v1/chat/completions")
                response = httpx.Response(
                    400,
                    request=request,
                    json={"error": {"message": "bad response status code 400"}},
                )
                raise httpx.HTTPStatusError("bad response status code 400", request=request, response=response)
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '好的{"primary_route":"order_status","candidate_routes":["order_status"],'
                                '"slots":{"order_id":"T20260726002"},"slots_by_route":{"order_status":{"order_id":"T20260726002"}},'
                                '"confidence":0.91,"urgency":"normal","mixed_intent":false,'
                                '"handoff_reason":null,"clarification":null}'
                            )
                        }
                    }
                ]
            }

    client = Client()

    result = client.structured_json("system", "user", "route_plan_v1")

    assert result["primary_route"] == "order_status"
    assert result["slots"]["order_id"] == "T20260726002"
    assert len(client.calls) == 2
    assert "tools" in client.calls[0]
    assert "tools" not in client.calls[1]
    assert client.calls[1]["response_format"]["type"] == "json_object"
    span = recorder.summary()["spans"][0]
    assert span["structured_output_mode"] == "json_mode"
    assert span["structured_output_fallback"] is True


def test_official_structured_json_tracks_transport_attempts_for_compatibility_fallback():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
        llm_retry_attempts=1,
        llm_retry_delay_s=0,
    )
    recorder = SpanRecorder(trace_id="trace-transport-fallback")
    calls = {"count": 0}

    def handler(request):
        calls["count"] += 1
        payload = json.loads(request.content)
        if "tools" in payload:
            return httpx.Response(
                400,
                request=request,
                json={"error": {"message": "tools unsupported"}},
            )
        assert payload["response_format"]["type"] == "json_object"
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"route":"product_recommendation","slots":{},"confidence":0.8}'
                        }
                    }
                ]
            },
        )

    client = OfficialAPIClient(
        settings=settings,
        span_recorder=recorder,
        transport=httpx.MockTransport(handler),
        circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60),
    )

    result = client.structured_json("system", "user", "route_slot_v1", timeout_s=1)

    assert result["route"] == "product_recommendation"
    assert calls["count"] == 2
    summary = recorder.summary()
    assert summary["llm_calls"] == 1
    assert summary["llm_transport_attempts"] == 2
    assert summary["llm_transport_failed_attempts"] == 1
    assert summary["llm_transport_retry_attempts"] == 0
    transport_spans = [span for span in summary["spans"] if span["kind"] == "llm_transport"]
    assert [span["structured_output_mode"] for span in transport_spans] == ["function_calling", "json_mode"]
    assert [span["success"] for span in transport_spans] == [False, True]


def test_official_structured_json_variant_function_calling_uses_tools_without_fallback():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings)
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "route_plan_v1",
                                        "arguments": (
                                            '{"primary_route":"order_status","candidate_routes":["order_status"],'
                                            '"slots":{"order_id":"T20260726002"},'
                                            '"slots_by_route":{"order_status":{"order_id":"T20260726002"}},'
                                            '"confidence":0.91,"urgency":"normal","mixed_intent":false}'
                                        ),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    client = Client()

    result = client.structured_json_variant("system", "user", "route_plan_v1", provider_mode="function_calling")

    assert result["slots"]["order_id"] == "T20260726002"
    assert len(client.calls) == 1
    assert "tools" in client.calls[0]
    assert client.calls[0]["tool_choice"]["function"]["name"] == "route_plan_v1"


def test_official_structured_json_variant_json_mode_uses_response_format():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings)
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"primary_route":"product_qa","candidate_routes":["product_qa"],'
                                '"slots":{"category":"racket"},"slots_by_route":{"product_qa":{"category":"racket"}},'
                                '"confidence":0.9,"urgency":"normal","mixed_intent":false}'
                            )
                        }
                    }
                ]
            }

    client = Client()

    result = client.structured_json_variant("system", "user", "route_plan_v1", provider_mode="json_mode")

    assert result["slots"]["category"] == "racket"
    assert client.calls[0]["response_format"]["type"] == "json_object"
    assert "tools" not in client.calls[0]


def test_official_structured_json_variant_prompt_json_uses_plain_prompt_payload():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings)
            self.calls = []

        def _post_chat(self, payload, timeout_s):
            self.calls.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"primary_route":"after_sales","candidate_routes":["after_sales"],'
                                '"slots":{"issue_type":"return"},"slots_by_route":{"after_sales":{"issue_type":"return"}},'
                                '"confidence":0.9,"urgency":"normal","mixed_intent":false}'
                            )
                        }
                    }
                ]
            }

    client = Client()

    result = client.structured_json_variant("system", "user", "route_plan_v1", provider_mode="prompt_json")

    assert result["slots"]["issue_type"] == "return"
    assert "tools" not in client.calls[0]
    assert "tool_choice" not in client.calls[0]
    assert "response_format" not in client.calls[0]


def test_official_structured_json_variant_reports_payload_unsupported_without_fallback():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60))
            self.calls = 0

        def _post_chat(self, payload, timeout_s):
            self.calls += 1
            request = httpx.Request("POST", "https://example.test/v1/chat/completions")
            response = httpx.Response(400, request=request, json={"error": {"message": "tools unsupported"}})
            raise httpx.HTTPStatusError("tools unsupported", request=request, response=response)

    client = Client()

    with pytest.raises(LLMClientError, match="llm_payload_unsupported"):
        client.structured_json_variant("system", "user", "route_plan_v1", provider_mode="function_calling")

    assert client.calls == 1


def test_official_structured_json_parses_content_with_provider_prefix():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings)

        def _post_chat(self, payload, timeout_s):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '用户{"primary_route":"product_recommendation",'
                                '"candidate_routes":["product_recommendation"],'
                                '"slots":{"budget":"1000以内","product_type":"网球拍","user_level":"新手"},'
                                '"slots_by_route":{"product_recommendation":{"product_type":"网球拍","user_level":"新手"}},'
                                '"confidence":0.9,"urgency":"normal","mixed_intent":false,'
                                '"handoff_reason":null,"clarification":null}'
                            )
                        }
                    }
                ]
            }

    result = Client().structured_json("system", "user", "route_plan_v1")

    assert result["primary_route"] == "product_recommendation"
    assert result["slots"]["budget"] == "1000以内"
    assert result["slots"]["product_type"] == "网球拍"


def test_official_structured_json_json_mode_fallback_parses_prefixed_content():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    class Client(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings)
            self.calls = 0

        def _post_chat(self, payload, timeout_s):
            self.calls += 1
            if self.calls == 1:
                return {"choices": [{"message": {"content": "不是 JSON"}}]}
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                'We{"primary_route":"order_status","candidate_routes":["order_status"],'
                                '"slots":{"order_id":"T20260726001"},"slots_by_route":{},'
                                '"confidence":0.85,"urgency":"normal","mixed_intent":false,'
                                '"handoff_reason":null,"clarification":null}'
                            )
                        }
                    }
                ]
            }

    result = Client().structured_json("system", "user", "route_plan_v1")

    assert result["primary_route"] == "order_status"
    assert result["slots"]["order_id"] == "T20260726001"


def test_official_client_opens_circuit_after_http_failure_and_short_circuits_next_call():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    calls = {"count": 0}

    def handler(request):
        calls["count"] += 1
        raise httpx.ConnectError("network down", request=request)

    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_s=60)
    client = OfficialAPIClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
        circuit_breaker=breaker,
    )

    with pytest.raises(LLMClientError, match="llm_http_error"):
        client.structured_json("system", "user", "route_slot_v1", timeout_s=1)
    with pytest.raises(LLMClientError, match="llm_circuit_open"):
        client.structured_json("system", "user", "route_slot_v1", timeout_s=1)

    assert calls["count"] == 1


def test_official_client_can_reset_its_own_circuit_breaker():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_s=60)
    client = OfficialAPIClient(settings=settings, circuit_breaker=breaker)

    breaker.record_failure(client.backend_key)
    assert breaker.is_open(client.backend_key)

    client.reset_circuit_breaker()

    assert not breaker.is_open(client.backend_key)


def test_official_client_classifies_timeout_http_json_and_schema_failures():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )

    timeout_client = OfficialAPIClient(
        settings=settings,
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=request))
        ),
        circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60),
    )
    with pytest.raises(LLMClientError, match="llm_timeout"):
        timeout_client.structured_json("system", "user", "route_plan_v1", timeout_s=1)

    http_client = OfficialAPIClient(
        settings=settings,
        transport=httpx.MockTransport(lambda request: httpx.Response(500, request=request, json={"error": "down"})),
        circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60),
    )
    with pytest.raises(LLMClientError, match="llm_http_error"):
        http_client.structured_json("system", "user", "route_plan_v1", timeout_s=1)

    class BadJsonClient(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60))

        def _post_chat(self, payload, timeout_s):
            return {"choices": [{"message": {"content": "不是 JSON"}}]}

    with pytest.raises(LLMClientError, match="llm_json_parse_failed"):
        BadJsonClient().structured_json("system", "user", "route_plan_v1", timeout_s=1)

    class BadSchemaClient(OfficialAPIClient):
        def __init__(self):
            super().__init__(settings=settings, circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60))

        def _post_chat(self, payload, timeout_s):
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "wrong_schema", "arguments": "{}"}},
                            ]
                        }
                    }
                ]
            }

    with pytest.raises(LLMClientError, match="llm_schema_invalid"):
        BadSchemaClient().structured_json("system", "user", "route_plan_v1", timeout_s=1)


def test_official_structured_transport_failure_has_no_schema_validation_outcome():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    recorder = SpanRecorder(trace_id="trace-transport-without-schema")
    client = OfficialAPIClient(
        settings=settings,
        span_recorder=recorder,
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=request))
        ),
        circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60),
    )

    with pytest.raises(LLMClientError, match="llm_timeout"):
        client.structured_json("system", "user", "route_plan_v1", timeout_s=1)

    span = [item for item in recorder.summary()["spans"] if item["kind"] == "llm"][-1]
    assert span["structured_output"] is True
    assert span["schema_validation_observed"] is False
    assert "schema_valid" not in span
    assert span["error_code"] == "llm_timeout"


def test_official_client_retries_transient_overload_before_opening_circuit():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
        llm_retry_attempts=3,
        llm_retry_delay_s=0,
    )
    calls = {"count": 0}

    def handler(request):
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(
                529,
                request=request,
                json={"error": {"message": "Service temporarily overloaded"}},
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "route_slot_v1",
                                        "arguments": '{"route":"general_chat","slots":{},"confidence":0.8}',
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        )

    recorder = SpanRecorder(trace_id="trace-transport-retry")
    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_s=60)
    client = OfficialAPIClient(
        settings=settings,
        span_recorder=recorder,
        transport=httpx.MockTransport(handler),
        circuit_breaker=breaker,
    )

    result = client.structured_json("system", "user", "route_slot_v1", timeout_s=1)

    assert result["route"] == "general_chat"
    assert calls["count"] == 2
    assert not breaker.is_open(client.backend_key)
    summary = recorder.summary()
    assert summary["llm_calls"] == 1
    assert summary["llm_transport_attempts"] == 2
    assert summary["llm_transport_failed_attempts"] == 1
    assert summary["llm_transport_retry_attempts"] == 1


def test_official_text_completion_retries_timeout_with_shared_transport():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
        llm_retry_attempts=2,
        llm_retry_delay_s=0,
    )
    calls = {"count": 0}

    def handler(request):
        calls["count"] += 1
        if calls["count"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"content": "pong"}}]},
        )

    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_s=60)
    client = OfficialAPIClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
        circuit_breaker=breaker,
    )

    assert client.text_completion("system", "Return exactly: pong", timeout_s=1) == "pong"
    assert calls["count"] == 2
    assert not breaker.is_open(client.backend_key)


def test_official_client_classifies_final_transient_status_as_api_overloaded():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
        llm_retry_attempts=1,
        llm_retry_delay_s=0,
    )
    client = OfficialAPIClient(
        settings=settings,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                529,
                request=request,
                json={"error": {"message": "Service temporarily overloaded"}},
            )
        ),
        circuit_breaker=LLMCircuitBreaker(failure_threshold=99, cooldown_s=60),
    )

    with pytest.raises(LLMClientError, match="llm_api_overloaded"):
        client.structured_json("system", "user", "route_slot_v1", timeout_s=1)


def test_llm_circuit_breaker_recovers_after_cooldown():
    now = {"value": 100.0}
    breaker = LLMCircuitBreaker(failure_threshold=1, cooldown_s=10, clock=lambda: now["value"])

    breaker.record_failure("backend-a")
    assert breaker.is_open("backend-a")
    now["value"] = 111.0

    assert not breaker.is_open("backend-a")


def test_make_llm_client_reuses_circuit_breaker_for_same_backend(monkeypatch):
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
        llm_circuit_failure_threshold=1,
        llm_circuit_cooldown_s=60,
    )
    first = make_llm_client(settings)
    second = make_llm_client(settings)

    first.circuit_breaker.record_failure(first.backend_key)

    assert second.circuit_breaker.is_open(second.backend_key)
