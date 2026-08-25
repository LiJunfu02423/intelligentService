import pytest

from agent.workflow.route_planner import LLMRoutePlanner, heuristic_route_plan
from core.llm_client import LLMClientError, LLMServiceUnavailable
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import (
    after_sales_semantic_resolver_response,
    semantic_route_arbiter_response,
    route_action_verifier_response,
)


class BrokenLLM:
    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
        raise LLMClientError("llm_unavailable")


def test_route_planner_raises_service_unavailable_when_llm_fails():
    recorder = SpanRecorder("trace-route-fallback")
    planner = LLMRoutePlanner(llm=BrokenLLM(), span_recorder=recorder, timeout_s=1.0)

    with pytest.raises(LLMServiceUnavailable) as raised:
        planner.plan("查询订单T20260726001")

    assert raised.value.error_code == "llm_http_error"
    assert planner.last_route_source == "llm_unavailable"
    assert planner.last_route_error_code == "llm_http_error"
    assert any(
        span.get("error_group") == "llm_route_failed"
        and span.get("error_code") == "llm_http_error"
        and span.get("success") is False
        for span in recorder.summary()["spans"]
    )


def test_low_confidence_with_clarification_does_not_call_tools():
    class ClarifyingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "after_sales_semantic_resolver_v1":
                return after_sales_semantic_resolver_response(user_prompt)
            if schema_name == "route_action_verifier_v1":
                return route_action_verifier_response(user_prompt)
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {},
                "slots_by_route": {},
                "confidence": 0.3,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": "请补充预算和水平。",
            }

    planner = LLMRoutePlanner(llm=ClarifyingLLM(), span_recorder=SpanRecorder("trace"), timeout_s=1.0)

    plan, fallback = planner.plan("帮我推荐")

    assert fallback is None
    assert plan.clarification == "请补充预算和水平。"


def test_heuristic_route_plan_detects_recommendation_and_order_mixed_intent():
    plan = heuristic_route_plan("推荐一款1000以内的新手球拍，顺便帮我查订单T20260726001")

    assert plan.mixed_intent is True
    assert plan.primary_route == "order_status"
    assert plan.candidate_routes == ["order_status", "product_recommendation"]
    assert plan.slots_by_route["order_status"]["order_id"] == "T20260726001"
    assert plan.slots_by_route["product_recommendation"]["budget"] == "1000"


def test_route_planner_does_not_recover_business_slots_from_keyword_signal():
    class EmptySlotLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "after_sales_semantic_resolver_v1":
                return after_sales_semantic_resolver_response(user_prompt)
            if schema_name == "route_action_verifier_v1":
                return route_action_verifier_response(user_prompt)
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {},
                "slots_by_route": {"product_recommendation": {}},
                "confidence": 0.86,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    planner = LLMRoutePlanner(llm=EmptySlotLLM(), span_recorder=SpanRecorder("trace"), timeout_s=1.0)

    plan, fallback = planner.plan("我是新手，预算1000元以内，推荐一支网球拍")

    assert fallback is None
    assert planner.last_route_source == "semantic_route_arbiter_v1"
    assert plan.slots == {}
    assert "budget" not in plan.slots
    assert "skill_level" not in plan.slots
    assert "category" not in plan.slots


def test_route_planner_does_not_add_keyword_risk_to_llm_after_sales_plan():
    class UnderEscalatingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "after_sales_semantic_resolver_v1":
                return after_sales_semantic_resolver_response(user_prompt)
            if schema_name == "route_action_verifier_v1":
                return route_action_verifier_response(user_prompt)
            return {
                "primary_route": "after_sales",
                "candidate_routes": ["after_sales"],
                "slots": {},
                "slots_by_route": {"after_sales": {}},
                "confidence": 0.9,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    planner = LLMRoutePlanner(llm=UnderEscalatingLLM(), span_recorder=SpanRecorder("trace"), timeout_s=1.0)

    plan, fallback = planner.plan("请你直接批准我的退款")

    assert fallback is None
    assert planner.last_route_source == "semantic_route_arbiter_v1"
    assert plan.primary_route == "after_sales"
    assert plan.execution_routes == ["after_sales"]
    assert plan.action == "answer_with_evidence"
    assert plan.risk_flags == []
    assert plan.diagnostics["after_sales_domain_handoff"] is False
    assert plan.handoff_reason is None


def test_route_planner_does_not_replace_llm_business_route_with_keyword_signal():
    class WrongRouteLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "route_action_verifier_v1":
                return route_action_verifier_response(user_prompt)
            return {
                "primary_route": "product_qa",
                "candidate_routes": ["product_qa"],
                "slots": {},
                "slots_by_route": {},
                "confidence": 0.92,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    planner = LLMRoutePlanner(llm=WrongRouteLLM(), span_recorder=SpanRecorder("trace"), timeout_s=1.0)

    plan, fallback = planner.plan("我想了解退货政策")

    assert fallback is None
    assert planner.last_route_source == "semantic_route_arbiter_v1"
    assert plan.primary_route == "product_qa"
    assert plan.slots == {}
    assert "issue_type" not in plan.slots


def test_route_planner_does_not_add_heuristic_mixed_routes_to_successful_llm_plan():
    class SingleRouteLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "route_action_verifier_v1":
                return route_action_verifier_response(user_prompt)
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "racket"},
                "slots_by_route": {"product_recommendation": {"category": "racket"}},
                "confidence": 0.82,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    planner = LLMRoutePlanner(llm=SingleRouteLLM(), span_recorder=SpanRecorder("trace"), timeout_s=1.0)

    plan, fallback = planner.plan("推荐一款1000以内的新手球拍，顺便帮我查订单T20260726001")

    assert fallback is None
    assert planner.last_route_source == "semantic_route_arbiter_v1"
    assert plan.primary_route == "product_recommendation"
    assert plan.candidate_routes == ["product_recommendation"]
    assert plan.slots == {"category": "racket"}
    assert "order_status" not in plan.candidate_routes


def test_route_planner_raises_service_unavailable_when_circuit_is_open():
    class OpenCircuitLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            raise LLMClientError("llm_circuit_open")

    recorder = SpanRecorder("trace-route-circuit")
    planner = LLMRoutePlanner(llm=OpenCircuitLLM(), span_recorder=recorder, timeout_s=1.0)

    with pytest.raises(LLMServiceUnavailable) as raised:
        planner.plan("查询订单T20260726001")

    assert raised.value.error_code == "llm_circuit_open"
    assert planner.last_route_source == "llm_unavailable"
    assert planner.last_route_error_code == "llm_circuit_open"


def test_route_planner_classifies_timeout_and_schema_errors():
    class TimeoutLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            raise LLMClientError("llm_timeout")

    timeout_recorder = SpanRecorder("trace-route-timeout")
    timeout_planner = LLMRoutePlanner(llm=TimeoutLLM(), span_recorder=timeout_recorder, timeout_s=1.0)

    with pytest.raises(LLMServiceUnavailable):
        timeout_planner.plan("查询订单T20260726001")

    assert timeout_planner.last_route_error_code == "llm_timeout"
    timeout_fallback_spans = [
        span
        for span in timeout_recorder.summary()["spans"]
        if span["name"] == "route_fallback"
    ]
    assert timeout_fallback_spans[0]["error_code"] == "llm_timeout"

    class InvalidSchemaLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            return {"primary_route": "unknown"}

    schema_recorder = SpanRecorder("trace-route-schema")
    schema_planner = LLMRoutePlanner(llm=InvalidSchemaLLM(), span_recorder=schema_recorder, timeout_s=1.0)

    with pytest.raises(LLMServiceUnavailable):
        schema_planner.plan("查询订单T20260726001")

    assert schema_planner.last_route_error_code == "llm_schema_invalid"
    schema_fallback_spans = [
        span
        for span in schema_recorder.summary()["spans"]
        if span["name"] == "route_fallback"
    ]
    assert schema_fallback_spans[0]["error_code"] == "llm_schema_invalid"


def test_route_planner_injects_dynamic_sop_context_into_system_prompt():
    class SpyLLM:
        def __init__(self):
            self.system_prompts = {}

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            self.system_prompts[schema_name] = system_prompt
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "after_sales_semantic_resolver_v1":
                return after_sales_semantic_resolver_response(user_prompt)
            if schema_name == "route_action_verifier_v1":
                return route_action_verifier_response(user_prompt)
            return {
                "primary_route": "after_sales",
                "candidate_routes": ["after_sales"],
                "slots": {"issue_type": "refund"},
                "slots_by_route": {"after_sales": {"issue_type": "refund"}},
                "confidence": 0.9,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    llm = SpyLLM()
    planner = LLMRoutePlanner(
        llm=llm,
        span_recorder=SpanRecorder("trace-sop"),
        timeout_s=1.0,
        sop_context="不要承诺退款或退货审核通过。",
    )

    planner.plan("我要退款")

    route_prompt = llm.system_prompts["route_plan_v2"]
    assert "动态 SOP" in route_prompt
    assert "不要承诺退款" in route_prompt
