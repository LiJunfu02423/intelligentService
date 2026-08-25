from __future__ import annotations

import json

import pytest

from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import LLMRoutePlanner
from core.config import Settings
from core.llm_client import LLMClientError, OfficialAPIClient, _validate_structured_result
from monitor.span_recorder import SpanRecorder


def _proposal(route: str = "order_status") -> RoutePlan:
    return RoutePlan.from_dict(
        {
            "primary_route": route,
            "candidate_routes": [route, "product_qa"],
            "execution_routes": [route],
            "intent_units": [
                {
                    "intent_id": "proposal-1",
                    "route": route,
                    "source_span": "Gamma Shockbuster",
                    "execution_required": True,
                    "slots": {"product_reference": "Gamma Shockbuster"},
                }
            ],
            "slots": {"product_reference": "Gamma Shockbuster"},
            "slots_by_route": {
                route: {"product_reference": "Gamma Shockbuster"},
                "product_qa": {"category": "racket"},
            },
            "confidence": 0.61,
            "urgency": "normal",
            "mixed_intent": False,
            "action": "ask_clarification",
            "risk_flags": [],
        }
    )


class _ArbiterLLM:
    def __init__(self, result):
        self.result = result
        self.calls: list[dict] = []

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_name": schema_name,
                "timeout_s": timeout_s,
            }
        )
        return self.result


def _semantic_review(*, route: str, source_span: str) -> dict:
    return {
        "semantic_frame": {
            "customer_stage": "pre_purchase",
            "subject": {"kind": "product", "source_spans": ["Gamma Shockbuster"]},
            "requested_capability": "确认下单前的库存和同城配送资格",
            "reason": "用户明确说明尚未下单，只询问商品能否今天送达。",
        },
        "primary_route": route,
        "candidate_routes": [route],
        "execution_routes": [route],
        "intent_units": [
            {
                "source_span": source_span,
                "route": route,
                "execution_required": True,
            }
        ],
        "confidence": 0.94,
        "reason": "按购买阶段和请求能力确定最终业务域。",
    }


def test_semantic_arbiter_uses_llm_as_final_route_authority_and_preserves_proposal_slots():
    from agent.workflow.semantic_route_arbiter import (
        SEMANTIC_ROUTE_ARBITER_SCHEMA,
        SemanticRouteArbiter,
    )

    message = "我还没有下单，Gamma Shockbuster 有货的话寄到 94107 今天能到吗？"
    llm = _ArbiterLLM(
        _semantic_review(route="product_qa", source_span="Gamma Shockbuster 有货的话寄到 94107 今天能到吗？")
    )
    recorder = SpanRecorder("semantic-arbiter")
    result = SemanticRouteArbiter(llm=llm, span_recorder=recorder).arbitrate(
        message=message,
        proposal=_proposal(),
        keyword_signal={"matched_spans": ["有货", "94107", "今天能到"]},
        exemplar_hits=[{"case_id": "router_curated_v1_product_qa", "route": "product_qa", "score": 0.81}],
        memory_summary="用户正在选购网球拍。",
    )

    assert llm.calls[0]["schema_name"] == SEMANTIC_ROUTE_ARBITER_SCHEMA
    assert result.primary_route == "product_qa"
    assert result.execution_routes == ["product_qa"]
    assert result.slots == {"category": "racket"}
    assert result.slots_by_route["product_qa"] == {"category": "racket"}
    assert result.action == "ask_clarification"
    assert result.diagnostics["route_source"] == "semantic_route_arbiter_v1"
    assert result.diagnostics["semantic_route_arbiter"]["proposal_route"] == "order_status"
    assert result.diagnostics["semantic_route_arbiter"]["keyword_signal"]["matched_spans"] == [
        "有货",
        "94107",
        "今天能到",
    ]
    assert recorder.summary()["spans"][0]["schema_name"] == SEMANTIC_ROUTE_ARBITER_SCHEMA


def test_semantic_arbiter_rejects_intent_spans_not_present_in_current_message():
    from agent.workflow.semantic_route_arbiter import SemanticRouteArbiter

    llm = _ArbiterLLM(_semantic_review(route="product_qa", source_span="用户已经购买 Gamma Shockbuster"))

    with pytest.raises(LLMClientError, match="llm_schema_invalid"):
        SemanticRouteArbiter(llm=llm, span_recorder=SpanRecorder("semantic-arbiter-invalid")).arbitrate(
            message="我还没有下单，Gamma Shockbuster 有货吗？",
            proposal=_proposal(),
            keyword_signal={"matched_spans": ["有货"]},
            exemplar_hits=[],
            memory_summary=None,
        )


def test_semantic_arbiter_retries_once_after_local_semantic_contract_rejection():
    from agent.workflow.semantic_route_arbiter import SemanticRouteArbiter

    message = "我还没有下单，Gamma Shockbuster 有货吗？"
    invalid = _semantic_review(route="product_qa", source_span="用户已经购买 Gamma Shockbuster")
    valid = _semantic_review(route="product_qa", source_span="Gamma Shockbuster 有货吗？")

    class RetryArbiterLLM:
        def __init__(self):
            self.results = [invalid, valid]
            self.payloads: list[dict] = []

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "semantic_route_arbiter_v1"
            self.payloads.append(json.loads(user_prompt))
            return self.results.pop(0)

    llm = RetryArbiterLLM()
    plan = SemanticRouteArbiter(llm=llm, span_recorder=SpanRecorder("semantic-arbiter-retry")).arbitrate(
        message=message,
        proposal=_proposal(),
        keyword_signal={"matched_spans": ["有货"]},
        exemplar_hits=[],
        memory_summary=None,
    )

    assert plan.primary_route == "product_qa"
    assert len(llm.payloads) == 2
    assert llm.payloads[1]["semantic_contract_retry"] == {
        "attempt": 1,
        "failure_code": "semantic_route_arbiter_source_span_invalid",
        "instruction": "上一份输出已通过原生 JSON Schema，但未满足本地语义证明合同。请重新生成完整 semantic_route_arbiter_v1 对象，不要输出解释或额外字段。",
    }


def test_semantic_arbiter_does_not_accept_keyword_or_embedding_as_a_business_fallback():
    from agent.workflow.semantic_route_arbiter import SemanticRouteArbiter

    invalid_result = _semantic_review(route="unknown_route", source_span="Gamma Shockbuster 有货吗？")
    with pytest.raises(LLMClientError, match="llm_schema_invalid"):
        SemanticRouteArbiter(llm=_ArbiterLLM(invalid_result), span_recorder=SpanRecorder("semantic-arbiter-503")).arbitrate(
            message="Gamma Shockbuster 有货吗？",
            proposal=_proposal(),
            keyword_signal={"matched_spans": ["有货"]},
            exemplar_hits=[{"case_id": "router_curated_v1_product_qa", "route": "product_qa", "score": 0.99}],
            memory_summary=None,
        )


def test_route_planner_uses_semantic_arbiter_to_correct_pre_purchase_fulfillment_route():
    class _WorkflowLLM:
        def __init__(self):
            self.schema_names: list[str] = []

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.schema_names.append(schema_name)
            if schema_name == "route_plan_v2":
                return _proposal().to_model_output(version=2)
            if schema_name == "semantic_route_arbiter_v1":
                return _semantic_review(
                    route="product_qa",
                    source_span="Gamma Shockbuster 有货的话寄到 94107 今天能到吗？",
                )
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            raise AssertionError(f"unexpected schema: {schema_name}")

    llm = _WorkflowLLM()
    plan, fallback = LLMRoutePlanner(
        llm=llm,
        span_recorder=SpanRecorder("semantic-arbiter-workflow"),
    ).plan("我还没有下单，Gamma Shockbuster 有货的话寄到 94107 今天能到吗？")

    assert fallback is None
    assert plan.primary_route == "product_qa"
    assert plan.action == "ask_clarification"
    assert plan.diagnostics["semantic_route_arbiter"]["proposal_route"] == "order_status"
    assert llm.schema_names[:3] == [
        "route_plan_v2",
        "semantic_route_arbiter_v1",
        "route_slot_verifier_v2",
    ]


def test_semantic_arbiter_has_native_function_calling_schema():
    client = OfficialAPIClient(
        settings=Settings(
            llm_backend="official",
            llm_base_url="https://example.test",
            llm_api_key="secret",
            model_server="test-server",
            model_judge="test-judge",
        )
    )

    payload = client.build_structured_payload("system", "user", "semantic_route_arbiter_v1")
    schema = payload["tools"][0]["function"]["parameters"]

    assert payload["tool_choice"]["function"]["name"] == "semantic_route_arbiter_v1"
    assert set(schema["required"]) == {
        "semantic_frame",
        "primary_route",
        "candidate_routes",
        "execution_routes",
        "intent_units",
        "confidence",
        "reason",
    }
    _validate_structured_result(
        _semantic_review(route="product_qa", source_span="Gamma Shockbuster 有货吗？"),
        "semantic_route_arbiter_v1",
    )
