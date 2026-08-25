from __future__ import annotations

import json

import pytest

from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import LLMRoutePlanner
from core.config import Settings
from core.llm_client import LLMClientError
from core.llm_client import OfficialAPIClient, _validate_structured_result
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import semantic_route_arbiter_response


class _ResolverLLM:
    def __init__(self, result):
        self.result = result
        self.calls: list[dict] = []

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        self.calls.append({"schema_name": schema_name, "user_prompt": user_prompt})
        return self.result


def _after_sales_plan(issue_type: str = "cancel_order") -> RoutePlan:
    return RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales"],
            "execution_routes": ["after_sales"],
            "intent_units": [
                {
                    "intent_id": "after-sales-1",
                    "route": "after_sales",
                    "source_span": "取消订单 RV2100512",
                    "execution_required": True,
                    "slots": {"issue_type": issue_type, "order_id": "RV2100512"},
                }
            ],
            "slots": {"issue_type": issue_type, "order_id": "RV2100512"},
            "slots_by_route": {"after_sales": {"issue_type": issue_type, "order_id": "RV2100512"}},
            "action": "ask_clarification",
            "risk_flags": [],
            "confidence": 0.86,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )


def _resolver_result(*, canonical_issue_type: str | None = "cancel", source_span: str = "取消订单 RV2100512") -> dict:
    return {
        "canonical_issue_type": canonical_issue_type,
        "raw_issue_description": "用户希望取消已经创建的订单",
        "source_spans": [source_span],
        "basis": "semantic_interpretation",
        "operational_goal": "start_request",
    }


def test_after_sales_resolver_maps_llm_semantic_value_to_contract_code_with_source_proof():
    from agent.workflow.after_sales_semantic_resolver import (
        AFTER_SALES_SEMANTIC_RESOLVER_SCHEMA,
        AfterSalesSemanticResolver,
    )

    llm = _ResolverLLM(_resolver_result())
    plan = AfterSalesSemanticResolver(llm=llm, span_recorder=SpanRecorder("after-sales-resolver")).resolve(
        message="请帮我取消订单 RV2100512。",
        plan=_after_sales_plan(),
    )

    assert llm.calls[0]["schema_name"] == AFTER_SALES_SEMANTIC_RESOLVER_SCHEMA
    assert plan.slots["issue_type"] == "cancel"
    assert plan.slots_by_route["after_sales"]["issue_type"] == "cancel"
    resolution = plan.diagnostics["after_sales_semantic_resolution"]
    assert resolution["raw_issue_type"] == "cancel_order"
    assert resolution["canonical_issue_type"] == "cancel"
    assert resolution["operational_goal"] == "start_request"


def test_after_sales_resolver_payload_does_not_include_route_proposal_issue_type():
    from agent.workflow.after_sales_contract import supported_after_sales_issue_types
    from agent.workflow.after_sales_semantic_resolver import AfterSalesSemanticResolver

    payload = AfterSalesSemanticResolver._payload(
        "订单 RV2100512 想换大半码。",
        _after_sales_plan(issue_type="return"),
    )

    assert set(payload) == {"user_message", "operation_manifest", "route_context"}
    assert "issue_type" not in json.dumps(payload, ensure_ascii=False)
    assert {item["code"] for item in payload["operation_manifest"]} == set(
        supported_after_sales_issue_types()
    )
    assert payload["route_context"] == {"route": "after_sales", "action": "ask_clarification"}


def test_after_sales_resolver_output_overrides_an_incorrect_but_valid_route_proposal_code():
    from agent.workflow.after_sales_semantic_resolver import AfterSalesSemanticResolver

    plan = AfterSalesSemanticResolver(
        llm=_ResolverLLM(
            _resolver_result(
                canonical_issue_type="exchange",
                source_span="订单 RV2100512 想换大半码",
            )
        ),
        span_recorder=SpanRecorder("after-sales-resolver-existing"),
    ).resolve(
        message="订单 RV2100512 想换大半码。",
        plan=_after_sales_plan(issue_type="return"),
    )

    assert plan.slots["issue_type"] == "exchange"
    assert plan.diagnostics["after_sales_semantic_resolution"]["raw_issue_type"] == "return"
    assert plan.diagnostics["after_sales_semantic_resolution"]["canonical_issue_type"] == "exchange"


def test_after_sales_resolver_does_not_reuse_route_proposal_code_when_semantic_result_is_null():
    from agent.workflow.after_sales_semantic_resolver import AfterSalesSemanticResolver

    plan = AfterSalesSemanticResolver(
        llm=_ResolverLLM(
            _resolver_result(
                canonical_issue_type=None,
                source_span="订单 RV2100512 有个情况需要确认",
            )
        ),
        span_recorder=SpanRecorder("after-sales-resolver-null"),
    ).resolve(
        message="订单 RV2100512 有个情况需要确认。",
        plan=_after_sales_plan(issue_type="return"),
    )

    assert "issue_type" not in plan.slots
    assert "issue_type_raw" not in plan.slots
    resolution = plan.diagnostics["after_sales_semantic_resolution"]
    assert resolution["canonical_issue_type"] is None
    assert resolution["raw_issue_description"] == "用户希望取消已经创建的订单"


def test_after_sales_resolver_rejects_unverifiable_source_span_instead_of_falling_back():
    from agent.workflow.after_sales_semantic_resolver import AfterSalesSemanticResolver

    with pytest.raises(LLMClientError, match="llm_schema_invalid"):
        AfterSalesSemanticResolver(
            llm=_ResolverLLM(_resolver_result(source_span="用户已经取消了订单")),
            span_recorder=SpanRecorder("after-sales-resolver-invalid"),
        ).resolve(
            message="请帮我取消订单 RV2100512。",
            plan=_after_sales_plan(),
        )


def test_route_planner_resolves_after_sales_issue_before_domain_execution():
    class _PlannerLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return _after_sales_plan().to_model_output(version=2)
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "after_sales_semantic_resolver_v1":
                return _resolver_result()
            raise AssertionError(f"unexpected schema: {schema_name}")

    plan, fallback = LLMRoutePlanner(
        llm=_PlannerLLM(),
        span_recorder=SpanRecorder("after-sales-resolver-planner"),
    ).plan("请帮我取消订单 RV2100512。")

    assert fallback is None
    assert plan.slots["issue_type"] == "cancel"
    assert plan.diagnostics["after_sales_semantic_resolution"]["canonical_issue_type"] == "cancel"


def test_after_sales_resolver_has_native_function_calling_schema():
    client = OfficialAPIClient(
        settings=Settings(
            llm_backend="official",
            llm_base_url="https://example.test",
            llm_api_key="secret",
            model_server="test-server",
            model_judge="test-judge",
        )
    )

    payload = client.build_structured_payload("system", "user", "after_sales_semantic_resolver_v1")

    assert payload["tool_choice"]["function"]["name"] == "after_sales_semantic_resolver_v1"
    _validate_structured_result(_resolver_result(), "after_sales_semantic_resolver_v1")
