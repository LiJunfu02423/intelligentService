import ast
import inspect
import json

import pytest

from agent.workflow import route_slot_verifier
from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_slot_verifier import RouteSlotVerifier, SLOT_VERIFIER_SCHEMA
from core.llm_client import BUSINESS_SLOT_CONTRACTS, FakeLLMClient, LLMClientError
from monitor.span_recorder import SpanRecorder


class ScriptedVerifierLLM:
    def __init__(self, payload=None, error=None):
        self.payload = {"slot_completions": []} if payload is None else payload
        self.error = error
        self.calls = []

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_name": schema_name,
                "timeout_s": timeout_s,
            }
        )
        if self.error is not None:
            raise self.error
        return self.payload


def _completion(target_route, slot_name, value, source_span, basis="verbatim"):
    return {
        "target_route": target_route,
        "slot_name": slot_name,
        "value": value,
        "source_span": source_span,
        "basis": basis,
    }


def _plan(*, primary_slots=None, qa_slots=None, action="answer_with_evidence"):
    primary_slots = {
        "category": "racket",
        "brand": "Head",
        "budget": "1600",
        "budget_currency": "CNY",
        **(primary_slots or {}),
    }
    qa_slots = dict(qa_slots or {})
    return RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "product_qa"],
            "execution_routes": ["product_recommendation"],
            "intent_units": [
                {
                    "intent_id": "recommendation-1",
                    "route": "product_recommendation",
                    "source_span": "想找一支Head网球拍",
                    "execution_required": True,
                    "slots": dict(primary_slots),
                }
            ],
            "slots": primary_slots,
            "slots_by_route": {
                "product_recommendation": dict(primary_slots),
                "product_qa": qa_slots,
            },
            "confidence": 0.87,
            "urgency": "normal",
            "mixed_intent": False,
            "action": action,
            "risk_flags": [],
            "route_reason": "llm",
            "diagnostics": {"preserved": {"nested": True}},
        }
    )


def _without_verifier_diagnostics(plan):
    payload = plan.to_dict()
    diagnostics = payload.pop("diagnostics")
    return payload, diagnostics


def test_v2_completes_two_candidate_routes_and_mirrors_only_primary_slot():
    message = "我打了两年球，想了解 Head Speed MP 网球拍。"
    llm = ScriptedVerifierLLM(
        {
            "slot_completions": [
                _completion(
                    "product_recommendation",
                    "skill_level",
                    "intermediate",
                    "打了两年球",
                    "semantic_interpretation",
                ),
                _completion(
                    "product_qa",
                    "product_reference",
                    "Head Speed MP",
                    "Head Speed MP 网球拍",
                ),
            ]
        }
    )
    original = _plan()

    verified = RouteSlotVerifier(llm, SpanRecorder("verifier-v2-two-routes"), timeout_s=3).verify(
        message, original
    )

    assert SLOT_VERIFIER_SCHEMA == "route_slot_verifier_v2"
    assert verified.slots["skill_level"] == "intermediate"
    assert verified.slots_by_route["product_recommendation"]["skill_level"] == "intermediate"
    assert verified.slots_by_route["product_qa"]["product_reference"] == "Head Speed MP"
    assert "product_reference" not in verified.slots
    assert verified.diagnostics["route_slot_provenance"] == {
        "product_recommendation": {"skill_level": "llm_slot_verifier_v2"},
        "product_qa": {"product_reference": "llm_slot_verifier_v2"},
    }
    assert verified.diagnostics["slot_verifier_called"] is True
    assert verified.diagnostics["slot_verifier_allowed_routes"] == [
        "product_recommendation",
        "product_qa",
    ]
    assert verified.diagnostics["slot_verifier_completed_slots"] == [
        "product_recommendation:skill_level",
        "product_qa:product_reference",
    ]
    assert verified.diagnostics["slot_verifier_rejected_slots"] == []
    assert verified.diagnostics["slot_verifier_empty_result"] is False
    assert llm.calls[0]["schema_name"] == "route_slot_verifier_v2"
    assert llm.calls[0]["timeout_s"] == 3


def test_v2_calls_llm_once_even_when_all_standard_slots_are_nonempty():
    values = {
        "category": "racket",
        "brand": "Head",
        "budget": "1600",
        "budget_currency": "CNY",
        "skill_level": "advanced",
        "order_id": "T20260816001",
        "product_reference": "Head Speed MP",
        "delivery_postcode": "200030",
        "stringing_requirement": "需要穿线",
        "issue_type": "refund",
        "issue_type_raw": "退款",
        "replacement_size": "42",
        "item_condition": "unused",
        "new_address": "上海市徐汇区",
        "billing_name": "王小明",
        "email": "user@example.com",
        "issue_description": "拍框破损",
    }
    llm = ScriptedVerifierLLM()
    original = _plan(primary_slots=values, qa_slots=values, action="handoff")

    verified = RouteSlotVerifier(llm, SpanRecorder("verifier-v2-always-called")).verify("测试", original)

    assert len(llm.calls) == 1
    assert verified.to_dict() == {
        **original.to_dict(),
        "diagnostics": {
            **original.diagnostics,
            "slot_verifier_called": True,
            "slot_verifier_allowed_routes": ["product_recommendation", "product_qa"],
            "slot_verifier_completed_slots": [],
            "slot_verifier_rejected_slots": [],
            "slot_verifier_empty_result": True,
        },
    }


def test_v2_payload_exposes_only_empty_slot_capabilities():
    original = _plan(
        primary_slots={"skill_level": "advanced"},
        qa_slots={"product_reference": "Head Speed MP"},
    )
    llm = ScriptedVerifierLLM()

    RouteSlotVerifier(llm, SpanRecorder("verifier-v2-empty-capabilities")).verify(
        "我打了两年球，想了解 Head Speed MP 网球拍。", original
    )

    payload = json.loads(llm.calls[0]["user_prompt"])
    allowed = {
        (item["target_route"], item["slot_name"])
        for item in payload["empty_slot_capabilities"]
    }
    assert ("product_recommendation", "skill_level") not in allowed
    assert ("product_qa", "product_reference") not in allowed
    assert ("product_recommendation", "issue_type") in allowed


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"slot_completions": [], "extra": True},
        {"slot_completions": {}},
        {"slot_completions": ["not-an-object"]},
        {"slot_completions": [{"target_route": "product_recommendation"}]},
        {
            "slot_completions": [
                _completion("unknown_route", "skill_level", "intermediate", "打了两年球", "semantic_interpretation")
            ]
        },
        {
            "slot_completions": [
                _completion("product_recommendation", "unknown_slot", "x", "x"),
            ]
        },
        {
            "slot_completions": [
                _completion("product_recommendation", "brand", "Head", "Head"),
            ]
        },
        {
            "slot_completions": [
                _completion("product_recommendation", "skill_level", "advanced", "打了两年球", "semantic_interpretation"),
                _completion("product_recommendation", "skill_level", "beginner", "新手", "semantic_interpretation"),
            ]
        },
        {
            "slot_completions": [
                _completion("product_recommendation", "skill_level", "expert", "专家", "semantic_interpretation")
            ]
        },
        {
            "slot_completions": [
                _completion("product_recommendation", "budget", [], "1600", "verbatim")
            ]
        },
        {
            "slot_completions": [
                {
                    "target_route": "product_recommendation",
                    "slot_name": "skill_level",
                    "value": "intermediate",
                    "source_span": "打了两年球",
                }
            ]
        },
        {
            "slot_completions": [
                _completion("product_recommendation", "skill_level", "intermediate", "打了两年球", "unsupported_basis")
            ]
        },
    ],
    ids=[
        "top-level-not-object",
        "top-level-extra-property",
        "slot-completions-not-array",
        "completion-not-object",
        "completion-missing-required-fields",
        "unknown-target-route",
        "unknown-slot",
        "nonempty-write",
        "duplicate-target-slot-pair",
        "invalid-enum",
        "invalid-type",
        "missing-basis",
        "invalid-basis",
    ],
)
def test_v2_invalid_completion_contracts_raise_schema_error(payload):
    with pytest.raises(LLMClientError, match="^llm_schema_invalid$"):
        RouteSlotVerifier(ScriptedVerifierLLM(payload), SpanRecorder("verifier-v2-invalid")).verify(
            "我打了两年球，预算1600元，Head 网球拍", _plan()
        )


def test_v2_rejects_unprovable_span_without_failing_the_valid_response():
    original = _plan()
    llm = ScriptedVerifierLLM(
        {
            "slot_completions": [
                _completion(
                    "product_recommendation",
                    "skill_level",
                    "intermediate",
                    "职业选手",
                    "semantic_interpretation",
                )
            ]
        }
    )

    verified = RouteSlotVerifier(llm, SpanRecorder("verifier-v2-rejected-span")).verify(
        "我打了两年球", original
    )

    before, _ = _without_verifier_diagnostics(original)
    after, diagnostics = _without_verifier_diagnostics(verified)
    assert after == before
    assert diagnostics["slot_verifier_completed_slots"] == []
    assert diagnostics["slot_verifier_rejected_slots"] == ["product_recommendation:skill_level"]
    assert diagnostics["slot_verifier_empty_result"] is False


def test_v2_rejects_verbatim_value_not_present_in_its_source_span():
    llm = ScriptedVerifierLLM(
        {
            "slot_completions": [
                _completion("product_recommendation", "brand", "Head", "网球拍")
            ]
        }
    )
    original = _plan(primary_slots={"brand": ""})

    verified = RouteSlotVerifier(llm, SpanRecorder("verifier-v2-verbatim-proof")).verify(
        "我想买一支网球拍", original
    )

    assert verified.slots["brand"] == ""
    assert verified.diagnostics["slot_verifier_rejected_slots"] == ["product_recommendation:brand"]


def test_v2_payload_only_contains_message_and_immutable_llm_route_plan():
    original = _plan()
    llm = ScriptedVerifierLLM()

    RouteSlotVerifier(llm, SpanRecorder("verifier-v2-payload")).verify("打了两年球", original)

    payload = json.loads(llm.calls[0]["user_prompt"])
    assert set(payload) == {"user_message", "immutable_route_plan", "empty_slot_capabilities"}
    assert payload["user_message"] == "打了两年球"
    assert payload["immutable_route_plan"] == original.to_model_output(version=2)
    assert "diagnostics" not in payload["immutable_route_plan"]
    encoded = llm.calls[0]["user_prompt"].lower()
    for forbidden in ("memory", "retrieval", "keyword", "embedding", "catalog", "rag", "profile"):
        assert forbidden not in encoded


def test_v2_payload_is_deep_copied_and_module_has_no_prohibited_signal_imports():
    original = _plan()
    verifier = RouteSlotVerifier(ScriptedVerifierLLM(), SpanRecorder("verifier-v2-payload-copy"))
    payload = verifier._payload("打了两年球", original)

    payload["immutable_route_plan"]["slots"]["category"] = "altered"
    assert original.slots["category"] == "racket"

    module_source = inspect.getsource(route_slot_verifier)
    imports = []
    for node in ast.walk(ast.parse(module_source)):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    for forbidden in ("routing", "keyword", "embedding", "retrieval", "memory", "catalog"):
        assert not any(forbidden in module_name.lower() for module_name in imports)


def test_v2_preserves_every_non_slot_route_plan_field_and_records_v2_span():
    original = _plan()
    recorder = SpanRecorder("verifier-v2-preservation")
    llm = ScriptedVerifierLLM(
        {
            "slot_completions": [
                _completion(
                    "product_recommendation",
                    "skill_level",
                    "intermediate",
                    "打了两年球",
                    "semantic_interpretation",
                )
            ]
        }
    )

    verified = RouteSlotVerifier(llm, recorder).verify("我打了两年球", original)

    assert verified.primary_route == original.primary_route
    assert verified.candidate_routes == original.candidate_routes
    assert verified.execution_routes == original.execution_routes
    assert verified.intent_units == original.intent_units
    assert verified.confidence == original.confidence
    assert verified.urgency == original.urgency
    assert verified.mixed_intent is original.mixed_intent
    assert verified.action == original.action
    assert verified.risk_flags == original.risk_flags
    assert verified.policy_reason == original.policy_reason
    assert verified.route_reason == original.route_reason
    assert recorder.summary()["spans"] == [
        {
            "name": "route_slot_verifier",
            "kind": "workflow",
            "latency_ms": pytest.approx(recorder.summary()["spans"][0]["latency_ms"]),
            "success": True,
            "schema_name": "route_slot_verifier_v2",
        }
    ]


def test_v2_records_failed_workflow_span_when_llm_call_fails():
    recorder = SpanRecorder("verifier-v2-failure")
    with pytest.raises(LLMClientError, match="^llm_timeout$"):
        RouteSlotVerifier(
            ScriptedVerifierLLM(error=LLMClientError("llm_timeout")), recorder
        ).verify("打了两年球", _plan())

    span = recorder.summary()["spans"]
    assert len(span) == 1
    assert span[0]["success"] is False
    assert span[0]["schema_name"] == "route_slot_verifier_v2"


def test_v2_contract_lists_required_business_slots_but_excludes_locale():
    required_slots = {
        "category",
        "brand",
        "budget",
        "budget_currency",
        "skill_level",
        "order_id",
        "product_reference",
            "delivery_postcode",
            "stringing_requirement",
            "issue_type",
            "replacement_size",
        "item_condition",
        "new_address",
        "billing_name",
        "email",
        "issue_description",
    }
    assert required_slots <= set(BUSINESS_SLOT_CONTRACTS)
    assert "issue_type_raw" not in BUSINESS_SLOT_CONTRACTS
    assert "locale" not in BUSINESS_SLOT_CONTRACTS


def test_v2_fake_client_returns_empty_array_without_keyword_inference():
    result = FakeLLMClient().structured_json("", "我是新手，打了两年球", "route_slot_verifier_v2")

    assert result == {"slot_completions": []}
