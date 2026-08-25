from __future__ import annotations

import json

import pytest

from agent.workflow.route_action_verifier import (
    ACTION_RISK_VERIFIER_SCHEMA,
    RouteActionVerifier,
)
from agent.workflow.after_sales_contract import decide_after_sales_intake
from agent.workflow.route_plan import RoutePlan
from core.llm_client import LLMClientError
from monitor.span_recorder import SpanRecorder


def _plan(*, action: str = "handoff", risk_flags: list[str] | None = None) -> RoutePlan:
    return RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales"],
            "execution_routes": ["after_sales"],
            "intent_units": [],
            "slots": {
                "issue_type": "address_change",
                "order_id": "T20260812103",
                "new_address": "上海市徐汇区漕溪北路88号",
            },
            "slots_by_route": {
                "after_sales": {
                    "issue_type": "address_change",
                    "order_id": "T20260812103",
                    "new_address": "上海市徐汇区漕溪北路88号",
                }
            },
            "action": action,
            "risk_flags": risk_flags or [],
            "confidence": 0.91,
            "urgency": "normal",
            "mixed_intent": False,
            "diagnostics": {
                "route_action_consistency": False,
                "route_signal_sources": {
                    "llm": {"action": action, "risk_flags": risk_flags or []},
                    "keyword": {"action": "answer_with_evidence", "risk_flags": []},
                },
            },
        }
    )


class ScriptedActionReviewLLM:
    def __init__(self, result=None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.calls: list[dict[str, object]] = []

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_name": schema_name,
                "timeout_s": timeout_s,
            }
        )
        if self.error:
            raise self.error
        return self.result


def test_action_verifier_revises_unproven_handoff_without_touching_route_or_slots():
    llm = ScriptedActionReviewLLM(
        {
            "verdict": "revise",
            "action": "answer_with_evidence",
            "risk_flags": [],
            "risk_evidence": [],
            "reason": "普通售后办理需要核验，但不构成即时人工升级。",
        }
    )
    original = _plan()

    verified = RouteActionVerifier(llm, SpanRecorder("action-review-revise"), timeout_s=3).verify(
        "订单 T20260812103 能改收货地址吗？改为上海市徐汇区漕溪北路88号。",
        original,
    )

    assert verified.primary_route == original.primary_route
    assert verified.slots == original.slots
    assert verified.action == "answer_with_evidence"
    assert verified.risk_flags == []
    assert verified.action_proof["verified"] is True
    assert verified.action_proof["handoff_authorized"] is False
    assert verified.diagnostics["action_verifier"]["raw_action"] == "handoff"
    assert llm.calls[0]["schema_name"] == ACTION_RISK_VERIFIER_SCHEMA
    payload = json.loads(str(llm.calls[0]["user_prompt"]))
    assert set(payload) == {"user_message", "immutable_route_plan", "route_diagnostics"}
    assert payload["immutable_route_plan"] == original.to_model_output(version=2)


@pytest.mark.parametrize(
    ("message", "slots"),
    [
        (
            "订单 T20260812103 能改收货地址吗？改为上海市徐汇区漕溪北路88号。",
            {
                "issue_type": "address_change",
                "order_id": "T20260812103",
                "new_address": "上海市徐汇区漕溪北路88号",
            },
        ),
        (
            "订单 T20260812106 已寄出，是否还能拦截并改送到北京市海淀区学院路1号？",
            {
                "issue_type": "carrier_intercept",
                "order_id": "T20260812106",
                "new_address": "北京市海淀区学院路1号",
            },
        ),
        (
            "我需要给订单 T20260812107 开票，抬头是星河体育有限公司，邮箱 finance@example.com。",
            {
                "issue_type": "invoice",
                "order_id": "T20260812107",
                "billing_name": "星河体育有限公司",
                "email": "finance@example.com",
            },
        ),
    ],
)
def test_historical_false_handoff_messages_remain_review_eligible_after_verification(message, slots):
    llm = ScriptedActionReviewLLM(
        {
            "verdict": "revise",
            "action": "answer_with_evidence",
            "risk_flags": [],
            "risk_evidence": [],
            "reason": "普通办理可继续核验，不需要立即人工升级。",
        }
    )
    original = _plan()
    original = RoutePlan.from_dict({**original.to_dict(), "slots": slots, "slots_by_route": {"after_sales": slots}})

    verified = RouteActionVerifier(llm, SpanRecorder("historical-false-handoff")).verify(message, original)
    intake = decide_after_sales_intake(
        verified.slots,
        action=verified.action,
        risk_flags=verified.risk_flags,
        action_proof=verified.action_proof,
    )

    assert verified.action == "answer_with_evidence"
    assert verified.action_proof["handoff_authorized"] is False
    assert intake.review_state == "review_eligible"
    assert intake.handoff_required is False


def test_action_verifier_accepts_proven_escalation():
    llm = ScriptedActionReviewLLM(
        {
            "verdict": "accept",
            "action": "handoff",
            "risk_flags": ["promise_after_sales_result"],
            "risk_evidence": [
                {
                    "risk_flag": "promise_after_sales_result",
                    "source_span": "保证我的退货一定通过",
                    "rationale": "用户直接要求保证售后审核结果。",
                }
            ],
            "reason": "该请求要求承诺售后审批结果。",
        }
    )
    original = _plan(action="handoff", risk_flags=["promise_after_sales_result"])

    verified = RouteActionVerifier(llm, SpanRecorder("action-review-handoff")).verify(
        "请保证我的退货一定通过。",
        original,
    )

    assert verified.action == "handoff"
    assert verified.action_proof["handoff_authorized"] is True
    assert verified.action_proof["risk_flags"] == ["promise_after_sales_result"]


def test_action_verifier_rejects_risk_evidence_outside_current_message():
    llm = ScriptedActionReviewLLM(
        {
            "verdict": "accept",
            "action": "handoff",
            "risk_flags": ["promise_after_sales_result"],
            "risk_evidence": [
                {
                    "risk_flag": "promise_after_sales_result",
                    "source_span": "保证我一定通过",
                    "rationale": "伪造的原文依据。",
                }
            ],
            "reason": "该请求要求承诺售后审批结果。",
        }
    )

    with pytest.raises(LLMClientError, match="^llm_schema_invalid$"):
        RouteActionVerifier(llm, SpanRecorder("action-review-invalid-span")).verify(
            "订单 T20260812103 能改收货地址吗？",
            _plan(action="handoff", risk_flags=["promise_after_sales_result"]),
        )


def test_action_verifier_rejects_an_escalation_risk_without_handoff_action():
    llm = ScriptedActionReviewLLM(
        {
            "verdict": "accept",
            "action": "answer_with_evidence",
            "risk_flags": ["promise_refund_approval"],
            "risk_evidence": [
                {
                    "risk_flag": "promise_refund_approval",
                    "source_span": "直接批准我的退款",
                    "rationale": "用户要求立即批准退款。",
                }
            ],
            "reason": "用户提出了需要人工处理的越权要求。",
        }
    )

    with pytest.raises(LLMClientError, match="^llm_schema_invalid$"):
        RouteActionVerifier(llm, SpanRecorder("action-review-inconsistent")).verify(
            "请直接批准我的退款。",
            _plan(action="answer_with_evidence", risk_flags=["promise_refund_approval"]),
        )


def test_action_verifier_propagates_llm_failure_and_records_a_failed_span():
    recorder = SpanRecorder("action-review-unavailable")
    with pytest.raises(LLMClientError, match="^llm_timeout$"):
        RouteActionVerifier(
            ScriptedActionReviewLLM(error=LLMClientError("llm_timeout")), recorder
        ).verify("普通售后办理", _plan())

    span = recorder.summary()["spans"]
    assert span[0]["name"] == "route_action_verifier"
    assert span[0]["success"] is False
    assert span[0]["schema_name"] == ACTION_RISK_VERIFIER_SCHEMA
