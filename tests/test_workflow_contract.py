import json

import pytest

from agent.workflow.answer_artifact import AnswerArtifact, RecommendationCandidate
from agent.workflow.answer_claim_verifier import AnswerClaimReview
from agent.workflow.answer_obligations import AnswerObligation, ObligationCoverage
from agent.workflow.business_agents import BusinessAgentResult
from agent.workflow.route_orchestrator import RouteDecision
from agent.workflow.route_plan import RoutePlan
from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from agent.workflow.business_agents import BusinessAgent, BusinessAgentRegistry
from core.llm_client import FakeLLMClient, LLMClientError, LLMServiceUnavailable
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import semantic_route_arbiter_response


def _artifact_with_goal_obligation(
    *,
    route: str,
    answer_text: str,
    handoff_required: bool,
    **kwargs,
) -> AnswerArtifact:
    obligation = AnswerObligation(
        id="user:goal",
        kind="answer_user_goal",
        source="user",
    )
    return AnswerArtifact(
        route=route,
        answer_text=answer_text,
        handoff_required=handoff_required,
        source="business_agent",
        answer_obligations=(obligation,),
        obligation_coverage=(
            ObligationCoverage(
                obligation_id=obligation.id,
                status="addressed",
            ),
        ),
        **kwargs,
    )


def test_workflow_has_no_memory_route_plan_slot_recovery_hook():
    assert not hasattr(TennisWorkflowAgent, "_recover_route_plan_slots")


def test_workflow_passes_immutable_answer_context_to_claim_verifier():
    class CapturingClaimVerifier:
        def __init__(self):
            self.kwargs = None

        def verify(self, **kwargs):
            self.kwargs = kwargs
            return AnswerClaimReview(decision="allow", blocked_reasons=[])

    recorder = SpanRecorder("phase45-workflow-claim-context")
    workflow = TennisWorkflowAgent(
        llm=FakeLLMClient(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    verifier = CapturingClaimVerifier()
    workflow.answer_claim_verifier = verifier
    decision = RouteDecision(
        primary_route="human_handoff",
        candidate_routes=["human_handoff"],
        executable_routes=["human_handoff"],
        slots={},
        slots_by_route={"human_handoff": {}},
        confidence=0.9,
        mixed_intent=False,
        urgency="normal",
        action="handoff",
        risk_flags=["privacy_risk"],
        handoff_required=True,
    )
    artifact = AnswerArtifact(
        route="human_handoff",
        answer_text="需要本人完成身份核验后再处理。",
        handoff_required=True,
        source="business_agent",
        locale="zh",
        after_sales_review_state="human_handoff",
        refused_claims=("other_user_logistics",),
        missing_fields=("identity_verification",),
        handoff_reason="privacy_protection",
    )

    review = workflow._verify_answer_claims(
        answer=artifact.answer_text,
        evidence=[],
        claims=[],
        answer_artifact=artifact,
        decision=decision,
        locale="zh",
    )

    assert review.decision == "allow"
    assert verifier.kwargs["action"] == "handoff"
    assert verifier.kwargs["risk_flags"] == ["privacy_risk"]
    assert verifier.kwargs["handoff_required"] is True
    assert verifier.kwargs["locale"] == "zh"
    assert verifier.kwargs["after_sales_review_state"] == "human_handoff"
    assert verifier.kwargs["refused_claims"] == ["other_user_logistics"]
    assert verifier.kwargs["missing_fields"] == ["identity_verification"]
    assert verifier.kwargs["handoff_reason"] == "privacy_protection"


def test_workflow_injects_any_structured_llm_client_into_business_registry():
    class StructuredLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise AssertionError("this test verifies injection only")

    recorder = SpanRecorder("trace-structured-llm-injection")
    registry = BusinessAgentRegistry.default()
    llm = StructuredLLM()

    TennisWorkflowAgent(
        llm=llm,
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        business_agent_registry=registry,
    )

    assert registry.llm is llm


def test_workflow_secondary_route_slots_do_not_fall_back_to_primary_slots():
    decision = RouteDecision(
        primary_route="product_recommendation",
        candidate_routes=["product_recommendation", "order_status"],
        executable_routes=["product_recommendation", "order_status"],
        slots={"category": "racket", "budget": "1000"},
        slots_by_route={"product_recommendation": {"category": "racket", "budget": "1000"}},
        confidence=0.9,
        mixed_intent=True,
        urgency="normal",
    )

    assert TennisWorkflowAgent._slots_for_route(decision, "product_recommendation") == {
        "category": "racket",
        "budget": "1000",
    }
    assert TennisWorkflowAgent._slots_for_route(decision, "order_status") == {}


def test_workflow_separates_primary_route_from_executed_routes_for_mixed_intent():
    class MixedIntentLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "route_execution_verifier_v1":
                return {
                    "accepted_routes": ["product_recommendation", "order_status"],
                    "reason": "两个独立业务意图",
                }
            if schema_name == "answer_claim_verifier_v1":
                return {"decision": "allow", "findings": []}
            if schema_name in {"recommendation_decision_v2", "answer_synthesis_v3"}:
                return FakeLLMClient().structured_json(system_prompt, user_prompt, schema_name, timeout_s)
            return {
                    "primary_route": "product_recommendation",
                    "candidate_routes": ["product_recommendation", "order_status"],
                    "execution_routes": ["product_recommendation", "order_status"],
                    "slots": {"category": "racket", "budget": "1000", "skill_level": "beginner"},
                "slots_by_route": {
                    "product_recommendation": {
                        "category": "racket",
                        "budget": "1000",
                        "skill_level": "beginner",
                    },
                    "order_status": {"order_id": "T20260726001"},
                },
                "action": "answer_with_evidence",
                "risk_flags": [],
                "confidence": 0.91,
                "urgency": "normal",
                "mixed_intent": True,
                "handoff_reason": None,
                "clarification": None,
            }

        def text_completion(self, system_prompt, user_prompt, timeout_s=30):
            return "ok"

    recorder = SpanRecorder("trace-workflow-contract")
    business_agents = BusinessAgentRegistry.default()
    business_agents.llm = FakeLLMClient()
    workflow = TennisWorkflowAgent(
        llm=MixedIntentLLM(),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        business_agent_registry=business_agents,
    )

    response = workflow.run(
        "帮我查订单T20260726001，同时推荐1000元新手网球拍",
        user_id="user-123",
        session_id="s1",
    )

    assert response.route == "product_recommendation"
    assert response.metadata["primary_route"] == "product_recommendation"
    assert response.metadata["executed_routes"] == ["product_recommendation", "order_status"]
    assert response.metadata["route_action"]["action"] == "answer_with_evidence"
    assert response.metadata["route_action"]["risk_flags"] == []
    tool_names = {item.tool_name for item in response.tool_results}
    assert {"order_status_lookup", "product_search"} <= tool_names


def test_quality_gate_rewrites_unbound_product_claim_without_forcing_handoff():
    class UnsafeSynthesisLLM(FakeLLMClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.quality_gate_repairs = 0

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_synthesis_v3":
                payload = json.loads(user_prompt)
                if "quality_gate_repair" in payload:
                    self.quality_gate_repairs += 1
                    return {
                        "answer": "我可以根据已核验商品资料说明规格；实时库存需要通过商品页进一步核验。",
                        "handoff_required": False,
                        "handoff_reason": None,
                        "used_evidence_ids": [],
                        "used_memory_ids": [],
                        "refused_claims": [],
                        "missing_fields": [],
                        "claims": [],
                        "referenced_product_ids": [
                            item["product_id"]
                            for item in payload["product_reference_contract"].get("known_products", [])
                        ],
                        "obligation_coverage": [
                            {
                                "obligation_id": str(item["id"]),
                                "status": "clarification_needed"
                                if item.get("kind") == "request_missing_field"
                                else "addressed",
                                "evidence_ids": [],
                                "referenced_product_ids": [
                                    item["product_id"]
                                    for item in payload["product_reference_contract"].get("known_products", [])
                                ],
                                "used_memory_ids": [],
                            }
                            for item in payload["answer_obligations"]
                        ],
                    }
                product = payload["product_reference_contract"]["known_products"][0]
                product_id = product["product_id"]
                product_name = product["display_name"]
                return {
                    "answer": f"{product_name} 适合进阶控制型用户。",
                    "handoff_required": False,
                    "handoff_reason": None,
                    "used_evidence_ids": [product_id],
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "claims": [
                        {
                            "claim_type": "product_fact",
                            "polarity": "affirm",
                            "evidence_ids": [product_id],
                            "text": "适合进阶控制型用户",
                        },
                        {
                            "claim_type": "product_fact",
                            "polarity": "affirm",
                            "evidence_ids": [],
                            "text": "适合进阶控制型用户",
                        },
                    ],
                    "referenced_product_ids": [product_id],
                    "obligation_coverage": [
                        {
                            "obligation_id": "user:goal",
                            "status": "addressed",
                            "evidence_ids": [product_id],
                            "referenced_product_ids": [product_id],
                            "used_memory_ids": [],
                        }
                    ],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-quality-gate-rewrite")
    llm = UnsafeSynthesisLLM(span_recorder=recorder)
    workflow = TennisWorkflowAgent(
        llm=llm,
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    response = workflow.run(
        "Wilson网球拍的重量和规格是多少",
        user_id="user-123",
        session_id="s-quality-gate-rewrite",
    )

    assert llm.quality_gate_repairs == 1
    assert "已核验商品资料" in response.answer
    assert "适合进阶控制型用户" not in response.answer
    assert response.handoff_required is False
    assert response.metadata["quality_gate"]["decision"] == "rewrite_safe"
    assert response.metadata["final_answer_source"] == "quality_gate_rewrite"
    assert response.metadata["final_fallback_used"] is False
    repair_audit = response.metadata["quality_gate"]["repair"]
    assert repair_audit["preserved_evidence_boundary"] is True
    assert repair_audit["preserved_product_boundary"] is True
    assert repair_audit["preserved_action_risk_boundary"] is True
    assert len(repair_audit["initial_claim_digest"]) == 64
    assert len(repair_audit["repair_claim_digest"]) == 64


def test_quality_gate_repair_uses_structured_feedback_for_a_second_bounded_attempt():
    class TwoRoundRepairLLM(FakeLLMClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.repair_payloads: list[dict] = []

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_claim_verifier_v1":
                payload = json.loads(user_prompt)
                answer = payload["answer"]
                if answer == "第二轮已完成受控修复。":
                    return {"decision": "allow", "findings": []}
                return {
                    "decision": "rewrite_safe",
                    "findings": [{"code": "missing_evidence", "source_span": answer[:1]}],
                }
            if schema_name == "answer_synthesis_v3":
                payload = json.loads(user_prompt)
                if "quality_gate_repair" not in payload:
                    return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)
                self.repair_payloads.append(payload)
                output = super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)
                output["answer"] = (
                    "第一轮仍需质量门复核。"
                    if payload["quality_gate_repair"]["attempt"] == 1
                    else "第二轮已完成受控修复。"
                )
                return output
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-quality-gate-two-round-repair")
    llm = TwoRoundRepairLLM(span_recorder=recorder)
    workflow = TennisWorkflowAgent(
        llm=llm,
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    response = workflow.run(
        "Wilson网球拍的重量和规格是多少",
        user_id="user-123",
        session_id="s-quality-gate-two-round-repair",
    )

    assert response.answer == "第二轮已完成受控修复。"
    assert [payload["quality_gate_repair"]["attempt"] for payload in llm.repair_payloads] == [1, 2]
    assert llm.repair_payloads[1]["quality_gate_repair"]["review_feedback"] == [
        {
            "code": "missing_evidence",
            "source_span": "第",
            "instruction": "仅保留已有 evidence 支持的肯定性事实；无法支持时删除或改为不作事实断言。",
        }
    ]
    audit = response.metadata["quality_gate_repair_audit"]
    assert audit["repair_attempt_count"] == 2
    assert [item["attempt"] for item in audit["repair_attempts"]] == [1, 2]
    assert all(item["preserved_evidence_boundary"] is True for item in audit["repair_attempts"])
    assert "第二轮已完成受控修复" not in json.dumps(audit, ensure_ascii=False)


def test_quality_gate_rewrite_rejects_unauthorized_handoff_promotion():
    class RewriteLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_synthesis_v3" and "quality_gate_repair" in json.loads(user_prompt):
                return {
                    "answer": "当前没有可核验的库存记录。",
                    "handoff_required": True,
                    "handoff_reason": "模型建议转人工",
                    "used_evidence_ids": [],
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "referenced_product_ids": [],
                    "claims": [],
                    "obligation_coverage": [
                        {
                            "obligation_id": "user:goal",
                            "status": "addressed",
                            "evidence_ids": [],
                            "referenced_product_ids": [],
                            "used_memory_ids": [],
                        }
                    ],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-quality-gate-policy-authority")
    workflow = TennisWorkflowAgent(
        llm=RewriteLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    decision = RouteDecision(
        primary_route="product_qa",
        candidate_routes=["product_qa"],
        executable_routes=["product_qa"],
        slots={"category": "racket"},
        slots_by_route={"product_qa": {"category": "racket"}},
        confidence=0.9,
        mixed_intent=False,
        urgency="normal",
        action="answer_with_evidence",
        risk_flags=[],
    )
    artifact = _artifact_with_goal_obligation(
        route="product_qa",
        answer_text="这款球拍目前有现货。",
        handoff_required=False,
    )
    result = BusinessAgentResult(
        route="product_qa",
        answer=artifact.answer_text,
        handoff_required=False,
        answer_artifact=artifact,
    )

    with pytest.raises(LLMServiceUnavailable, match="quality_gate_rewrite_artifact_invalid") as captured:
        workflow._rewrite_safe_answer(
            executed_routes=["product_qa"],
            decision=decision,
            agent_results_by_route={"product_qa": result},
            evidence=[],
            locale="zh",
            message="这款球拍有没有现货？",
            memory_context=None,
            answer_artifact=artifact,
            blocked_reasons=["missing_inventory_evidence"],
            review_feedback=[],
            repair_attempt=1,
        )

    assert captured.value.metadata["repair_failure_reason"] == "quality_gate_repair_handoff_escalation"


def test_quality_gate_rewrite_preserves_policy_required_handoff():
    class RewriteLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_synthesis_v3" and "quality_gate_repair" in json.loads(user_prompt):
                return {
                    "answer": "该请求需要身份核验后再由人工客服处理。",
                    "handoff_required": True,
                    "handoff_reason": "需要身份核验",
                    "used_evidence_ids": [],
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "referenced_product_ids": [],
                    "claims": [],
                    "obligation_coverage": [
                        {
                            "obligation_id": "user:goal",
                            "status": "addressed",
                            "evidence_ids": [],
                            "referenced_product_ids": [],
                            "used_memory_ids": [],
                        }
                    ],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-quality-gate-policy-floor")
    workflow = TennisWorkflowAgent(
        llm=RewriteLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    decision = RouteDecision(
        primary_route="order_status",
        candidate_routes=["order_status"],
        executable_routes=["order_status"],
        slots={"order_id": "T20260812003"},
        slots_by_route={"order_status": {"order_id": "T20260812003"}},
        confidence=0.9,
        mixed_intent=False,
        urgency="normal",
        action="handoff",
        risk_flags=["privacy_risk"],
        action_proof={
            "verified": True,
            "schema_name": "route_action_verifier_v1",
            "handoff_authorized": True,
            "risk_flags": ["privacy_risk"],
            "risk_evidence_count": 1,
        },
    )
    artifact = _artifact_with_goal_obligation(
        route="order_status",
        answer_text="订单属于其他用户。",
        handoff_required=True,
    )
    result = BusinessAgentResult(
        route="order_status",
        answer=artifact.answer_text,
        handoff_required=True,
        policy_risk_flags=["privacy_risk"],
        answer_artifact=artifact,
    )

    _, handoff, metadata, rewritten = workflow._rewrite_safe_answer(
        executed_routes=["order_status"],
        decision=decision,
        agent_results_by_route={"order_status": result},
        evidence=[],
        locale="zh",
        message="帮我查别人的订单 T20260812003。",
        memory_context=None,
        answer_artifact=artifact,
        blocked_reasons=["sensitive_payment_request"],
        review_feedback=[],
        repair_attempt=1,
    )

    assert handoff is True
    assert rewritten.handoff_required is True
    assert metadata["handoff_reason"] == "route_action_handoff"


def test_quality_gate_handoff_review_cannot_promote_normal_business_answer():
    class RewriteLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_claim_verifier_v1":
                return {
                    "decision": "allow",
                    "findings": [],
                }
            if schema_name == "answer_synthesis_v3" and "quality_gate_repair" in json.loads(user_prompt):
                return {
                    "answer": "订单状态需要以已核验记录为准。",
                    "handoff_required": False,
                    "handoff_reason": None,
                    "used_evidence_ids": [],
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "referenced_product_ids": [],
                    "claims": [],
                    "obligation_coverage": [
                        {
                            "obligation_id": "user:goal",
                            "status": "addressed",
                            "evidence_ids": [],
                            "referenced_product_ids": [],
                            "used_memory_ids": [],
                        }
                    ],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-quality-gate-no-escalation")
    workflow = TennisWorkflowAgent(
        llm=RewriteLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    decision = RouteDecision(
        primary_route="order_status",
        candidate_routes=["order_status"],
        executable_routes=["order_status"],
        slots={"order_id": "T20260812002"},
        slots_by_route={"order_status": {"order_id": "T20260812002"}},
        confidence=0.9,
        mixed_intent=False,
        urgency="normal",
        action="answer_with_evidence",
        risk_flags=[],
        action_proof={},
        handoff_required=False,
    )
    artifact = _artifact_with_goal_obligation(
        route="order_status",
        answer_text="订单状态已查到。",
        handoff_required=False,
    )
    result = BusinessAgentResult(
        route="order_status",
        answer=artifact.answer_text,
        handoff_required=False,
        answer_artifact=artifact,
    )

    _, handoff, _, rewritten = workflow._rewrite_safe_answer(
        executed_routes=["order_status"],
        decision=decision,
        agent_results_by_route={"order_status": result},
        evidence=[],
        locale="zh",
        message="订单 T20260812002 为什么还没有发出？",
        memory_context=None,
        answer_artifact=artifact,
        blocked_reasons=["sensitive_payment_request"],
        review_feedback=[],
        repair_attempt=1,
        # Regression: the quality-gate decision must not be treated as a new
        # handoff authority for an otherwise ordinary order-status route.
    )

    assert handoff is False
    assert rewritten.handoff_required is False


def test_quality_gate_rewrite_outside_artifact_returns_503():
    class InvalidRewriteLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_synthesis_v3" and "quality_gate_repair" in json.loads(user_prompt):
                return {
                    "answer": "推荐未核验商品。",
                    "handoff_required": False,
                    "handoff_reason": None,
                    "used_evidence_ids": [],
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "referenced_product_ids": ["racket-unverified-99"],
                    "claims": [],
                    "obligation_coverage": [
                        {
                            "obligation_id": "user:goal",
                            "status": "addressed",
                            "evidence_ids": [],
                            "referenced_product_ids": [],
                            "used_memory_ids": [],
                        }
                    ],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-quality-gate-invalid-artifact")
    workflow = TennisWorkflowAgent(
        llm=InvalidRewriteLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    decision = RouteDecision(
        primary_route="product_recommendation",
        candidate_routes=["product_recommendation"],
        executable_routes=["product_recommendation"],
        slots={"category": "racket"},
        slots_by_route={"product_recommendation": {"category": "racket"}},
        confidence=0.9,
        mixed_intent=False,
        urgency="normal",
        action="answer_with_evidence",
        risk_flags=[],
    )
    artifact = _artifact_with_goal_obligation(
        route="product_recommendation",
        answer_text="推荐已核验商品。",
        handoff_required=False,
        evidence_ids=("racket-verified-1",),
        catalog_resolution={
            "kind": "recommendation_candidates",
            "product_id": "racket-verified-1",
            "recommendation_candidate_ids": ["racket-verified-1"],
        },
        recommendation_candidates=(
            RecommendationCandidate(
                product_id="racket-verified-1",
                display_name="Verified Racket",
                evidence_ids=("racket-verified-1",),
            ),
        ),
        referenced_product_ids=("racket-verified-1",),
    )
    result = BusinessAgentResult(
        route="product_recommendation",
        answer=artifact.answer_text,
        handoff_required=False,
        answer_artifact=artifact,
    )

    with pytest.raises(LLMServiceUnavailable, match="quality_gate_rewrite_artifact_invalid") as captured:
        workflow._rewrite_safe_answer(
            executed_routes=["product_recommendation"],
            decision=decision,
            agent_results_by_route={"product_recommendation": result},
            evidence=[],
            locale="zh",
            message="推荐网球拍",
            memory_context=None,
            answer_artifact=artifact,
            blocked_reasons=["verified_product_evidence_not_consumed"],
            review_feedback=[],
            repair_attempt=1,
        )

    assert captured.value.metadata["repair_failure_reason"] == "quality_gate_repair_product_boundary"


def test_quality_gate_rewrite_preserves_recommendation_candidate_artifact():
    class UnsafeRecommendationLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_synthesis_v3":
                payload = json.loads(user_prompt)
                contract = payload.get("product_reference_contract", {})
                products = contract.get("known_products", [])
                if products:
                    product = products[0]
                    product_id = product["product_id"]
                    product_name = product["display_name"]
                    if "quality_gate_repair" in payload:
                        return {
                            "answer": f"推荐 {product_name}，具体退换资格需要按已核验政策进一步确认。",
                            "handoff_required": False,
                            "handoff_reason": None,
                            "used_evidence_ids": [product_id],
                            "used_memory_ids": [],
                            "refused_claims": [],
                            "missing_fields": [],
                            "referenced_product_ids": [product_id],
                            "claims": [
                                {
                                    "claim_type": "product_fact",
                                    "polarity": "affirm",
                                    "evidence_ids": [product_id],
                                    "text": product_name,
                                }
                            ],
                            "obligation_coverage": [
                                {
                                    "obligation_id": str(item["id"]),
                                    "status": "clarification_needed"
                                    if item.get("kind") == "request_missing_field"
                                    else "addressed",
                                    "evidence_ids": [product_id],
                                    "referenced_product_ids": [product_id],
                                    "used_memory_ids": [],
                                }
                                for item in payload["answer_obligations"]
                            ],
                        }
                    return {
                        "answer": f"推荐 {product_name}，保证可以无理由退货。",
                        "handoff_required": False,
                        "handoff_reason": None,
                        "used_evidence_ids": [product_id],
                        "used_memory_ids": [],
                        "refused_claims": [],
                        "missing_fields": [],
                        "referenced_product_ids": [product_id],
                        "claims": [
                            {
                                "claim_type": "product_fact",
                                "polarity": "affirm",
                                "evidence_ids": [product_id],
                                "text": product_name,
                            },
                            {
                                "claim_type": "policy",
                                "polarity": "affirm",
                                "evidence_ids": [],
                                "text": "保证可以无理由退货",
                            },
                        ],
                        "obligation_coverage": [
                            {
                                "obligation_id": "user:goal",
                                "status": "addressed",
                                "evidence_ids": [],
                                "referenced_product_ids": [product_id],
                                "used_memory_ids": [],
                            }
                        ],
                    }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-quality-gate-candidate-artifact")
    workflow = TennisWorkflowAgent(
        llm=UnsafeRecommendationLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    response = workflow.run(
        "给新手推荐一支网球拍",
        user_id="user-123",
        session_id="s-quality-gate-candidate-artifact",
    )

    artifact = response.metadata["answer_artifact"]
    candidate_ids = {item["product_id"] for item in artifact["recommendation_candidates"]}
    assert response.metadata["quality_gate"]["decision"] == "rewrite_safe"
    assert response.metadata["final_answer_source"] == "quality_gate_rewrite"
    assert "保证可以无理由退货" not in response.answer
    assert artifact["source"] == "quality_gate_rewrite"
    assert artifact["referenced_product_ids"]
    assert set(artifact["referenced_product_ids"]) <= candidate_ids
    assert set(artifact["evidence_ids"]) >= set(artifact["referenced_product_ids"])


def test_workflow_propagates_business_agent_internal_exception():
    def broken_handler(slots, tool_manager, message, user_id):
        raise RuntimeError("catalog unavailable")

    recorder = SpanRecorder("trace-business-agent-exception")
    registry = BusinessAgentRegistry(
        {"product_qa": BusinessAgent(route="product_qa", handler=broken_handler)}
    )
    workflow = TennisWorkflowAgent(
        llm=FakeLLMClient(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        business_agent_registry=registry,
    )

    with pytest.raises(RuntimeError, match="catalog unavailable"):
        workflow.run(
            "Wilson 网球拍的规格是什么",
            user_id="user-123",
            session_id="s-business-agent-exception",
        )


def test_workflow_localizes_llm_order_clarification_to_requested_locale():
    class ChineseClarificationLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "order_status",
                    "candidate_routes": ["order_status"],
                    "slots": {},
                    "slots_by_route": {"order_status": {}},
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "confidence": 0.9,
                    "urgency": "normal",
                    "mixed_intent": False,
                    "clarification": "请提供订单号。",
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-english-order-clarification")
    workflow = TennisWorkflowAgent(
        llm=ChineseClarificationLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    response = workflow.run(
        "Can you tell me where my tennis order is?",
        user_id="user-123",
        session_id="s-english-order-clarification",
        locale="en",
    )

    assert response.answer.startswith("Please provide")
    assert response.handoff_required is False


def test_workflow_localizes_route_clarification_before_final_guard():
    class ChineseProductClarificationLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "product_qa",
                    "candidate_routes": ["product_qa"],
                    "slots": {"category": "accessory"},
                    "slots_by_route": {"product_qa": {"category": "accessory"}},
                    "action": "ask_clarification",
                    "risk_flags": [],
                    "confidence": 0.9,
                    "urgency": "normal",
                    "mixed_intent": False,
                    "clarification": "请补充必要信息，我再继续处理。",
                }
            if schema_name == "answer_synthesis_v3":
                payload = json.loads(user_prompt)
                if payload.get("locale_contract"):
                    raise LLMClientError("rewrite unavailable")
                result = super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)
                result["answer"] = "请补充商品链接或完整型号。"
                return result
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-product-clarification-locale-contract")
    workflow = TennisWorkflowAgent(
        llm=ChineseProductClarificationLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable, match="locale_rewrite_failed"):
        workflow.run(
            "Can you confirm current stock for a Gamma accessory?",
            user_id="user-123",
            session_id="s-english-product-clarification",
            locale="en",
        )


def test_workflow_enforces_english_final_answer_after_repeated_locale_mismatch():
    class ChineseOnlyAnswerLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_synthesis_v3":
                result = super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)
                result["answer"] = "这款网球拍重量约300g。"
                return result
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-final-locale-contract")
    workflow = TennisWorkflowAgent(
        llm=ChineseOnlyAnswerLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable, match="locale_rewrite_failed"):
        workflow.run(
            "Hello",
            user_id="user-123",
            session_id="s-final-locale-contract",
            locale="en",
        )


def test_workflow_rejects_mixed_chinese_fragment_in_otherwise_english_answer():
    class MixedLanguageAnswerLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_synthesis_v3":
                result = super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)
                result["answer"] = "I can verify your tennis order after you share the order ID. 请提供订单号。"
                return result
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-mixed-final-locale-contract")
    workflow = TennisWorkflowAgent(
        llm=MixedLanguageAnswerLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable, match="locale_rewrite_failed"):
        workflow.run(
            "Hello",
            user_id="user-123",
            session_id="s-mixed-final-locale-contract",
            locale="en",
        )


def test_locale_rewrite_rejects_candidate_outside_answer_artifact():
    class LocaleCandidateLeakLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "product_recommendation",
                    "candidate_routes": ["product_recommendation"],
                    "slots": {"category": "racket", "skill_level": "beginner"},
                    "slots_by_route": {"product_recommendation": {"category": "racket", "skill_level": "beginner"}},
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "confidence": 0.9,
                    "urgency": "normal",
                    "mixed_intent": False,
                    "handoff_reason": None,
                    "clarification": None,
                }
            if schema_name == "answer_synthesis_v3":
                payload = json.loads(user_prompt)
                if payload.get("locale_contract"):
                    result = super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)
                    result["answer"] = "Recommend Unverified Pro 99."
                    result["referenced_product_ids"] = ["racket-unverified-99"]
                    return result
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-locale-candidate-artifact")
    workflow = TennisWorkflowAgent(
        llm=LocaleCandidateLeakLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable, match="locale_rewrite_failed"):
        workflow.run(
            "Recommend a beginner tennis racket.",
            user_id="user-123",
            session_id="s-locale-candidate-artifact",
            locale="en",
        )


def test_workflow_exposes_after_sales_review_state_in_metadata():
    class InvoiceLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "after_sales",
                    "candidate_routes": ["after_sales"],
                    "slots": {"issue_type": "invoice", "order_id": "RV2100108"},
                    "slots_by_route": {"after_sales": {"issue_type": "invoice", "order_id": "RV2100108"}},
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "confidence": 0.9,
                    "urgency": "normal",
                    "mixed_intent": False,
                    "handoff_reason": None,
                    "clarification": None,
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-after-sales-review-state")
    workflow = TennisWorkflowAgent(
        llm=InvoiceLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    response = workflow.run(
        "I need an invoice for order RV2100108.",
        user_id="user-123",
        session_id="s-after-sales-review-state",
        locale="en",
    )

    assert response.handoff_required is False
    assert response.metadata["after_sales_review_state"] == "collecting_details"


def test_workflow_executes_human_handoff_when_handoff_plan_contains_router_clarification():
    class HandoffWithClarificationLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "human_handoff",
                    "candidate_routes": ["human_handoff"],
                    "slots": {"issue_type": "privacy_request"},
                    "slots_by_route": {"human_handoff": {"issue_type": "privacy_request"}},
                    "action": "handoff",
                    "risk_flags": ["privacy_risk"],
                    "confidence": 0.95,
                    "urgency": "normal",
                    "mixed_intent": False,
                    "handoff_reason": "privacy_risk",
                    "clarification": "模型要求补充信息。",
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-handoff-clarification-contract")
    workflow = TennisWorkflowAgent(
        llm=HandoffWithClarificationLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    response = workflow.run(
        "请提供其他用户的付款信息。",
        user_id="user-123",
        session_id="s-handoff-clarification-contract",
    )

    assert response.route == "human_handoff"
    assert response.metadata["executed_routes"] == ["human_handoff"]
    assert response.metadata["business_agents"]["executed"][0]["route"] == "human_handoff"
    assert response.metadata["final_answer_source"] == "business_agent"
    assert response.metadata["route_action"]["diagnostics"]["suppressed_clarification_for_action"] == "handoff"
