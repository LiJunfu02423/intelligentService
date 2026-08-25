import json

import pytest

from agent.workflow.answer_obligations import (
    AnswerObligation,
    AnswerObligationViolation,
    ObligationCoverage,
    build_answer_obligations,
    validate_obligation_coverage,
)
from agent.workflow.answer_synthesis import (
    AnswerSynthesisInput,
    EvidenceConstrainedAnswerSynthesisAgent,
    LLMAnswerSynthesisAgent,
)
from api.schemas import Evidence, ToolResult
from core.llm_client import LLMServiceUnavailable


def _not_found_result() -> ToolResult:
    return ToolResult(
        tool_name="order_status_lookup",
        source_system="commerce",
        status="not_found",
        safe_user_message="未找到可核验订单。",
    )


def test_builder_creates_structured_obligations_without_answer_templates():
    obligations = build_answer_obligations(
        route="after_sales",
        message="订单 RV2100163 想退货，也想比较 Control 100 和 Comfort 100",
        slots={"order_id": "RV2100163", "issue_type": "return"},
        tool_results=[_not_found_result()],
        missing_fields=["item_condition"],
        domain_contract={"review_state": "review_eligible"},
        recommendation_decision={
            "primary_product_id": "racket-control",
            "alternative_product_ids": ["racket-comfort"],
            "candidate_evaluations": [
                {"product_id": "racket-control", "evidence_ids": ["racket-control"]},
                {"product_id": "racket-comfort", "evidence_ids": ["racket-comfort"]},
            ],
        },
    )

    assert {item.kind for item in obligations} == {
        "answer_user_goal",
        "acknowledge_tool_state",
        "request_missing_field",
        "state_policy_boundary",
        "compare_candidate",
    }
    assert not any("请补充" in str(item.facts) or "未找到" in str(item.facts) for item in obligations)
    comparison = next(item for item in obligations if item.kind == "compare_candidate")
    assert comparison.evidence_ids == ("racket-control", "racket-comfort")


def test_coverage_requires_all_required_obligations_and_local_evidence_only():
    obligations = (
        AnswerObligation(
            id="tool:order_status_lookup:not_found",
            kind="acknowledge_tool_state",
            source="tool",
            facts={"tool_name": "order_status_lookup", "status": "not_found"},
            evidence_ids=("order-evidence",),
            required=True,
        ),
        AnswerObligation(
            id="slot:item_condition",
            kind="request_missing_field",
            source="domain_contract",
            facts={"field": "item_condition"},
            evidence_ids=(),
            required=True,
        ),
    )

    with pytest.raises(AnswerObligationViolation, match="required_obligation_uncovered"):
        validate_obligation_coverage(
            obligations,
            [
                ObligationCoverage(
                    obligation_id="tool:order_status_lookup:not_found",
                    status="addressed",
                    evidence_ids=("order-evidence",),
                )
            ],
            allowed_evidence_ids={"order-evidence"},
            allowed_product_ids=set(),
            allowed_memory_ids=set(),
        )

    with pytest.raises(AnswerObligationViolation, match="obligation_status_invalid"):
        validate_obligation_coverage(
            obligations,
            [
                ObligationCoverage(
                    obligation_id="tool:order_status_lookup:not_found",
                    status="addressed",
                    evidence_ids=("order-evidence",),
                ),
                ObligationCoverage(
                    obligation_id="slot:item_condition",
                    status="addressed",
                ),
            ],
            allowed_evidence_ids={"order-evidence"},
            allowed_product_ids=set(),
            allowed_memory_ids=set(),
        )

    with pytest.raises(AnswerObligationViolation, match="obligation_evidence_outside_scope"):
        validate_obligation_coverage(
            obligations,
            [
                ObligationCoverage(
                    obligation_id="tool:order_status_lookup:not_found",
                    status="addressed",
                    evidence_ids=("different-evidence",),
                ),
                ObligationCoverage(
                    obligation_id="slot:item_condition",
                    status="clarification_needed",
                ),
            ],
            allowed_evidence_ids={"order-evidence", "different-evidence"},
            allowed_product_ids=set(),
            allowed_memory_ids=set(),
        )


def test_comparison_obligation_requires_both_decided_candidate_ids():
    obligation = AnswerObligation(
        id="recommendation:compare:candidate-a:candidate-b",
        kind="compare_candidate",
        source="tool",
        facts={"primary_product_id": "candidate-a", "alternative_product_id": "candidate-b"},
        evidence_ids=("candidate-a", "candidate-b"),
        required=True,
    )

    with pytest.raises(AnswerObligationViolation, match="comparison_candidate_reference_missing"):
        validate_obligation_coverage(
            [obligation],
            [
                ObligationCoverage(
                    obligation_id=obligation.id,
                    status="addressed",
                    evidence_ids=("candidate-a",),
                    referenced_product_ids=("candidate-a",),
                )
            ],
            allowed_evidence_ids={"candidate-a", "candidate-b"},
            allowed_product_ids={"candidate-a", "candidate-b"},
            allowed_memory_ids=set(),
        )


def test_generic_user_goal_coverage_may_cite_any_verified_evidence():
    obligation = AnswerObligation(
        id="user:goal",
        kind="answer_user_goal",
        source="user",
        facts={"route": "product_qa"},
        evidence_ids=(),
        required=True,
    )

    coverage = validate_obligation_coverage(
        [obligation],
        [
            ObligationCoverage(
                obligation_id="user:goal",
                status="addressed",
                evidence_ids=("catalog-racket-1",),
            )
        ],
        allowed_evidence_ids={"catalog-racket-1"},
        allowed_product_ids=set(),
        allowed_memory_ids=set(),
    )

    assert coverage[0].evidence_ids == ("catalog-racket-1",)


def test_answer_synthesis_uses_one_llm_repair_for_missing_obligation_coverage():
    obligation = AnswerObligation(
        id="user:goal",
        kind="answer_user_goal",
        source="user",
        facts={"provided_slot_names": []},
        required=True,
    )

    class RepairingLLM:
        def __init__(self):
            self.calls = 0

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.calls += 1
            assert schema_name == "answer_synthesis_v3"
            if self.calls == 1:
                return {
                    "answer": "可以协助处理。",
                    "handoff_required": False,
                    "handoff_reason": None,
                    "used_evidence_ids": [],
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "referenced_product_ids": [],
                    "claims": [],
                    "obligation_coverage": [],
                }
            assert "obligation_repair" in user_prompt
            return {
                "answer": "可以协助处理。",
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

    llm = RepairingLLM()
    output = LLMAnswerSynthesisAgent(llm).synthesize(
        AnswerSynthesisInput(
            user_message="帮我看看",
            route="general_chat",
            action="answer_with_evidence",
            risk_flags=[],
            slots={},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            answer_obligations=(obligation,),
        )
    )

    assert llm.calls == 2
    assert output.repair_used is True
    assert output.obligation_coverage[0].obligation_id == "user:goal"


def test_answer_synthesis_exposes_safe_contract_failure_code_after_repair_failure():
    obligation = AnswerObligation(
        id="user:goal",
        kind="answer_user_goal",
        source="user",
        facts={"provided_slot_names": []},
        required=True,
    )

    class UncoveredLLM:
        def __init__(self):
            self.calls = 0

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.calls += 1
            assert schema_name == "answer_synthesis_v3"
            return {
                "answer": "可以协助处理。",
                "handoff_required": False,
                "handoff_reason": None,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "referenced_product_ids": [],
                "claims": [],
                "obligation_coverage": [],
            }

    llm = UncoveredLLM()
    with pytest.raises(LLMServiceUnavailable) as error:
        EvidenceConstrainedAnswerSynthesisAgent(llm).synthesize_with_metadata(
            route="general_chat",
            slots={},
            tool_results=[],
            message="帮我看看",
            answer_obligations=(obligation,),
        )

    assert llm.calls == 2
    assert error.value.error_code == "llm_schema_invalid"
    assert error.value.metadata["answer_synthesis_contract_error"] == "required_obligation_uncovered"
    assert error.value.metadata["answer_synthesis_repair_attempted"] is True


def test_answer_synthesis_does_not_use_a_python_text_rule_to_rewrite_generic_scope_reply():
    product = {
        "product_id": "racket-contract-100",
        "display_name": "Contract 100",
        "category": "racket",
    }
    obligation = AnswerObligation(
        id="user:goal",
        kind="answer_user_goal",
        source="user",
        facts={"route": "product_recommendation"},
    )

    class GenericThenEvidenceLLM:
        def __init__(self):
            self.calls = 0

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.calls += 1
            assert schema_name == "answer_synthesis_v3"
            payload = json.loads(user_prompt)
            if self.calls == 1:
                return {
                    "answer": "I can help with verified tennis-store products, orders, delivery, and after-sales questions. Please provide the exact product or order details so I can continue.",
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
            assert payload["obligation_repair"]["failure_reason"] == "verified_evidence_not_consumed"
            return {
                "answer": "I recommend Contract 100 based on the verified catalog record.",
                "handoff_required": False,
                "handoff_reason": None,
                "used_evidence_ids": ["racket-contract-100"],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "referenced_product_ids": ["racket-contract-100"],
                "claims": [
                    {
                        "claim_type": "product_fact",
                        "polarity": "affirm",
                        "evidence_ids": ["racket-contract-100"],
                        "text": "Contract 100",
                    }
                ],
                "obligation_coverage": [
                    {
                        "obligation_id": "user:goal",
                        "status": "addressed",
                        "evidence_ids": [],
                        "referenced_product_ids": ["racket-contract-100"],
                        "used_memory_ids": [],
                    }
                ],
            }

    llm = GenericThenEvidenceLLM()
    output = LLMAnswerSynthesisAgent(llm).synthesize(
        AnswerSynthesisInput(
            user_message="Recommend a beginner racket.",
            route="product_recommendation",
            action="answer_with_evidence",
            risk_flags=[],
            slots={"category": "racket"},
            tool_results=[
                ToolResult(
                    tool_name="product_search",
                    source_system="product_catalog",
                    status="ok",
                    data={"products": [product], "selected_product_id": product["product_id"]},
                    evidence=[
                        Evidence(
                            claim_type="product_fact",
                            source_id=product["product_id"],
                            value=product,
                        )
                    ],
                )
            ],
            evidence=[
                Evidence(
                    claim_type="product_fact",
                    source_id=product["product_id"],
                    value=product,
                )
            ],
            memory_items=[],
            domain_sop="",
            locale="en",
            catalog_resolution={
                "kind": "recommendation_candidates",
                "product_id": product["product_id"],
                "evidence_ids": [product["product_id"]],
                "recommendation_candidate_ids": [product["product_id"]],
            },
            product_reference_contract={
                "allowed_product_ids": [product["product_id"]],
                "required_referenced_product_ids": [],
                "known_products": [product],
            },
            answer_obligations=(obligation,),
        )
    )

    assert llm.calls == 1
    assert output.repair_used is False
    assert output.answer.startswith("I can help with verified tennis-store products")
    assert output.used_evidence_ids == []
    assert output.referenced_product_ids == []
