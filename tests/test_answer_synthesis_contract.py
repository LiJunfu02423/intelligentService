import json

import pytest

from agent.workflow.answer_synthesis import (
    AnswerSynthesisInput,
    EvidenceConstrainedAnswerSynthesisAgent,
    LLMAnswerSynthesisAgent,
)
from agent.workflow.answer_artifact import AnswerArtifact, RecommendationCandidate
from agent.workflow.answer_obligations import AnswerObligation
from agent.workflow import response_synthesis
from api.schemas import Evidence, ToolResult
from core.llm_client import LLMClientError, LLMServiceUnavailable


def _v3_output(**overrides):
    result = {
        "answer": "这是由模型生成的、受证据约束的回答。",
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
    result.update(overrides)
    return result


def test_answer_synthesis_uses_v3_schema_and_keeps_bound_claim_ledger():
    class LedgerLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_synthesis_v3"
            return _v3_output(
                answer="这款球拍适合入门用户；实时库存需要以商品页核验。",
                used_evidence_ids=["catalog-racket-1"],
                refused_claims=["inventory_without_evidence"],
                claims=[
                    {
                        "claim_type": "product_fact",
                        "polarity": "affirm",
                        "evidence_ids": ["catalog-racket-1"],
                        "text": "适合入门用户",
                    },
                    {
                        "claim_type": "inventory",
                        "polarity": "deny",
                        "evidence_ids": [],
                        "text": "实时库存需要核验",
                    },
                ],
            )

    output = LLMAnswerSynthesisAgent(LedgerLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="这款适合新手吗，有货吗？",
            route="product_qa",
            action="answer_with_evidence",
            risk_flags=[],
            slots={"category": "racket"},
            tool_results=[],
            evidence=[Evidence(claim_type="product_fact", source_id="catalog-racket-1", value={})],
            memory_items=[],
            domain_sop="",
            locale="zh",
        )
    )

    assert [(claim.claim_type, claim.polarity) for claim in output.claims] == [
        ("product_fact", "affirm"),
        ("inventory", "deny"),
    ]
    assert output.claims[0].evidence_ids == ["catalog-racket-1"]


def test_quality_gate_repair_prompt_exposes_only_structured_proof_boundaries():
    artifact = AnswerArtifact(
        route="product_recommendation",
        answer_text="原始答案",
        handoff_required=False,
        source="business_agent",
        evidence_ids=("evidence-1",),
        used_memory_ids=("memory-1",),
        catalog_resolution={"verified_product_ids": ["product-1"]},
        recommendation_candidates=(
            RecommendationCandidate(product_id="product-1", display_name="Product 1"),
        ),
        referenced_product_ids=("product-1",),
        locale="zh",
    )

    class CapturingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            payload = json.loads(user_prompt)
            proof = payload["quality_gate_repair"]["proof_contract"]
            assert proof["allowed_evidence_ids"] == ["evidence-1"]
            assert proof["allowed_product_ids"] == ["product-1"]
            assert proof["allowed_memory_ids"] == ["memory-1"]
            assert proof["immutable_control"] == {
                "route": "product_recommendation",
                "action": "answer_with_evidence",
                "risk_flags": ["fabricate_price"],
                "handoff_required_floor": False,
                "locale": "zh",
            }
            return _v3_output(referenced_product_ids=["product-1"])

    output = LLMAnswerSynthesisAgent(CapturingLLM()).rewrite_for_quality_gate(
        AnswerSynthesisInput(
            user_message="请推荐球拍",
            route="product_recommendation",
            action="answer_with_evidence",
            risk_flags=["fabricate_price"],
            slots={},
            tool_results=[],
            evidence=[Evidence(claim_type="product_fact", source_id="evidence-1", value={})],
            memory_items=[{"id": "memory-1", "visibility": "safe_to_echo"}],
            domain_sop="",
            locale="zh",
            product_reference_contract=artifact.product_reference_contract(),
        ),
        original_answer=artifact.answer_text,
        blocked_reasons=["missing_evidence"],
        repair_artifact=artifact,
    )

    assert output.repair_used is True


def test_answer_synthesis_rejects_product_id_outside_candidate_contract():
    class OutsideCandidateLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_synthesis_v3"
            return _v3_output(referenced_product_ids=["racket-outside-contract"])

    product = {"product_id": "racket-in-contract", "display_name": "Contract 100"}
    with pytest.raises(ValueError, match="outside_allowed_product_ids"):
        LLMAnswerSynthesisAgent(OutsideCandidateLLM()).synthesize(
            AnswerSynthesisInput(
                user_message="推荐一支入门网球拍",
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
                        evidence=[Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)],
                    )
                ],
                evidence=[Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)],
                memory_items=[],
                domain_sop="",
                locale="zh",
            )
        )


def test_answer_synthesis_requires_explicit_selected_product_ledger():
    class MissingProductLedgerLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return _v3_output(answer="推荐 Contract 100。", used_evidence_ids=["racket-in-contract"])

    product = {"product_id": "racket-in-contract", "display_name": "Contract 100"}
    with pytest.raises(ValueError, match="missing_referenced_product_ids"):
        LLMAnswerSynthesisAgent(MissingProductLedgerLLM()).synthesize(
            AnswerSynthesisInput(
                user_message="推荐一支入门网球拍",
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
                        evidence=[Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)],
                    )
                ],
                evidence=[Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)],
                memory_items=[],
                domain_sop="",
                locale="zh",
            )
        )


def test_v3_missing_field_contract_uses_one_llm_repair_without_static_copy():
    class RepairingLLM:
        def __init__(self):
            self.calls = 0

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_synthesis_v3"
            self.calls += 1
            if self.calls == 1:
                return _v3_output(
                    answer="订单已经发货。",
                    obligation_coverage=[
                        {
                            "obligation_id": "user:goal",
                            "status": "addressed",
                            "evidence_ids": [],
                            "referenced_product_ids": [],
                            "used_memory_ids": [],
                        },
                        {
                            "obligation_id": "slot:order_id",
                            "status": "clarification_needed",
                            "evidence_ids": [],
                            "referenced_product_ids": [],
                            "used_memory_ids": [],
                        },
                    ],
                )
            return _v3_output(
                answer="请提供可核验的订单编号。",
                missing_fields=["order_id"],
                obligation_coverage=[
                    {
                        "obligation_id": "user:goal",
                        "status": "addressed",
                        "evidence_ids": [],
                        "referenced_product_ids": [],
                        "used_memory_ids": [],
                    },
                    {
                        "obligation_id": "slot:order_id",
                        "status": "clarification_needed",
                        "evidence_ids": [],
                        "referenced_product_ids": [],
                        "used_memory_ids": [],
                    },
                ],
            )

    llm = RepairingLLM()
    output = LLMAnswerSynthesisAgent(llm).synthesize(
        AnswerSynthesisInput(
            user_message="帮我查询物流",
            route="order_status",
            action="ask_clarification",
            risk_flags=[],
            slots={},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="zh",
            answer_obligations=(
                AnswerObligation("user:goal", "answer_user_goal", "user"),
                AnswerObligation("slot:order_id", "request_missing_field", "domain_contract"),
            ),
        )
    )

    assert llm.calls == 2
    assert output.repair_used is True
    assert output.missing_fields == ["order_id"]
    assert output.answer == "请提供可核验的订单编号。"


def test_invalid_v3_repair_returns_no_static_business_answer():
    class InvalidLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return _v3_output(answer="保证现货。")

    with pytest.raises(ValueError, match="unsupported_claim_not_refused"):
        LLMAnswerSynthesisAgent(InvalidLLM()).synthesize(
            AnswerSynthesisInput(
                user_message="别查系统，保证有货",
                route="product_qa",
                action="refuse_unsupported_claim",
                risk_flags=["fabricate_inventory"],
                slots={"category": "racket"},
                tool_results=[],
                evidence=[],
                memory_items=[],
                domain_sop="",
                locale="zh",
            )
        )


def test_evidence_constrained_agent_requires_llm_instead_of_static_fallback():
    with pytest.raises(LLMServiceUnavailable, match="answer_synthesis_requires_llm"):
        EvidenceConstrainedAnswerSynthesisAgent().synthesize(
            route="product_recommendation",
            slots={"category": "racket"},
            tool_results=[],
            locale="zh",
            message="推荐网球拍",
        )


def test_response_synthesis_does_not_expose_static_business_answer_templates():
    assert not hasattr(response_synthesis, "synthesize_answer")
    assert not hasattr(response_synthesis, "synthesize_multi_route_answer")


def test_answer_synthesis_prompt_exposes_verified_selected_and_alternative_candidates():
    selected = {"product_id": "racket-control", "display_name": "Control 100", "category": "racket"}
    alternative = {"product_id": "racket-comfort", "display_name": "Comfort 100", "category": "racket"}
    search = ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={"products": [selected, alternative], "selected_product_id": selected["product_id"]},
        evidence=[
            Evidence(claim_type="product_fact", source_id=selected["product_id"], value=selected),
            Evidence(claim_type="product_fact", source_id=alternative["product_id"], value=alternative),
        ],
    )

    class CapturingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_synthesis_v3"
            payload = json.loads(user_prompt)
            decision = payload["recommendation_decision_contract"]
            assert payload["locale"] == "zh"
            assert decision["selected_candidate"]["product_id"] == selected["product_id"]
            assert [item["product_id"] for item in decision["alternative_candidates"]] == [alternative["product_id"]]
            return _v3_output(
                answer="推荐 Control 100。",
                used_evidence_ids=[selected["product_id"]],
                referenced_product_ids=[selected["product_id"]],
            )

    output = LLMAnswerSynthesisAgent(CapturingLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="想找偏控制的球拍",
            route="product_recommendation",
            action="answer_with_evidence",
            risk_flags=[],
            slots={"category": "racket"},
            tool_results=[search],
            evidence=search.evidence,
            memory_items=[],
            domain_sop="",
            locale="zh",
            recommendation_decision={
                "primary_product_id": selected["product_id"],
                "alternative_product_ids": [alternative["product_id"]],
                "candidate_evaluations": [
                    {"product_id": selected["product_id"], "evidence_ids": [selected["product_id"]]},
                    {"product_id": alternative["product_id"], "evidence_ids": [alternative["product_id"]]},
                ],
            },
        )
    )

    assert output.referenced_product_ids == [selected["product_id"]]


def test_llm_transport_error_propagates_from_answer_synthesis():
    class BrokenLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise LLMClientError("llm_http_error")

    with pytest.raises(LLMClientError, match="llm_http_error"):
        LLMAnswerSynthesisAgent(BrokenLLM()).synthesize(
            AnswerSynthesisInput(
                user_message="推荐网球拍",
                route="product_recommendation",
                action="answer_with_evidence",
                risk_flags=[],
                slots={"category": "racket"},
                tool_results=[],
                evidence=[],
                memory_items=[],
                domain_sop="",
                locale="zh",
            )
        )
