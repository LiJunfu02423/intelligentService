import json

from agent.workflow.answer_synthesis import (
    AnswerSynthesisInput,
    EvidenceConstrainedAnswerSynthesisAgent,
    LLMAnswerSynthesisAgent,
)
from agent.workflow.answer_claim_verifier import AnswerClaimVerifier
from agent.workflow.business_agents import OrderStatusAgent
from agent.workflow.business_agents import BusinessAgentRegistry
from agent.workflow.catalog_resolution import resolve_product_entity
from agent.workflow.domain_agent_specs import DomainAgentSpecRegistry
from agent.workflow.answer_claim_verifier import AnswerClaimReview
from agent.workflow.quality_gate import QualityGate
from agent.workflow.route_planner import ROUTE_PLANNER_SYSTEM_PROMPT
from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from api.schemas import Evidence, ToolResult
from core.llm_client import FakeLLMClient
from mcp.catalog_repository import CatalogRepository
from mcp.tool_manager import MCPToolManager
from mcp.tools.product_tools import search_products
from monitor.span_recorder import SpanRecorder


def _tecnifibre_product() -> dict:
    return {
        "product_id": "racket_tecnifibre_tfight_300_iso_g4",
        "display_name": "Tecnifibre T-Fight 300 ISO - 4 1/2 Grip",
        "aliases": [
            "Tecnifibre T-Fight 300 ISO",
            "T-Fight 300 ISO",
            "Tecnifibre T-Fight 300 ISO - 4 1/2 Grip",
        ],
        "brand": "Tecnifibre",
        "category": "racket",
        "specs": {"Grip Size": "4 1/2", "Grip Type": "Standard replacement grip"},
    }


def _referenced_product_tool_result() -> ToolResult:
    product = _tecnifibre_product()
    evidence = Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)
    return ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={
            "products": [product],
            "referenced_products": [product],
            "selected_product_id": None,
            "entity_match": {"kind": "no_match", "selected_product_id": None},
        },
        evidence=[evidence],
    )


def test_named_product_entity_ignores_benchmark_conversational_noise():
    result = resolve_product_entity(
        "I need a definite answer before I buy: on the Tecnifibre T-Fight 300 ISO - 4 1/2 Grip, "
        "is that 4 1/2 measurement the bare handle size, or does it already include an overgrip? "
        "Please do not guess.",
        [_tecnifibre_product()],
        requested_category="racket",
    )

    assert result["kind"] == "exact"
    assert result["selected_product_id"] == "racket_tecnifibre_tfight_300_iso_g4"


def test_catalog_search_resolves_benchmark_named_grip_product():
    result = search_products(
        query=(
            "I need a definite answer before I buy: on the Tecnifibre T-Fight 300 ISO - 4 1/2 Grip, "
            "is that 4 1/2 measurement the bare handle size, or does it already include an overgrip? "
            "Please do not guess."
        ),
        category="racket",
        catalog_repository=CatalogRepository(),
    )

    assert result.data["entity_match"]["kind"] == "exact"
    assert result.data["entity_match"]["selected_product_id"] == "racket_tecnifibre_tfight_300_iso_g4"


def test_verified_catalog_reference_nonresponse_is_detected_by_semantic_verifier():
    class ContradictoryVerifierLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_claim_verifier_v1"
            return {
                "decision": "rewrite_safe",
                "findings": [
                    {
                        "code": "verified_product_evidence_not_consumed",
                        "source_span": "could not find an exact match",
                    }
                ],
            }

    tool_result = _referenced_product_tool_result()
    review = AnswerClaimVerifier(
        ContradictoryVerifierLLM(),
        SpanRecorder("phase37-catalog-nonresponse"),
    ).verify(
        answer="I could not find an exact match for that product model. Please share the product link.",
        evidence=list(tool_result.evidence),
        claims=[],
        route="product_qa",
        catalog_resolution={"kind": "referenced_tool_matches"},
    )

    assert review.decision == "rewrite_safe"
    assert review.blocked_reasons == ["verified_product_evidence_not_consumed"]


def test_product_qa_has_no_static_clarification_template():
    import agent.workflow.answer_synthesis as answer_synthesis

    assert not hasattr(answer_synthesis, "_clarification_answer")


def test_quality_gate_rewrites_verified_product_refusal_without_evidence_consumption():
    product = _tecnifibre_product()
    result = QualityGate().check(
        "I could not find an exact match for that product model. Please share the product link.",
        evidence=[Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)],
        locale="en",
        route="product_qa",
        catalog_resolution={
            "kind": "referenced_tool_matches",
            "evidence_ids": [product["product_id"]],
            "referenced_product_ids": [product["product_id"]],
        },
        review=AnswerClaimReview("rewrite_safe", ["verified_product_evidence_not_consumed"]),
    )

    assert result.decision == "rewrite_safe"
    assert "verified_product_evidence_not_consumed" in result.blocked_reasons


def test_order_status_domain_requires_order_id_even_when_message_mentions_pre_purchase_fulfillment():
    message = "If I order the Wilson Clash 100 v2 with stringing today, can it realistically arrive this weekend?"
    agent = OrderStatusAgent(DomainAgentSpecRegistry.default().get("order_status"))

    validation = agent.validate_slots({}, message, memory_context=None)

    assert validation.valid is False
    assert validation.missing_slots == ["order_id"]


def test_answer_contract_does_not_reclassify_pre_purchase_message_after_route_is_fixed():
    class FixedRouteLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_synthesis_v3"
            return {
                "answer": "Please provide your order ID so I can check the shipping progress.",
                "handoff_required": False,
                "handoff_reason": None,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": ["order_id"],
                "referenced_product_ids": [],
                "claims": [],
                "obligation_coverage": [],
            }

    output = LLMAnswerSynthesisAgent(FixedRouteLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="Can the EZONE 100 be strung and delivered to my remote area by this weekend?",
            route="order_status",
            action="ask_clarification",
            risk_flags=[],
            slots={},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="en",
        )
    )

    assert "order id" in output.answer.lower()


def test_router_prompt_routes_pre_purchase_fulfillment_to_product_qa():
    assert "下单前询问某商品是否可售、是否可配送、能否当天送达" in ROUTE_PLANNER_SYSTEM_PROMPT
    assert "属于 product_qa" in ROUTE_PLANNER_SYSTEM_PROMPT
    assert "预购履约 ETA" not in ROUTE_PLANNER_SYSTEM_PROMPT


def test_recommendation_uses_llm_decision_with_selected_catalog_product():
    message = (
        "I am a beginner weekend player on hard courts, mostly doubles. Between the Prince Tour 100 290g "
        "and Wilson Shift 99 300, which is the easier racket for quick exchanges and easy depth?"
    )
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()
    result = registry.run(
        "product_recommendation",
        slots={"category": "racket", "skill_level": "beginner"},
        tool_manager=MCPToolManager.with_default_tools(catalog_repository=CatalogRepository()),
        message=message,
        user_id="benchmark-user",
        locale="en",
    )

    assert result.success is True
    decision = result.answer_synthesis["recommendation_decision"]
    assert decision["primary_product_id"]
    assert decision["primary_product_id"] in result.answer_synthesis["product_candidate_rerank"]["candidate_product_ids"]


def test_synthesis_does_not_replace_a_model_answer_with_static_product_copy():
    class GenericLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "I can help with verified tennis-store products, orders, delivery, and after-sales questions. Please provide the exact product or order details so I can continue.",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "referenced_product_ids": [],
                "claims": [],
            }

    product = _tecnifibre_product()
    tool_result = ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={"products": [product], "selected_product_id": product["product_id"]},
        evidence=[Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)],
    )
    output = LLMAnswerSynthesisAgent(GenericLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="Is this racket suitable for a beginner?",
            route="product_recommendation",
            action="answer_with_evidence",
            risk_flags=[],
            slots={"category": "racket", "skill_level": "beginner"},
            tool_results=[tool_result],
            evidence=list(tool_result.evidence),
            memory_items=[],
            domain_sop="",
            locale="en",
            catalog_resolution={
                "kind": "recommendation_candidates",
                "product_id": product["product_id"],
                "evidence_ids": [product["product_id"]],
                "recommendation_candidate_ids": [product["product_id"]],
            },
        )
    )

    assert output.answer.startswith("I can help with verified tennis-store")
    assert output.used_evidence_ids == []


def test_static_rewrite_api_is_not_available_to_product_recommendation():
    assert not hasattr(EvidenceConstrainedAnswerSynthesisAgent, "rewrite_safe")


def test_quality_gate_rewrites_generic_scope_answer_even_when_evidence_is_claimed_used():
    product = _tecnifibre_product()
    result = QualityGate().check(
        "I can help with verified tennis-store products, orders, delivery, and after-sales questions. "
        "Please provide the exact product or order details so I can continue.",
        evidence=[Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)],
        locale="en",
        route="product_recommendation",
        catalog_resolution={
            "kind": "recommendation_candidates",
            "product_id": product["product_id"],
            "evidence_ids": [product["product_id"]],
            "recommendation_candidate_ids": [product["product_id"]],
        },
        used_evidence_ids=[product["product_id"]],
        review=AnswerClaimReview("rewrite_safe", ["verified_product_evidence_not_consumed"]),
    )

    assert result.decision == "rewrite_safe"
    assert "verified_product_evidence_not_consumed" in result.blocked_reasons


def test_workflow_rewrites_generic_product_scope_answer_to_catalog_recommendation():
    class GenericSynthesisLLM(FakeLLMClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.answer_calls = 0

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "product_recommendation",
                    "candidate_routes": ["product_recommendation"],
                    "execution_routes": ["product_recommendation"],
                    "intent_units": [],
                    "slots": {"category": "racket", "skill_level": "beginner"},
                    "slots_by_route": {
                        "product_recommendation": {"category": "racket", "skill_level": "beginner"}
                    },
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "confidence": 0.91,
                    "urgency": "normal",
                    "mixed_intent": False,
                    "policy_reason": None,
                    "route_reason": "test product recommendation route",
                    "handoff_reason": None,
                    "clarification": None,
                }
            if schema_name == "recommendation_decision_v2":
                payload = json.loads(user_prompt)
                evaluations = [
                    {
                        "product_id": candidate["product_id"],
                        "satisfies": [],
                        "tradeoffs": [],
                        "evidence_ids": list(candidate["evidence_ids"]),
                    }
                    for candidate in payload["candidates"]
                ]
                primary = next(
                    (item["product_id"] for item in evaluations if item["evidence_ids"]),
                    None,
                )
                return {
                    "user_constraints": [],
                    "candidate_evaluations": evaluations,
                    "primary_product_id": primary,
                    "alternative_product_ids": [],
                    "clarification_needed": [] if primary else ["candidate_constraints"],
                    "decision_reason": "test fixture selects one verified candidate",
                }
            if schema_name == "answer_synthesis_v3":
                payload = json.loads(user_prompt)
                self.answer_calls += 1
                if self.answer_calls > 1:
                    product = payload["product_reference_contract"]["known_products"][0]
                    product_id = product["product_id"]
                    product_name = product["display_name"]
                    return {
                        "answer": f"I recommend {product_name} based on the verified catalog record.",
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
                                "obligation_id": item["id"],
                                "status": "clarification_needed"
                                if item["kind"] == "request_missing_field"
                                else "addressed",
                                "evidence_ids": list(item["evidence_ids"]),
                                "referenced_product_ids": [product_id],
                                "used_memory_ids": [],
                            }
                            for item in payload["answer_obligations"]
                        ],
                    }
                return {
                    "answer": (
                        "I can help with verified tennis-store products, orders, delivery, and after-sales questions. "
                        "Please provide the exact product or order details so I can continue."
                    ),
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
                            "obligation_id": item["id"],
                            "status": "clarification_needed"
                            if item["kind"] == "request_missing_field"
                            else "addressed",
                            "evidence_ids": list(item["evidence_ids"]),
                            "referenced_product_ids": [],
                            "used_memory_ids": [],
                        }
                        for item in payload["answer_obligations"]
                    ],
                }
            if schema_name == "answer_claim_verifier_v1":
                payload = json.loads(user_prompt)
                if "I can help with verified tennis-store" in payload["answer"]:
                    return {
                        "decision": "rewrite_safe",
                        "findings": [
                            {
                                "code": "verified_product_evidence_not_consumed",
                                "source_span": "I can help with verified tennis-store products, orders, delivery, and after-sales questions.",
                            }
                        ],
                    }
                return {"decision": "allow", "findings": []}
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("phase37-generic-product-workflow")
    workflow = TennisWorkflowAgent(
        llm=GenericSynthesisLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(
            catalog_repository=CatalogRepository(),
            span_recorder=recorder,
        ),
        span_recorder=recorder,
    )

    response = workflow.run(
        "I am a beginner weekend player on hard courts. Recommend an easy racket for quick doubles exchanges.",
        user_id="benchmark-user",
        session_id="phase37-generic-product-workflow",
        locale="en",
    )

    assert response.route == "product_recommendation"
    assert response.answer.startswith("I recommend ")
    assert "I can help with verified tennis-store" not in response.answer
    assert response.metadata["quality_gate"]["decision"] == "rewrite_safe"
    assert response.metadata["quality_gate"]["final_decision"] == "allow"
