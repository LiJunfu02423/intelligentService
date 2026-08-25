import json

import pytest

from agent.workflow.answer_artifact import (
    AnswerArtifact,
    AnswerArtifactViolation,
    validate_quality_gate_repair,
)
from agent.workflow.business_agents import BusinessAgentRegistry
from agent.workflow.answer_synthesis import AnswerSynthesisInput, LLMAnswerSynthesisAgent
from agent.workflow.evidence_bundle import EvidenceBundle
from api.schemas import AnswerClaim, Evidence, ToolResult
from core.llm_client import FakeLLMClient, LLMServiceUnavailable
from evaluation.benchmark_adapter import BenchmarkAdapter, BenchmarkCase
from mcp.tool_manager import MCPToolManager


def _product_search(*, with_evidence: bool = True) -> ToolResult:
    product = {
        "product_id": "racket-bundle-1",
        "display_name": "Bundle 100",
        "category": "racket",
        "fit": ["beginner"],
    }
    return ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={"products": [product], "selected_product_id": product["product_id"]},
        evidence=(
            [Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)]
            if with_evidence
            else []
        ),
    )


def test_evidence_bundle_groups_same_source_id_by_claim_type_and_product():
    bundle = EvidenceBundle.from_evidence(
        [
            Evidence(
                claim_type="product_fact",
                source_id="racket-bundle-1",
                value={"product_id": "racket-bundle-1", "display_name": "Bundle 100"},
            ),
            Evidence(
                claim_type="price",
                source_id="racket-bundle-1",
                value={"product_id": "racket-bundle-1", "price": 999, "currency": "USD"},
            ),
        ]
    )

    assert bundle.product_ids == ("racket-bundle-1",)
    assert bundle.claim_types_for("racket-bundle-1") == ("price", "product_fact")
    payload = bundle.to_prompt_payload()
    assert payload["by_product"]["racket-bundle-1"]["claim_types"] == ["price", "product_fact"]
    assert payload["evidence_ids"] == ["racket-bundle-1"]


def test_answer_synthesis_prompt_contains_typed_evidence_bundle():
    class CapturingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert "claims.evidence_ids" in system_prompt
            assert "used_evidence_ids" in system_prompt
            payload = json.loads(user_prompt)
            assert payload["evidence_bundle"]["by_product"]["racket-bundle-1"]["claim_types"] == [
                "product_fact"
            ]
            return {
                "answer": "Bundle 100 有已核验的商品事实。",
                "handoff_required": False,
                "used_evidence_ids": ["racket-bundle-1"],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "referenced_product_ids": ["racket-bundle-1"],
                "claims": [
                    {
                        "claim_type": "product_fact",
                        "polarity": "affirm",
                        "evidence_ids": ["racket-bundle-1"],
                        "text": "Bundle 100 有已核验的商品事实",
                    }
                ],
                "obligation_coverage": [],
            }

    evidence = _product_search().evidence
    output = LLMAnswerSynthesisAgent(CapturingLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="请介绍 Bundle 100",
            route="product_qa",
            action="answer_with_evidence",
            risk_flags=[],
            slots={},
            tool_results=[_product_search()],
            evidence=evidence,
            memory_items=[],
            domain_sop="",
            locale="zh",
        )
    )

    assert output.used_evidence_ids == ["racket-bundle-1"]


def test_catalog_store_price_is_not_exposed_as_verified_price_without_price_evidence():
    product = {
        "product_id": "racket-bundle-1",
        "display_name": "Bundle 100",
        "category": "racket",
        "store_price_usd": 999,
    }
    search = ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={"products": [product], "selected_product_id": product["product_id"]},
        evidence=[Evidence(claim_type="product_fact", source_id=product["product_id"], value=product)],
    )
    payload = AnswerSynthesisInput(
        user_message="推荐一支球拍",
        route="product_recommendation",
        action="answer_with_evidence",
        risk_flags=[],
        slots={},
        tool_results=[search],
        evidence=search.evidence,
        memory_items=[],
        domain_sop="",
        locale="zh",
    ).to_prompt_payload()

    candidate = payload["recommendation_decision_contract"]["selected_candidate"]
    assert "store_price_usd" not in candidate["verified_fields"]


def test_recommendation_candidate_exposes_evidence_by_claim_type():
    product = {
        "product_id": "racket-bundle-1",
        "display_name": "Bundle 100",
        "category": "racket",
    }
    search = ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={"products": [product], "selected_product_id": product["product_id"]},
        evidence=[Evidence(claim_type="product_fact", source_id="catalog:racket-bundle-1", value=product)],
    )
    price = ToolResult(
        tool_name="price_lookup",
        source_system="pricing",
        status="ok",
        data={"product_id": product["product_id"], "price": 99, "currency": "USD"},
        evidence=[Evidence(claim_type="price", source_id="pricing:racket-bundle-1", value={"product_id": product["product_id"], "price": 99})],
    )
    payload = AnswerSynthesisInput(
        user_message="推荐一支球拍",
        route="product_recommendation",
        action="answer_with_evidence",
        risk_flags=[],
        slots={},
        tool_results=[search, price],
        evidence=[*search.evidence, *price.evidence],
        memory_items=[],
        domain_sop="",
        locale="zh",
    ).to_prompt_payload()

    candidate = payload["recommendation_decision_contract"]["selected_candidate"]
    assert candidate["evidence_by_claim_type"] == {
        "price": ["pricing:racket-bundle-1"],
        "product_fact": ["catalog:racket-bundle-1"],
    }


def test_recommendation_artifact_accepts_independent_product_and_evidence_ids():
    product = {
        "product_id": "racket-bundle-1",
        "display_name": "Bundle 100",
        "category": "racket",
    }
    artifact = AnswerArtifact.from_business_result(
        route="product_recommendation",
        answer_text="推荐 Bundle 100。",
        handoff_required=False,
        answer_synthesis={"used_evidence_ids": ["catalog:racket-bundle-1"], "referenced_product_ids": [product["product_id"]]},
        tool_results=[
            ToolResult(
                tool_name="product_search",
                source_system="product_catalog",
                status="ok",
                data={"products": [product], "selected_product_id": product["product_id"]},
                evidence=[Evidence(claim_type="product_fact", source_id="catalog:racket-bundle-1", value=product)],
            )
        ],
        catalog_resolution={},
        after_sales_review_state=None,
        locale="zh",
    )

    assert artifact.recommendation_candidates[0].evidence_ids == ("catalog:racket-bundle-1",)


def test_recommendation_candidate_without_product_fact_evidence_is_rejected():
    with pytest.raises(AnswerArtifactViolation, match="recommendation_product_fact_evidence_missing"):
        AnswerArtifact.from_business_result(
            route="product_recommendation",
            answer_text="推荐 Bundle 100。",
            handoff_required=False,
            answer_synthesis={
                "used_evidence_ids": [],
                "referenced_product_ids": ["racket-bundle-1"],
                "claims": [],
                "product_candidate_rerank": {
                    "candidate_product_ids": ["racket-bundle-1"],
                    "selected_product_id": "racket-bundle-1",
                },
            },
            tool_results=[_product_search(with_evidence=False)],
            catalog_resolution={},
            after_sales_review_state=None,
            locale="zh",
        )


def test_quality_gate_repair_requires_claim_evidence_to_be_consumed():
    artifact = AnswerArtifact(
        route="product_qa",
        answer_text="原始答案",
        handoff_required=False,
        source="business_agent",
        evidence_ids=("product-1",),
        claims=(),
    )
    output = type(
        "RepairOutput",
        (),
        {
            "used_evidence_ids": [],
            "claims": [
                AnswerClaim(
                    claim_type="product_fact",
                    polarity="affirm",
                    evidence_ids=["product-1"],
                    text="商品事实",
                )
            ],
            "referenced_product_ids": [],
            "used_memory_ids": [],
            "handoff_required": False,
        },
    )()

    with pytest.raises(AnswerArtifactViolation, match="quality_gate_repair_evidence_boundary"):
        validate_quality_gate_repair(artifact, output, handoff_required_floor=False)


def test_quality_gate_failure_record_preserves_route_diagnostics():
    case = BenchmarkCase(
        case_id="diagnostic-case",
        turns=[{"role": "user", "content": "推荐一支网球拍"}],
        expected={"route": "product_recommendation"},
    )

    class FailedRunner:
        def chat(self, message, user_id="user-123", session_id=None):
            raise LLMServiceUnavailable(
                "quality_gate_repair_failed",
                metadata={
                    "retryable": False,
                    "failure_kind": "quality_gate_rejected",
                    "quality_gate_reasons": ["missing_evidence"],
                    "route_diagnostics": {
                        "actual_route": "product_recommendation",
                        "action": "answer_with_evidence",
                        "executed_routes": ["product_recommendation"],
                    },
                },
            )

    record = BenchmarkAdapter(FailedRunner()).run_cases([case])["failure_examples"][0]
    assert record["actual"]["route"] == "product_recommendation"


def test_answer_artifact_contract_failure_is_not_misclassified_as_llm_outage(monkeypatch):
    def reject_artifact(*args, **kwargs):
        raise AnswerArtifactViolation("recommendation_product_fact_evidence_missing")

    monkeypatch.setattr(
        "agent.workflow.business_agents.AnswerArtifact.from_business_result",
        reject_artifact,
    )
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()

    with pytest.raises(AnswerArtifactViolation, match="recommendation_product_fact_evidence_missing"):
        registry.run(
            "product_qa",
            slots={"category": "racket"},
            tool_manager=MCPToolManager.with_default_tools(),
            message="这款球拍适合谁？",
            user_id="user-123",
            locale="zh",
        )


def test_answer_artifact_contract_failure_does_not_fail_over_to_sibling_agent():
    from agent.workflow.business_agents import BusinessAgent

    first = BusinessAgent(route="product_qa", handler=lambda *args: [])
    backup = BusinessAgent(route="product_qa", handler=lambda *args: [])
    calls: list[str] = []

    def fail_first(*args, **kwargs):
        calls.append("first")
        raise AnswerArtifactViolation("recommendation_product_fact_evidence_missing")

    def run_backup(*args, **kwargs):
        calls.append("backup")
        raise AssertionError("contract failures must not trigger pool failover")

    first.handle = fail_first
    backup.handle = run_backup
    registry = BusinessAgentRegistry({"product_qa": first})
    registry.register_agent("product_qa", backup, agent_id="product-qa-backup")

    with pytest.raises(AnswerArtifactViolation, match="recommendation_product_fact_evidence_missing"):
        registry.run(
            "product_qa",
            slots={},
            tool_manager=MCPToolManager.with_default_tools(),
            message="商品信息",
            user_id="user-123",
            locale="zh",
        )

    assert calls == ["first"]
