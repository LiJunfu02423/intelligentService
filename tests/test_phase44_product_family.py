from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from core.llm_client import FakeLLMClient
from mcp.catalog_repository import CatalogRepository
from mcp.knowledge_base import KnowledgeBase
from mcp.product_family_retriever import (
    ProductFamilyRetriever,
    SemanticSearchResult,
)
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder


CASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "cases"
    / "component_isolation"
    / "product_family_recommendation.jsonl"
)


def _cases() -> list[dict]:
    return [json.loads(line) for line in CASE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


class FixedRecommendationRouteLLM(FakeLLMClient):
    """Keeps the test focused on the downstream family-candidate contract."""

    def __init__(self, message: str, slots: dict, span_recorder: SpanRecorder):
        super().__init__(span_recorder=span_recorder)
        self.message = message
        self.slots = dict(slots)

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        if schema_name == "route_plan_v2":
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "execution_routes": ["product_recommendation"],
                "intent_units": [
                    {
                        "source_span": self.message,
                        "route": "product_recommendation",
                        "execution_required": True,
                    }
                ],
                "slots": self.slots,
                "slots_by_route": {"product_recommendation": self.slots},
                "action": "answer_with_evidence",
                "risk_flags": [],
                "confidence": 0.95,
                "urgency": "normal",
                "mixed_intent": False,
                "policy_reason": None,
                "route_reason": "phase44 contract fixture",
                "handoff_reason": None,
                "clarification": None,
            }
        return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)


class ContractSemanticIndex:
    """Avoid loading the production model in a workflow-boundary contract test."""

    def search(self, query, *, limit):
        del query, limit
        return SemanticSearchResult([], reason="semantic_index_contract_fixture")


@pytest.mark.parametrize("case", _cases(), ids=lambda case: case["case_id"])
def test_recommendation_decision_stays_within_fused_product_families(case):
    slots = {
        key: case[key]
        for key in ("category", "brand", "skill_level", "budget", "budget_currency")
        if case.get(key) is not None
    }
    recorder = SpanRecorder(f"phase44-{case['case_id']}")
    llm = FixedRecommendationRouteLLM(case["query"], slots, recorder)
    catalog = CatalogRepository()
    retrieval = KnowledgeBase(use_chroma=False, configured_backend="jsonl").for_request(
        llm,
        rewrite_enabled=True,
        rerank_enabled=True,
    )
    retriever = ProductFamilyRetriever.from_runtime(
        catalog_repository=catalog,
        lexical_retrieval=retrieval,
        semantic_index=ContractSemanticIndex(),
    )
    manager = MCPToolManager.with_default_tools(
        catalog_repository=catalog,
        product_family_retriever=retriever,
    ).for_request(recorder, llm=llm, retrieval=retrieval)

    response = TennisWorkflowAgent(
        llm=llm,
        tool_manager=manager,
        span_recorder=recorder,
        retrieval=retrieval,
    ).run(
        message=case["query"],
        user_id="phase44-contract",
        session_id=case["case_id"],
        locale="zh",
    )

    assert response.route == "product_recommendation"
    assert response.metadata["executed_routes"] == ["product_recommendation"]
    synthesis = response.metadata["business_agents"]["executed"][0]["answer_synthesis"]
    search = next(item for item in response.tool_results if item.tool_name == "product_search")
    products = [item for item in search.data["products"] if isinstance(item, dict)]
    candidate_ids = {str(item["product_id"]) for item in products}
    candidate_families = {str(item["family_id"]) for item in products}
    trace = search.data["product_family_retrieval"]
    fused_families = set(trace["merge"]["candidate_family_ids"])
    rerank = trace["rerank"]
    decision = synthesis["recommendation_decision"]

    assert len(trace["channels"]) == 3
    assert {item["channel"] for item in trace["channels"]} == {"constraint", "lexical", "semantic"}
    assert candidate_families <= fused_families
    assert set(rerank["output_product_ids"]) == candidate_ids
    assert decision["primary_product_id"] in candidate_ids
    assert search.data["selected_product_id"] == decision["primary_product_id"]
    assert rerank["selected_product_id"] == decision["primary_product_id"]
    assert all(
        evidence.source_id in candidate_ids
        for evidence in search.evidence
        if evidence.claim_type == "product_fact"
    )
    assert all(
        item.data.get("product_id") == decision["primary_product_id"]
        for item in response.tool_results
        if item.tool_name == "inventory_lookup" and item.status == "ok"
    )
