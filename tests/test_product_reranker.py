import json

from agent.workflow.product_reranker import ProductCandidateReranker
from agent.workflow.business_agents import BusinessAgentRegistry
from mcp.catalog_repository import CatalogRepository
from mcp.product_family_retriever import ProductFamilySearchResult
from mcp.repositories import JSONLCommerceRepository
from mcp.tool_manager import MCPToolManager


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_product_candidate_reranker_uses_structured_llm_order_for_catalog_candidates():
    class RerankLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "product_candidate_rerank_v1"
            payload = json.loads(user_prompt)
            assert [item["product_id"] for item in payload["candidates"]] == ["racket-a", "racket-b"]
            return {"ranked_product_ids": ["racket-b", "racket-a"]}

    ranked = ProductCandidateReranker(RerankLLM()).rerank(
        message="I am an intermediate player returning to tennis and want a comfortable racket.",
        slots={"category": "racket", "skill_level": "intermediate"},
        candidates=[
            {"product_id": "racket-a", "display_name": "Control A", "summary": "Control frame"},
            {"product_id": "racket-b", "display_name": "Comfort B", "summary": "Comfort frame"},
        ],
    )

    assert [item["product_id"] for item in ranked] == ["racket-b", "racket-a"]


def test_recommendation_agent_uses_llm_reranked_candidate_for_live_lookup(tmp_path):
    catalog_path = tmp_path / "products.jsonl"
    _write_jsonl(
        catalog_path,
        [
            {
                "product_id": "racket-a",
                "display_name": "Control A",
                "category": "racket",
                "brand": "Test",
                "series": "Control",
                "model": "A",
                "release_family": "current",
                "summary": "Control-oriented frame.",
                "store_price_usd": 200,
                "updated_at": "2026-04-08",
            },
            {
                "product_id": "racket-b",
                "display_name": "Comfort B",
                "category": "racket",
                "brand": "Test",
                "series": "Comfort",
                "model": "B",
                "release_family": "current",
                "summary": "Comfort-oriented frame for returning players.",
                "store_price_usd": 200,
                "updated_at": "2026-04-08",
            },
        ],
    )
    commerce_dir = tmp_path / "commerce"
    commerce_dir.mkdir()
    for name in ["products", "prices", "inventory", "orders", "logistics", "policies"]:
        _write_jsonl(commerce_dir / f"{name}.jsonl", [])

    class RerankAndSynthesisLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "product_candidate_rerank_v1":
                return {"ranked_product_ids": ["racket-b", "racket-a"]}
            if schema_name == "recommendation_decision_v2":
                return {
                    "user_constraints": [],
                    "candidate_evaluations": [
                        {
                            "product_id": "racket-b",
                            "satisfies": [],
                            "tradeoffs": ["适合回归网球后的舒适需求"],
                            "evidence_ids": ["racket-b"],
                        },
                        {
                            "product_id": "racket-a",
                            "satisfies": [],
                            "tradeoffs": ["更偏控制"],
                            "evidence_ids": ["racket-a"],
                        },
                    ],
                    "primary_product_id": "racket-b",
                    "alternative_product_ids": ["racket-a"],
                    "clarification_needed": [],
                    "decision_reason": "候选资料支持舒适取向。",
                }
            assert schema_name == "answer_synthesis_v3"
            payload = json.loads(user_prompt)
            decision = payload["recommendation_decision_contract"]
            assert decision["decision"]["primary_product_id"] == "racket-b"
            assert decision["alternative_candidates"][0]["product_id"] == "racket-a"
            result = {
                "answer": "推荐 Comfort B。",
                "handoff_required": False,
                "used_evidence_ids": ["racket-b"],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "referenced_product_ids": ["racket-b", "racket-a"],
            }
            result["obligation_coverage"] = [
                {
                    "obligation_id": item["id"],
                    "status": "addressed",
                    "evidence_ids": list(item["evidence_ids"]),
                    "referenced_product_ids": ["racket-b", "racket-a"],
                    "used_memory_ids": [],
                }
                for item in payload["answer_obligations"]
            ]
            return result

    class TwoFamilyRetriever:
        def search(self, query, **kwargs):
            return ProductFamilySearchResult(
                products=[
                    {
                        "product_id": "racket-a",
                        "family_id": "family-control",
                        "variant_product_ids": ["racket-a"],
                        "display_name": "Control A",
                        "category": "racket",
                        "brand": "Test",
                        "summary": "Control-oriented frame.",
                    },
                    {
                        "product_id": "racket-b",
                        "family_id": "family-comfort",
                        "variant_product_ids": ["racket-b"],
                        "display_name": "Comfort B",
                        "category": "racket",
                        "brand": "Test",
                        "summary": "Comfort-oriented frame for returning players.",
                    },
                ],
                trace={
                    "channels": [
                        {"channel": "constraint", "status": "ok", "candidates": []},
                        {"channel": "lexical", "status": "ok", "candidates": []},
                        {"channel": "semantic", "status": "ok", "candidates": []},
                    ],
                    "merge": {"candidate_family_ids": ["family-control", "family-comfort"]},
                    "rerank": {"enabled": False, "input_family_ids": ["family-control", "family-comfort"]},
                },
            )

    raw_manager = MCPToolManager.with_default_tools(
        repository=JSONLCommerceRepository(commerce_dir),
        catalog_repository=CatalogRepository(catalog_path),
        product_family_retriever=TwoFamilyRetriever(),
    )

    class RecordingManager:
        def __init__(self, manager):
            self.manager = manager
            self.calls = []

        def call(self, tool_name, arguments):
            self.calls.append((tool_name, dict(arguments)))
            return self.manager.call(tool_name, arguments)

    manager = RecordingManager(raw_manager)
    registry = BusinessAgentRegistry.default()
    registry.llm = RerankAndSynthesisLLM()

    result = registry.run(
        "product_recommendation",
        slots={"category": "racket"},
        tool_manager=manager,
        message="Recommend a racket.",
        user_id="user-123",
        locale="en",
    )

    search = next(item for item in result.tool_results if item.tool_name == "product_search")
    assert search.data["selected_product_id"] == "racket-b"
    assert ("inventory_lookup", {"product_id": "racket-b"}) in manager.calls
    decision = result.answer_synthesis["recommendation_decision"]
    assert decision["primary_product_id"] == "racket-b"
    family_trace = result.answer_synthesis["product_family_retrieval"]
    assert family_trace["rerank"] == {
        "enabled": True,
        "mode": "llm_structured",
        "input_family_ids": ["family-control", "family-comfort"],
        "input_product_ids": ["racket-a", "racket-b"],
        "output_product_ids": ["racket-b", "racket-a"],
        "selected_product_id": "racket-b",
    }
