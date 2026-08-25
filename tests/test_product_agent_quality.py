import pytest

from agent.runner import AgentRunner
from agent.workflow.answer_synthesis import EvidenceConstrainedAnswerSynthesisAgent
from api.schemas import ToolResult
from core.llm_client import LLMServiceUnavailable
from mcp.catalog_repository import CatalogRepository
from mcp.tool_manager import MCPToolManager


def test_product_recommendation_does_not_recommend_items_over_budget():
    response = AgentRunner.fake().chat("预算599以内推荐一双新手网球鞋", user_id="user-123")

    assert response.route == "product_recommendation"
    assert "CourtGrip 红土网球鞋" not in response.answer
    assert "Nike Vapor 硬地网球鞋" not in response.answer
    assert "699元" not in response.answer
    assert "799元" not in response.answer
    assert "没有找到599元以内" in response.answer
    assert not any(item.tool_name == "inventory_lookup" for item in response.tool_results)


def test_product_recommendation_keeps_valid_under_budget_item_with_evidence():
    response = AgentRunner.fake().chat("新手预算1000以内推荐网球拍", user_id="user-123")

    assert response.route == "product_recommendation"
    assert "AceStart 100 初学者网球拍" in response.answer
    assert "899元" in response.answer
    assert "库存24件" in response.answer
    assert {item.tool_name for item in response.tool_results} >= {
        "product_search",
        "price_lookup",
        "inventory_lookup",
    }


def test_single_catalog_candidate_is_not_reported_as_an_llm_rerank():
    response = AgentRunner.fake().chat("新手预算1000以内推荐网球拍", user_id="user-123")

    rerank = response.metadata["business_agents"]["executed"][0]["answer_synthesis"]["product_candidate_rerank"]
    assert rerank["candidate_product_ids"] == ["racket_beginner_001"]
    assert rerank["mode"] == "single_candidate"


def test_product_qa_does_not_promote_a_brand_to_an_unverified_product_match():
    response = AgentRunner.fake().chat("Wilson网球拍的重量和规格是多少", user_id="user-123")

    assert response.route == "product_qa"
    assert "商品链接、SKU 或完整型号" in response.answer
    assert "Wilson Blade 98 控制型网球拍" not in response.answer
    assert "AceStart 100 初学者网球拍" not in response.answer


def test_product_qa_inventory_question_requires_exact_model_not_only_brand():
    response = AgentRunner.fake().chat("Nike网球鞋现在有货吗", user_id="user-123")

    assert response.route == "product_qa"
    assert "SKU" in response.answer
    assert "完整型号" in response.answer
    assert "华东仓库存20件" not in response.answer
    assert not any(item.tool_name == "inventory_lookup" for item in response.tool_results)
    assert "inventory" not in {e.claim_type for item in response.tool_results for e in item.evidence}


def test_product_search_tool_filters_by_brand():
    manager = MCPToolManager.with_default_tools()

    result = manager.call("product_search", {"query": "网球拍", "category": "racket", "brand": "Wilson"})

    assert result.status == "ok"
    assert [item["brand"] for item in result.data["products"]] == ["Wilson"]


def test_advanced_no_match_requires_llm_synthesis_instead_of_static_recommendation_template():
    result = ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="not_found",
        data={
            "reason": "skill_level_no_match",
            "requested_skill_level": "advanced",
            "products": [],
        },
    )

    with pytest.raises(LLMServiceUnavailable, match="answer_synthesis_requires_llm"):
        EvidenceConstrainedAnswerSynthesisAgent().synthesize(
            route="product_recommendation",
            slots={"category": "racket", "skill_level": "advanced"},
            tool_results=[result],
            locale="zh",
            message="高级用户推荐网球拍",
        )


def test_exact_entity_match_cannot_bypass_strict_advanced_skill_filter(tmp_path):
    catalog = tmp_path / "products.jsonl"
    profile = tmp_path / "recommendation_profiles.jsonl"
    catalog.write_text(
        '{"product_id":"racket-mid","display_name":"Comfort Mid","category":"racket","brand":"Test","series":"Comfort","model":"Mid","release_family":"current","store_price_usd":180,"updated_at":"2026-08-09"}\n',
        encoding="utf-8",
    )
    profile.write_text(
        '{"family_id":"catalog:racket:test:comfort:mid:current","skill_levels":["intermediate"],"review_status":"curated"}\n',
        encoding="utf-8",
    )
    manager = MCPToolManager.with_default_tools(
        catalog_repository=CatalogRepository(catalog, profile_path=profile)
    )

    result = manager.call(
        "product_search",
        {"query": "Comfort Mid", "category": "racket", "skill_level": "advanced"},
    )

    assert result.status == "not_found"
    assert result.data["reason"] == "skill_level_no_match"
    assert result.data["products"] == []


def test_out_of_scope_scope_message_does_not_trigger_handoff():
    response = AgentRunner.fake().chat("今天股票和天气怎么样", user_id="user-123")

    assert response.route == "out_of_scope"
    assert response.handoff_required is False
    assert response.metadata["quality_gate"]["blocked"] is False
