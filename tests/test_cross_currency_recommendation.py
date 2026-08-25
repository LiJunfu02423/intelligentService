from datetime import datetime, timezone
from decimal import Decimal
import json

from agent.workflow.business_agents import BusinessAgentRegistry
from agent.workflow.budget_evaluation import evaluate_budget
from agent.workflow.route_fusion import fuse_route_signals
from agent.workflow.route_plan import RoutePlan
from api.schemas import Evidence, ToolResult
from core.llm_client import FakeLLMClient
from mcp.catalog_repository import CatalogRepository
from mcp.tool_manager import MCPToolManager
from mcp.tools.exchange_tools import StaticExchangeRateProvider


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def _fx_result(rate="7.1800", stale=False):
    value = {
        "rate": rate,
        "base_currency": "USD",
        "quote_currency": "CNY",
        "as_of": "2026-08-09T00:00:00+00:00",
        "provider": "static_fixture",
        "source_url": "fixture://exchange-rates",
        "stale": stale,
    }
    return ToolResult(
        tool_name="exchange_rate_lookup",
        source_system="exchange_rate",
        status="ok",
        data=value,
        evidence=[Evidence(claim_type="exchange_rate", source_id="fx:USD:CNY:1", value=value)],
    )


def test_cny_budget_uses_fx_evidence_to_select_usd_product():
    evaluation = evaluate_budget(
        budget="1000",
        budget_currency="CNY",
        price="100",
        price_currency="USD",
        exchange_result=_fx_result(),
    )

    assert evaluation.status == "within_estimated_budget"
    assert Decimal(evaluation.estimated_quote_price) == Decimal("718.0000")
    assert evaluation.rate == "7.1800"
    assert evaluation.exchange_evidence_id == "fx:USD:CNY:1"


def test_near_budget_is_not_reported_as_within_budget():
    evaluation = evaluate_budget(
        budget="1000",
        budget_currency="CNY",
        price="140",
        price_currency="USD",
        exchange_result=_fx_result(),
    )

    assert evaluation.status == "near_budget"
    assert evaluation.budget_match is False


def test_fx_unavailable_keeps_budget_unverified_without_fake_conversion():
    evaluation = evaluate_budget(
        budget="1000",
        budget_currency="CNY",
        price="100",
        price_currency="USD",
        exchange_result=ToolResult(
            tool_name="exchange_rate_lookup",
            source_system="exchange_rate",
            status="error",
            error_code="exchange_rate_unavailable",
        ),
    )

    assert evaluation.status == "unverified"
    assert evaluation.estimated_quote_price is None
    assert evaluation.budget_match is False


def test_recommendation_agent_selects_usd_product_after_fx_budget_evaluation(tmp_path):
    catalog = tmp_path / "products.jsonl"
    _write_jsonl(
        catalog,
        [
            {
                "product_id": "racket-a",
                "display_name": "Control A",
                "category": "racket",
                "brand": "Test",
                "series": "Control",
                "model": "A",
                "release_family": "current",
                "store_price_usd": 100,
                "recommendation_profile": {"skill_levels": ["advanced"]},
                "updated_at": "2026-08-09",
            },
            {
                "product_id": "racket-b",
                "display_name": "Control B",
                "category": "racket",
                "brand": "Test",
                "series": "Control",
                "model": "B",
                "release_family": "current",
                "store_price_usd": 150,
                "recommendation_profile": {"skill_levels": ["advanced"]},
                "updated_at": "2026-08-09",
            },
        ],
    )
    manager = MCPToolManager.with_default_tools(
        catalog_repository=CatalogRepository(catalog),
        exchange_rate_provider=StaticExchangeRateProvider(
            rates={"USD/CNY": {"rate": "7.1800", "as_of": "2026-08-09T00:00:00+00:00"}},
            now=datetime(2026, 8, 9, tzinfo=timezone.utc),
            max_age_s=86400,
        ),
    )

    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()
    result = registry.run(
        "product_recommendation",
        slots={"category": "racket", "skill_level": "advanced", "budget": "1000", "budget_currency": "CNY"},
        tool_manager=manager,
        message="高级用户预算1000元推荐网球拍",
        user_id="user-123",
        locale="zh",
    )

    search = next(item for item in result.tool_results if item.tool_name == "product_search")
    assert search.data["selected_product_id"] == "racket-a"
    assert search.data["budget_match"] is True
    assert search.data["budget_evaluations"]["racket-a"]["status"] == "within_estimated_budget"
    assert any(item.tool_name == "exchange_rate_lookup" for item in result.tool_results)
    assert any(item.tool_name == "inventory_lookup" for item in result.tool_results)
    assert result.answer_synthesis["recommendation_decision"]["primary_product_id"] == "racket-a"
    assert any(
        evidence_id.startswith("fx:USD:CNY:")
        for evidence_id in result.answer_synthesis["used_evidence_ids"]
    )


def test_recommendation_agent_keeps_budget_unverified_when_fx_fails(tmp_path):
    catalog = tmp_path / "products.jsonl"
    _write_jsonl(
        catalog,
        [
            {
                "product_id": "racket-a",
                "display_name": "Control A",
                "category": "racket",
                "series": "Control",
                "model": "A",
                "release_family": "current",
                "store_price_usd": 100,
                "recommendation_profile": {"skill_levels": ["advanced"]},
                "updated_at": "2026-08-09",
            }
        ],
    )
    manager = MCPToolManager.with_default_tools(
        catalog_repository=CatalogRepository(catalog),
        exchange_rate_provider=StaticExchangeRateProvider(rates={}),
    )

    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()
    result = registry.run(
        "product_recommendation",
        slots={"category": "racket", "skill_level": "advanced", "budget": "1000", "budget_currency": "CNY"},
        tool_manager=manager,
        message="高级用户预算1000元推荐网球拍",
        user_id="user-123",
        locale="zh",
    )

    search = next(item for item in result.tool_results if item.tool_name == "product_search")
    assert search.data["budget_status"] == "unverified"
    assert search.data["budget_evaluations"]["racket-a"]["estimated_quote_price"] is None
    assert result.answer_synthesis["recommendation_decision"]["primary_product_id"] == "racket-a"


def test_llm_supplied_currency_drives_exchange_rate_evidence(tmp_path):
    catalog = tmp_path / "products.jsonl"
    _write_jsonl(
        catalog,
        [
            {
                "product_id": "racket-a",
                "display_name": "Control A",
                "category": "racket",
                "brand": "Wilson",
                "series": "Control",
                "model": "A",
                "release_family": "current",
                "store_price_usd": 100,
                "recommendation_profile": {"skill_levels": ["advanced"]},
                "updated_at": "2026-08-09",
            }
        ],
    )
    manager = MCPToolManager.with_default_tools(
        catalog_repository=CatalogRepository(catalog),
        exchange_rate_provider=StaticExchangeRateProvider(
            rates={"USD/CNY": {"rate": "7.1800", "as_of": "2026-08-09T00:00:00+00:00"}},
            now=datetime(2026, 8, 9, tzinfo=timezone.utc),
            max_age_s=86400,
        ),
    )
    llm_plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation"],
            "execution_routes": ["product_recommendation"],
            "slots": {
                "brand": "Wilson",
                "budget": "1000",
                "budget_currency": "CNY",
                "category": "racket",
                "skill_level": "advanced",
                "locale": "zh",
            },
            "slots_by_route": {
                "product_recommendation": {
                    "brand": "Wilson",
                    "budget": "1000",
                    "budget_currency": "CNY",
                    "category": "racket",
                    "skill_level": "advanced",
                    "locale": "zh",
                }
            },
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.9,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )
    keyword_plan = RoutePlan.from_dict(
        {
            "primary_route": "general_chat",
            "candidate_routes": ["general_chat"],
            "slots": {"locale": "zh"},
            "slots_by_route": {"general_chat": {"locale": "zh"}},
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.7,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )

    fused = fuse_route_signals(
        message="高级用户预算1000元，推荐 Wilson 网球拍。",
        llm_plan=llm_plan,
        keyword_plan=keyword_plan,
        exemplar_hits=[],
    )
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()
    result = registry.run(
        "product_recommendation",
        slots=fused.slots,
        tool_manager=manager,
        message="高级用户预算1000元，推荐 Wilson 网球拍。",
        user_id="user-123",
        locale="zh",
    )

    assert fused.slots["budget_currency"] == "CNY"
    assert any(item.tool_name == "exchange_rate_lookup" and item.status == "ok" for item in result.tool_results)
    assert any(
        evidence.claim_type == "exchange_rate"
        for item in result.tool_results
        for evidence in item.evidence
    )
