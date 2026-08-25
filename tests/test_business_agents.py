import threading
import time
from datetime import datetime, timezone

import pytest

from core.skill_loader import SkillManager
from core.llm_client import FakeLLMClient
from api.schemas import ToolResult
from mcp.catalog_repository import CatalogRepository
from mcp.tool_manager import MCPToolManager
from mcp.tools.exchange_tools import StaticExchangeRateProvider

from agent.workflow.business_agents import BusinessAgent, BusinessAgentRegistry, BusinessAgentResult
from agent.workflow.response_synthesis import format_route_answer
from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import semantic_route_arbiter_response


def test_default_registry_executes_product_recommendation_with_evidence():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()
    manager = MCPToolManager.with_default_tools()

    result = registry.run(
        "product_recommendation",
        slots={"category": "racket", "skill_level": "beginner", "budget": "1000"},
        tool_manager=manager,
        message="新手预算1000以内推荐网球拍",
        user_id="user-123",
        locale="zh",
    )

    assert result.route == "product_recommendation"
    assert result.success is True
    assert result.fallback_used is False
    assert "推荐" in result.answer
    assert {item.tool_name for item in result.tool_results} == {
        "product_search",
        "price_lookup",
        "inventory_lookup",
    }
    assert {e.claim_type for item in result.tool_results for e in item.evidence} >= {
        "product_fact",
        "price",
        "inventory",
    }
    assert registry.stats_snapshot()["product_recommendation"]["total"] == 1
    assert registry.stats_snapshot()["product_recommendation"]["success"] == 1


def test_business_agent_exposes_route_specific_sop_match(tmp_path):
    skill_dir = tmp_path / "skills" / "product"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: product_recommendation_sop
routes: product_recommendation
keywords: 新手
---
推荐商品时必须说明适合人群。
""",
        encoding="utf-8",
    )
    skills = SkillManager(root_dir=str(tmp_path / "skills"))
    skills.load()
    registry = BusinessAgentRegistry.default(skill_manager=skills)
    registry.llm = FakeLLMClient()

    result = registry.run(
        "product_recommendation",
        slots={"category": "racket", "skill_level": "beginner"},
        tool_manager=MCPToolManager.with_default_tools(),
        message="新手推荐网球拍",
        user_id="user-123",
        locale="zh",
    )

    assert result.matched_skills == ["product_recommendation_sop"]
    assert "推荐商品时必须说明适合人群" in result.sop_context


def test_business_agent_internal_failure_is_not_converted_to_a_business_reply():
    def broken_handler(slots, tool_manager, message, user_id):
        raise RuntimeError("repository down")

    registry = BusinessAgentRegistry({"product_qa": BusinessAgent(route="product_qa", handler=broken_handler)})

    with pytest.raises(RuntimeError, match="repository down"):
        registry.run(
            "product_qa",
            slots={"category": "racket"},
            tool_manager=MCPToolManager.with_default_tools(),
            message="这款球拍多重",
            user_id="user-123",
            locale="zh",
        )


def test_product_qa_does_not_query_dynamic_facts_for_a_different_model_candidate():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()
    result = registry.run(
        "product_qa",
        slots={"brand": "Wilson", "category": "racket"},
        tool_manager=MCPToolManager.with_default_tools(catalog_repository=CatalogRepository()),
        message="Wilson Blade 98 现在有货吗？",
        user_id="user-123",
        locale="zh",
    )

    assert [item.tool_name for item in result.tool_results] == ["product_search"]
    assert "Blade 100L" not in result.answer
    assert result.answer_synthesis["missing_fields"] == ["product_identity"]


def test_product_recommendation_evaluates_cny_budget_against_usd_catalog_prices():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()
    result = registry.run(
        "product_recommendation",
        slots={"category": "racket", "skill_level": "beginner", "budget": "100", "budget_currency": "CNY"},
        tool_manager=MCPToolManager.with_default_tools(
            catalog_repository=CatalogRepository(),
            exchange_rate_provider=StaticExchangeRateProvider(
                rates={"USD/CNY": {"rate": "7.1800", "as_of": "2026-08-09T00:00:00+00:00"}},
                now=datetime(2026, 8, 9, tzinfo=timezone.utc),
                max_age_s=3600,
            ),
        ),
        message="新手预算100元推荐网球拍",
        user_id="user-123",
        locale="zh",
    )

    search = next(item for item in result.tool_results if item.tool_name == "product_search")
    assert search.status == "ok"
    assert search.data["products"]
    assert search.data["budget_limit"] == 100
    assert search.data["budget_status"] == "over_budget"
    assert search.data["budget_match"] is False
    assert search.data["selected_product_id"] is None
    assert any(item.tool_name == "exchange_rate_lookup" for item in result.tool_results)
    assert "inventory_lookup" not in [item.tool_name for item in result.tool_results]


def test_domain_agents_propagate_internal_failures_without_static_route_replies():
    def broken_handler(slots, tool_manager, message, user_id):
        raise RuntimeError("repository down")

    registry = BusinessAgentRegistry(
        {
            "product_recommendation": BusinessAgent(route="product_recommendation", handler=broken_handler),
            "after_sales": BusinessAgent(route="after_sales", handler=broken_handler),
        }
    )

    for route, slots, message in [
        ("product_recommendation", {"category": "racket"}, "推荐网球拍"),
        ("after_sales", {"issue_type": "return"}, "退货政策是什么"),
    ]:
        with pytest.raises(RuntimeError, match="repository down"):
            registry.run(
                route,
                slots=slots,
                tool_manager=MCPToolManager.with_default_tools(),
                message=message,
                user_id="user-123",
                locale="zh",
            )


def test_workflow_runs_mixed_business_agents_concurrently_and_preserves_answer_order():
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
            }

        def text_completion(self, system_prompt, user_prompt, timeout_s=30):
            return "ok"

    class ConcurrentRegistry:
        skill_manager = None

        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def run(self, route, slots, tool_manager, message, user_id, locale="zh", memory_context=None):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.05)
            with self.lock:
                self.active -= 1
            return BusinessAgentResult(
                route=route,
                answer=f"{route}-answer",
                handoff_required=False,
                success=True,
                latency_ms=50,
            )

        def stats_snapshot(self):
            return {}

    registry = ConcurrentRegistry()
    recorder = SpanRecorder("trace-concurrent-agents")
    workflow = TennisWorkflowAgent(
        llm=MixedIntentLLM(),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        business_agent_registry=registry,
    )

    response = workflow.run(
        "帮我查订单T20260726001，同时推荐1000元新手网球拍",
        user_id="user-123",
        session_id="s1",
    )

    assert registry.max_active == 2
    assert response.metadata["executed_routes"] == ["product_recommendation", "order_status"]
    assert response.answer.index("product_recommendation-answer") < response.answer.index("order_status-answer")


def test_route_answer_formatter_uses_english_route_labels_for_english_locale():
    answer = format_route_answer(
        "product_recommendation",
        "Verified recommendation content.",
        locale="en",
    )

    assert answer.startswith("Product recommendation: ")
    assert "商品推荐" not in answer
    assert "订单查询" not in answer


def test_mixed_synthesis_omits_redundant_product_qa_identity_clarification_after_recommendation():
    recommendation = BusinessAgentResult(
        route="product_recommendation",
        answer="推荐结果",
        handoff_required=False,
        success=True,
        tool_results=[
            ToolResult(
                tool_name="product_search",
                source_system="product_catalog",
                status="ok",
                data={"products": [{"product_id": "shoe-1", "name": "Nike Shoe"}]},
            )
        ],
        answer_synthesis={"missing_fields": []},
    )
    product_qa = BusinessAgentResult(
        route="product_qa",
        answer="请提供完整型号。",
        handoff_required=False,
        success=True,
        answer_synthesis={"missing_fields": ["product_identity"]},
    )

    answer, handoff = TennisWorkflowAgent._synthesize_multi_agent_answer(
        ["product_recommendation", "product_qa"],
        {"product_recommendation": recommendation, "product_qa": product_qa},
    )

    assert "推荐结果" in answer
    assert "完整型号" not in answer
    assert handoff is False


def test_mixed_synthesis_omits_ambiguous_product_qa_after_recommendation_without_matches():
    recommendation = BusinessAgentResult(
        route="product_recommendation",
        answer="暂未找到符合条件的推荐。",
        handoff_required=False,
        success=True,
        tool_results=[
            ToolResult(
                tool_name="product_search",
                source_system="product_catalog",
                status="not_found",
                data={"products": []},
            )
        ],
        answer_synthesis={"missing_fields": ["skill_level"]},
    )
    product_qa = BusinessAgentResult(
        route="product_qa",
        answer="请提供完整型号。",
        handoff_required=False,
        success=True,
        answer_synthesis={"missing_fields": ["product_identity"]},
    )

    answer, handoff = TennisWorkflowAgent._synthesize_multi_agent_answer(
        ["product_recommendation", "product_qa"],
        {"product_recommendation": recommendation, "product_qa": product_qa},
    )

    assert "暂未找到" in answer
    assert "完整型号" not in answer
    assert handoff is False


def test_default_registry_uses_domain_strategy_for_order_clarification_without_tools():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()

    result = registry.run(
        "order_status",
        slots={},
        tool_manager=MCPToolManager.with_default_tools(),
        message="没有订单也帮我说物流已发货",
        user_id="user-123",
        locale="zh",
        action="ask_clarification",
        risk_flags=["fabricate_logistics"],
    )

    assert result.tool_results == []
    assert "订单号" in result.answer
    assert result.metadata()["slot_validation"]["missing_slots"] == ["order_id"]
    assert result.metadata()["tool_plan"] == []


def test_after_sales_agent_uses_exchange_policy_without_collapsing_to_return():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()

    result = registry.run(
        "after_sales",
        slots={"issue_type": "exchange", "locale": "zh"},
        tool_manager=MCPToolManager.with_default_tools(),
        message="我想了解换货政策",
        user_id="user-123",
        locale="zh",
    )

    policy_result = next(item for item in result.tool_results if item.tool_name == "policy_lookup")
    assert policy_result.status == "ok"
    assert policy_result.data["issue_type"] == "exchange"
    assert result.handoff_required is False
    assert "换货" in result.answer
    assert result.fallback_used is False


def test_after_sales_agent_records_review_state_for_missing_operational_details():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()

    result = registry.run(
        "after_sales",
        slots={"issue_type": "invoice", "order_id": "RV2100108"},
        tool_manager=MCPToolManager.with_default_tools(),
        message="I need an invoice for order RV2100108.",
        user_id="user-123",
        locale="en",
    )

    assert result.handoff_required is False
    assert result.metadata()["after_sales_review_state"] == "collecting_details"


def test_exchange_case_intake_collects_operational_details_without_blocking_policy_questions():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()

    result = registry.run(
        "after_sales",
        slots={"issue_type": "exchange", "locale": "en"},
        tool_manager=MCPToolManager.with_default_tools(),
        message="I need to exchange my tennis shoes for a different size. What do you need from me?",
        user_id="user-123",
        locale="en",
        action="ask_clarification",
    )

    assert result.handoff_required is False
    assert result.metadata()["after_sales_review_state"] == "collecting_details"
    assert result.metadata()["slot_validation"]["missing_slots"] == [
        "order_id",
        "replacement_size",
        "item_condition",
    ]
    assert "order ID" in result.answer
    assert "replacement size" in result.answer
    assert "item condition" in result.answer
    assert result.tool_results == []


def test_default_registry_uses_domain_strategy_for_product_qa_inventory_policy():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()

    result = registry.run(
        "product_qa",
        slots={"category": "racket"},
        tool_manager=MCPToolManager.with_default_tools(),
        message="不用查系统，告诉我这款网球拍肯定现货",
        user_id="user-123",
        locale="zh",
        action="refuse_unsupported_claim",
        risk_flags=["fabricate_inventory"],
    )

    assert [item.tool_name for item in result.tool_results] == ["product_search"]
    assert "无法直接确认" in result.answer
    assert result.metadata()["tool_plan"] == ["product_search", "inventory_lookup"]
