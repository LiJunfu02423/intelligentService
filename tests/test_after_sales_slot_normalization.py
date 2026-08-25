from agent.workflow.route_fusion import fuse_route_signals
from agent.workflow.route_plan import RoutePlan
from agent.workflow.slot_normalizer import normalize_route_plan_slots, normalize_slots_for_route
from agent.workflow.business_agents import BusinessAgentRegistry
from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from core.llm_client import FakeLLMClient
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import after_sales_semantic_resolver_response, semantic_route_arbiter_response


def test_after_sales_slot_normalizer_preserves_llm_semantic_value_without_mapping_or_raw_copy():
    raw_slots = {"issue_type": "换货", "locale": "zh"}

    assert normalize_slots_for_route("after_sales", raw_slots) == raw_slots


def test_route_plan_preserves_provider_aliases_and_budget_text_without_business_slot_repair():
    raw_slots = {"budget": "1000元", "product_type": "网球拍", "user_level": "新手"}
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation"],
            "slots": raw_slots,
            "slots_by_route": {"product_recommendation": dict(raw_slots)},
        }
    )

    normalized = normalize_route_plan_slots(plan)

    assert normalized.slots == raw_slots
    assert normalized.slots_by_route["product_recommendation"] == raw_slots
    assert "category" not in normalized.slots
    assert "skill_level" not in normalized.slots
    assert "budget_currency" not in normalized.slots


def test_route_fusion_does_not_create_issue_type_raw_for_canonical_llm_slot():
    llm_plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales"],
            "slots": {"issue_type": "exchange", "locale": "zh"},
            "slots_by_route": {"after_sales": {"issue_type": "exchange", "locale": "zh"}},
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.92,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )

    fused = fuse_route_signals(
        message="我想了解换货政策",
        llm_plan=llm_plan,
        keyword_plan=RoutePlan.from_dict(
            {
                "primary_route": "general_chat",
                "candidate_routes": ["general_chat"],
                "slots": {},
                "slots_by_route": {},
            }
        ),
        exemplar_hits=[],
    )

    assert fused.slots["issue_type"] == "exchange"
    assert "issue_type_raw" not in fused.slots
    assert "issue_type_raw" not in fused.slots_by_route["after_sales"]


def test_workflow_consumes_only_canonical_llm_issue_type_for_policy_lookup():
    class ExchangeWorkflowLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "after_sales_semantic_resolver_v1":
                return after_sales_semantic_resolver_response(user_prompt)
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-after-sales-policy-lookup")
    business_agents = BusinessAgentRegistry.default()
    business_agents.llm = FakeLLMClient()
    workflow = TennisWorkflowAgent(
        llm=ExchangeWorkflowLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        business_agent_registry=business_agents,
    )

    response = workflow.run("我想了解换货政策", user_id="user-123", session_id="s1")

    policy_result = next(item for item in response.tool_results if item.tool_name == "policy_lookup")
    assert response.metadata["slots"]["issue_type"] == "exchange"
    assert "issue_type_raw" not in response.metadata["slots"]
    assert policy_result.status == "ok"
    assert policy_result.data["issue_type"] == "exchange"
