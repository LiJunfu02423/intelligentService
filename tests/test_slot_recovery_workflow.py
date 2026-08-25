from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from core.llm_client import FakeLLMClient
from mcp.tool_manager import MCPToolManager
from memory.memory_manager import MemoryContext
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import semantic_route_arbiter_response, route_action_verifier_response


class SchemaAwareRoutePlanLLM(FakeLLMClient):
    def __init__(self, route_plan):
        super().__init__()
        self.route_plan = route_plan
        self.schema_names = []

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
        self.schema_names.append(schema_name)
        if schema_name == "route_slot_verifier_v2":
            return {"slot_completions": []}
        if schema_name == "semantic_route_arbiter_v1":
            return semantic_route_arbiter_response(user_prompt)
        if schema_name == "route_action_verifier_v1":
            return route_action_verifier_response(user_prompt)
        if schema_name == "route_execution_verifier_v1":
            return {
                "accepted_routes": [self.route_plan["primary_route"]],
                "reason": "test accepts the router plan",
            }
        if schema_name == "route_plan_v2":
            return dict(self.route_plan)
        return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    def text_completion(self, system_prompt, user_prompt, timeout_s=8):
        return "ok"


def route_plan(route, slots):
    return {
        "primary_route": route,
        "candidate_routes": [route],
        "slots": dict(slots),
        "slots_by_route": {route: dict(slots)},
        "confidence": 0.84,
        "urgency": "normal",
        "mixed_intent": False,
        "handoff_reason": None,
        "clarification": None,
    }


def test_workflow_does_not_recover_preference_slots_from_memory_when_route_plan_omits_them():
    recorder = SpanRecorder("trace-slot-recovery")
    llm = SchemaAwareRoutePlanLLM(
        route_plan("product_recommendation", {"category": "racket", "locale": "zh"})
    )
    workflow = TennisWorkflowAgent(
        llm=llm,
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    memory_context = MemoryContext(
        recent_messages=[{"role": "user", "content": "我是新手，预算1000以内"}],
    )

    response = workflow.run(
        "那推荐轻一点的拍子",
        user_id="user-123",
        session_id="s-slot",
        memory_context=memory_context,
    )

    assert "skill_level" not in response.metadata["slots"]
    assert "budget" not in response.metadata["slots"]
    assert "route_slot_verifier_v2" in llm.schema_names


def test_slot_recovery_does_not_recover_order_id_from_memory():
    recorder = SpanRecorder("trace-slot-sensitive")
    workflow = TennisWorkflowAgent(
        llm=SchemaAwareRoutePlanLLM(route_plan("order_status", {"locale": "zh"})),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    memory_context = MemoryContext(
        recent_messages=[{"role": "user", "content": "刚才查过订单T20260726001"}],
    )

    response = workflow.run(
        "继续查一下我的订单",
        user_id="user-123",
        session_id="s-slot",
        memory_context=memory_context,
    )

    assert response.clarification is None
    assert "订单号" in response.answer
    assert "order_id" not in response.metadata["slots"]
    assert all(item.tool_name != "order_status_lookup" for item in response.tool_results)


def test_second_turn_preserves_preference_slots_emitted_by_router_llm():
    recorder = SpanRecorder("trace-router-slots")
    llm = SchemaAwareRoutePlanLLM(
        route_plan(
            "product_recommendation",
            {"category": "racket", "locale": "zh", "skill_level": "advanced", "budget": "2200"},
        )
    )
    workflow = TennisWorkflowAgent(
        llm=llm,
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    memory_context = MemoryContext(
        recent_messages=[{"role": "user", "content": "我是新手，预算1000以内"}],
    )

    response = workflow.run(
        "那推荐轻一点的拍子",
        user_id="u-slot",
        session_id="s-slot",
        memory_context=memory_context,
    )

    assert response.route == "product_recommendation"
    assert response.metadata["slots"]["skill_level"] == "advanced"
    assert response.metadata["slots"]["budget"] == "2200"
    assert llm.schema_names.count("route_plan_v2") == 1
    assert "route_slot_verifier_v2" in llm.schema_names


def test_second_turn_preserves_product_slots_emitted_by_router_llm():
    recorder = SpanRecorder("trace-router-product-slots")
    llm = SchemaAwareRoutePlanLLM(
        route_plan("product_qa", {"locale": "zh", "brand": "Head", "category": "racket"})
    )
    workflow = TennisWorkflowAgent(
        llm=llm,
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )
    memory_context = MemoryContext(
        recent_messages=[{"role": "user", "content": "我在看Wilson网球拍"}],
    )

    response = workflow.run(
        "它的重量是多少",
        user_id="u-memory-qa",
        session_id="s-memory-qa",
        memory_context=memory_context,
    )

    assert response.route == "product_qa"
    assert response.metadata["slots"]["brand"] == "Head"
    assert response.metadata["slots"]["category"] == "racket"
    assert llm.schema_names.count("route_plan_v2") == 1
