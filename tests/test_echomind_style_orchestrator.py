from agent.workflow.route_orchestrator import RouteOrchestrator
from agent.workflow.route_plan import RoutePlan
from agent.workflow.subgraph_registry import SubgraphRegistry


def test_critical_urgency_routes_to_human_handoff():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation"],
            "slots": {"category": "racket"},
            "slots_by_route": {},
            "confidence": 0.9,
            "urgency": "critical",
            "mixed_intent": False,
            "handoff_reason": "高风险请求",
            "clarification": None,
        }
    )

    orchestrator = RouteOrchestrator(SubgraphRegistry.default())
    decision = orchestrator.decide(plan)

    assert decision.primary_route == "human_handoff"
    assert decision.executable_routes == ["human_handoff"]
    assert decision.handoff_required is True


def test_clarification_plan_delegates_user_facing_wording_to_domain_agent():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation"],
            "slots": {},
            "slots_by_route": {},
            "confidence": 0.3,
            "urgency": "normal",
            "mixed_intent": False,
            "action": "ask_clarification",
            "handoff_reason": None,
            "clarification": "请补充预算和水平。",
        }
    )

    decision = RouteOrchestrator(SubgraphRegistry.default()).decide(plan)

    assert decision.executable_routes == ["product_recommendation"]
    assert decision.clarification is None
    assert decision.internal_clarification == "router_clarification_requested"
