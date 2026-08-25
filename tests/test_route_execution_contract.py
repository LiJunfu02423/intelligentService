from agent.workflow.route_fusion import fuse_route_signals
from agent.workflow.handoff_policy import HandoffPolicy
from api.schemas import ToolResult
from agent.workflow.route_orchestrator import RouteOrchestrator
from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import heuristic_route_plan
from agent.workflow.subgraph_registry import SubgraphRegistry


def test_route_plan_keeps_candidate_routes_separate_from_execution_routes():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "general_chat", "out_of_scope"],
            "execution_routes": ["product_recommendation"],
            "intent_units": [
                {
                    "intent_id": "intent-1",
                    "route": "product_recommendation",
                    "source_span": "预算599元以内推荐一双新手网球鞋",
                    "execution_required": True,
                    "slots": {"category": "shoes", "budget": "599", "skill_level": "beginner"},
                }
            ],
            "slots": {"category": "shoes", "budget": "599", "skill_level": "beginner"},
        }
    )

    assert plan.candidate_routes == ["product_recommendation", "general_chat", "out_of_scope"]
    assert plan.execution_routes == ["product_recommendation"]
    assert plan.intent_units[0]["source_span"].startswith("预算599")


def test_route_plan_normalizes_string_false_and_null_optional_fields():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "general_chat",
            "candidate_routes": ["general_chat"],
            "handoff_reason": "null",
            "clarification": "none",
            "execution_routes": ["general_chat"],
            "mixed_intent": "false",
        }
    )

    assert plan.handoff_reason is None
    assert plan.clarification is None
    assert plan.mixed_intent is False


def test_route_plan_drops_overlapping_secondary_intent_units():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "general_chat"],
            "execution_routes": ["product_recommendation", "general_chat"],
            "intent_units": [
                {
                    "intent_id": "primary",
                    "route": "product_recommendation",
                    "source_span": "预算599元以内推荐一双新手网球鞋",
                    "execution_required": True,
                    "slots": {"category": "shoes"},
                },
                {
                    "intent_id": "generic",
                    "route": "general_chat",
                    "source_span": "推荐一双新手网球鞋",
                    "execution_required": True,
                    "slots": {},
                },
            ],
        }
    )

    assert [unit["intent_id"] for unit in plan.intent_units] == ["primary"]


def test_handoff_policy_ignores_unconstrained_answer_agent_request():
    decision = HandoffPolicy.decide(
        route="general_chat",
        action="answer_with_evidence",
        risk_flags=[],
        model_requested_handoff=True,
    )

    assert decision.required is False
    assert decision.reason is None


def test_handoff_policy_requires_verified_llm_proof_or_trusted_tool_risk():
    assert HandoffPolicy.decide(
        route="after_sales",
        action="handoff",
        risk_flags=["promise_refund_approval"],
        model_requested_handoff=False,
    ).required is False

    verified = {
        "verified": True,
        "schema_name": "route_action_verifier_v1",
        "handoff_authorized": True,
        "risk_flags": ["promise_refund_approval"],
        "risk_evidence_count": 1,
    }
    assert HandoffPolicy.decide(
        route="after_sales",
        action="handoff",
        risk_flags=["promise_refund_approval"],
        action_proof=verified,
    ).required is True
    assert HandoffPolicy.decide(
        route="after_sales",
        action="handoff",
        risk_flags=["promise_after_sales_result"],
        action_proof=verified,
    ).required is False
    assert HandoffPolicy.decide(
        route="order_status",
        action="answer_with_evidence",
        risk_flags=["privacy_risk"],
        trusted_risk_flags=["privacy_risk"],
    ).required is True


def test_handoff_policy_maps_privacy_tool_denial_to_privacy_risk():
    flags = HandoffPolicy.risk_flags_from_tool_results(
        [
            ToolResult(
                tool_name="order_status_lookup",
                source_system="order_service",
                status="forbidden",
                error_code="order_user_mismatch",
            )
        ]
    )

    assert flags == ["privacy_risk"]


def test_fusion_does_not_execute_generic_candidate_routes(tmp_path):
    message = "预算599元以内推荐一双新手网球鞋"
    llm_plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "general_chat", "out_of_scope"],
            "execution_routes": ["product_recommendation"],
            "intent_units": [
                {
                    "intent_id": "recommendation",
                    "route": "product_recommendation",
                    "source_span": message,
                    "execution_required": True,
                    "slots": {"category": "shoes", "budget": "599", "skill_level": "beginner"},
                }
            ],
            "slots": {"category": "shoes", "budget": "599", "skill_level": "beginner"},
            "slots_by_route": {
                "product_recommendation": {"category": "shoes", "budget": "599", "skill_level": "beginner"},
                "general_chat": {"locale": "zh"},
                "out_of_scope": {"locale": "zh"},
            },
            "confidence": 0.95,
            "mixed_intent": True,
        }
    )

    fused = fuse_route_signals(message, llm_plan, heuristic_route_plan(message))

    assert fused.candidate_routes == ["product_recommendation", "general_chat", "out_of_scope"]
    assert fused.execution_routes == ["product_recommendation"]
    assert fused.mixed_intent is True


def test_orchestrator_uses_verified_execution_routes_instead_of_candidates():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "general_chat", "out_of_scope"],
            "execution_routes": ["product_recommendation"],
            "slots": {"category": "shoes", "budget": "599", "skill_level": "beginner"},
            "slots_by_route": {
                "product_recommendation": {"category": "shoes", "budget": "599", "skill_level": "beginner"},
                "general_chat": {"locale": "zh"},
                "out_of_scope": {"locale": "zh"},
            },
            "mixed_intent": False,
        }
    )

    decision = RouteOrchestrator(SubgraphRegistry.default()).decide(plan)

    assert decision.candidate_routes == ["product_recommendation", "general_chat", "out_of_scope"]
    assert decision.executable_routes == ["product_recommendation"]
    assert decision.mixed_intent is False
