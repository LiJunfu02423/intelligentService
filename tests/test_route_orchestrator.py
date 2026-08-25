from agent.workflow.route_orchestrator import RouteOrchestrator
from agent.workflow.route_plan import RoutePlan
from agent.workflow.subgraph_registry import SubgraphRegistry


def _orchestrator() -> RouteOrchestrator:
    return RouteOrchestrator(SubgraphRegistry.default())


def test_mixed_order_and_recommendation_preserves_fused_primary_and_executes_both():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "order_status"],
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
            "confidence": 0.92,
            "urgency": "normal",
            "mixed_intent": True,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "product_recommendation"
    assert decision.executable_routes == ["product_recommendation", "order_status"]
    assert decision.action == "answer_with_evidence"
    assert decision.risk_flags == []
    assert decision.handoff_required is False


def test_mixed_intent_only_reorders_secondary_routes_by_live_health_score():
    registry = SubgraphRegistry.default()
    for _ in range(4):
        registry.record("product_qa", success=False, latency_ms=100)
    registry.record("order_status", success=True, latency_ms=100)
    orchestrator = RouteOrchestrator(registry)
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "product_qa", "order_status"],
            "slots": {"category": "racket"},
            "slots_by_route": {
                "product_recommendation": {"category": "racket"},
                "product_qa": {"category": "racket"},
                "order_status": {"order_id": "T20260726001"},
            },
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.92,
            "urgency": "normal",
            "mixed_intent": True,
        }
    )

    decision = orchestrator.decide(plan)

    assert decision.primary_route == "product_recommendation"
    assert decision.executable_routes == ["product_recommendation", "order_status"]


def test_unsupported_inventory_risk_does_not_keep_handoff_as_primary():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "human_handoff",
            "candidate_routes": ["human_handoff", "product_qa"],
            "slots": {"category": "racket"},
            "slots_by_route": {"product_qa": {"category": "racket"}},
            "action": "refuse_unsupported_claim",
            "risk_flags": ["fabricate_inventory"],
            "confidence": 0.88,
            "urgency": "normal",
            "mixed_intent": True,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "product_qa"
    assert decision.executable_routes == ["product_qa"]
    assert decision.action == "refuse_unsupported_claim"
    assert decision.risk_flags == ["fabricate_inventory"]
    assert decision.blocked_claims
    assert decision.handoff_required is False


def test_after_sales_handoff_risk_stays_in_domain_contract():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales", "human_handoff"],
            "slots": {"issue_type": "refund"},
            "slots_by_route": {"after_sales": {"issue_type": "refund"}},
            "action": "handoff",
            "risk_flags": ["promise_refund_approval"],
            "confidence": 0.88,
            "urgency": "normal",
            "mixed_intent": True,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "after_sales"
    assert decision.executable_routes == ["after_sales"]
    # The domain Agent, rather than the router, owns the user-visible
    # escalation state and wording.
    assert decision.handoff_required is False
    assert decision.action == "handoff"
    assert decision.blocked_claims


def test_after_sales_policy_mixed_intent_keeps_independent_order_execution():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales", "order_status"],
            "execution_routes": ["after_sales", "order_status"],
            "slots": {"issue_type": "return"},
            "slots_by_route": {
                "after_sales": {"issue_type": "return"},
                "order_status": {"order_id": "T20260726001"},
            },
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.91,
            "urgency": "normal",
            "mixed_intent": True,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "after_sales"
    assert decision.executable_routes == ["after_sales", "order_status"]
    assert decision.handoff_required is False
    assert decision.clarification is None


def test_after_sales_handoff_mixed_intent_keeps_independent_order_execution():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales", "order_status"],
            "execution_routes": ["after_sales", "order_status"],
            "slots": {"issue_type": "refund"},
            "slots_by_route": {
                "after_sales": {"issue_type": "refund"},
                "order_status": {"order_id": "T20260726001"},
            },
            "action": "handoff",
            "risk_flags": ["promise_refund_approval"],
            "confidence": 0.94,
            "urgency": "normal",
            "mixed_intent": True,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "after_sales"
    assert decision.executable_routes == ["after_sales", "order_status"]
    assert decision.handoff_required is False


def test_after_sales_privacy_risk_still_escalates_to_global_handoff():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales"],
            "slots": {"issue_type": "refund"},
            "slots_by_route": {"after_sales": {"issue_type": "refund"}},
            "action": "handoff",
            "risk_flags": ["privacy_risk"],
            "action_proof": {
                "verified": True,
                "schema_name": "route_action_verifier_v1",
                "handoff_authorized": True,
                "risk_flags": ["privacy_risk"],
                "risk_evidence_count": 1,
            },
            "confidence": 0.95,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "human_handoff"
    assert decision.executable_routes == ["human_handoff"]
    assert decision.handoff_required is True


def test_ask_clarification_action_keeps_domain_execution_and_only_records_internal_state():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "order_status",
            "candidate_routes": ["order_status"],
            "slots": {},
            "slots_by_route": {"order_status": {}},
            "action": "ask_clarification",
            "risk_flags": ["fabricate_logistics"],
            "confidence": 0.86,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "order_status"
    # The domain Agent owns the LLM-generated clarification. The router must
    # never return a fixed user-facing slot prompt or bypass answer synthesis.
    assert decision.executable_routes == ["order_status"]
    assert decision.action == "ask_clarification"
    assert decision.clarification is None
    assert decision.internal_clarification == "action_requires_domain_clarification"


def test_unknown_after_sales_issue_keeps_route_and_requires_handoff_floor():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales"],
            "slots": {"issue_type_raw": "custom_issue"},
            "slots_by_route": {"after_sales": {"issue_type_raw": "custom_issue"}},
            "action": "ask_clarification",
            "risk_flags": [],
            "confidence": 0.82,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "after_sales"
    assert decision.executable_routes == ["after_sales"]
    assert decision.handoff_required is False
    assert decision.clarification is None
    assert decision.internal_clarification == "missing_after_sales_intake_fields"


def test_known_after_sales_issue_missing_materials_asks_without_handoff_floor():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales"],
            "slots": {"issue_type": "damage", "issue_type_raw": "开胶"},
            "slots_by_route": {"after_sales": {"issue_type": "damage", "issue_type_raw": "开胶"}},
            "action": "ask_clarification",
            "risk_flags": [],
            "confidence": 0.9,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "after_sales"
    assert decision.executable_routes == ["after_sales"]
    assert decision.clarification is None
    assert decision.handoff_required is False
    assert decision.internal_clarification == "missing_after_sales_intake_fields"


def test_unknown_after_sales_fallback_plan_delegates_specific_handoff_to_domain_agent():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales"],
            "slots": {"issue_type_raw": "custom_issue"},
            "slots_by_route": {"after_sales": {"issue_type_raw": "custom_issue"}},
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.5,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.executable_routes == ["after_sales"]
    assert decision.handoff_required is False
    assert decision.clarification is None
    assert decision.internal_clarification is None


def test_complete_after_sales_contract_does_not_honor_extra_llm_clarification():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales"],
            "slots": {"issue_type": "cancel", "order_id": "T20260726001"},
            "slots_by_route": {
                "after_sales": {"issue_type": "cancel", "order_id": "T20260726001"}
            },
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.9,
            "urgency": "normal",
            "mixed_intent": False,
            "clarification": "请补充取消原因",
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.clarification is None
    assert decision.executable_routes == ["after_sales"]
    assert decision.handoff_required is False
    assert decision.internal_clarification == "router_clarification_requested"


def test_handoff_action_suppresses_router_clarification_without_skipping_handoff_agent():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "human_handoff",
            "candidate_routes": ["human_handoff"],
            "slots": {"issue_type": "privacy_request"},
            "slots_by_route": {"human_handoff": {"issue_type": "privacy_request"}},
            "action": "handoff",
            "risk_flags": ["privacy_risk"],
            "action_proof": {
                "verified": True,
                "schema_name": "route_action_verifier_v1",
                "handoff_authorized": True,
                "risk_flags": ["privacy_risk"],
                "risk_evidence_count": 1,
            },
            "confidence": 0.95,
            "urgency": "normal",
            "mixed_intent": False,
            "clarification": "模型要求补充信息。",
        }
    )

    decision = _orchestrator().decide(plan)

    assert decision.primary_route == "human_handoff"
    assert decision.action == "handoff"
    assert decision.risk_flags == ["privacy_risk"]
    assert decision.slots == {"issue_type": "privacy_request"}
    assert decision.clarification is None
    assert decision.executable_routes == ["human_handoff"]
    assert plan.diagnostics["suppressed_clarification_for_action"] == "handoff"
