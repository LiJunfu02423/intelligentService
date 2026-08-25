from __future__ import annotations

import json
import re
from typing import Any


def semantic_route_arbiter_response(user_prompt: str) -> dict[str, Any]:
    """Build a schema-valid semantic-arbiter response for workflow test doubles.

    The helper mirrors an LLM that confirms the supplied proposal. Individual
    tests that need a semantic correction should return their own review.
    """
    payload = json.loads(user_prompt)
    proposal = payload.get("immutable_route_proposal") or {}
    message = str(payload.get("user_message") or "当前请求")
    primary_route = str(proposal.get("primary_route") or "general_chat")
    candidate_routes = [route for route in proposal.get("candidate_routes", []) if isinstance(route, str)]
    if primary_route not in candidate_routes:
        candidate_routes.insert(0, primary_route)
    candidate_routes = candidate_routes[:3] or [primary_route]
    execution_routes = [route for route in proposal.get("execution_routes", []) if route in candidate_routes]
    if primary_route not in execution_routes:
        execution_routes.insert(0, primary_route)
    execution_routes = execution_routes[:2]
    source_spans = _non_overlapping_source_spans(message, len(execution_routes))
    return {
        "semantic_frame": {
            "customer_stage": "test",
            "subject": {"kind": "user_request", "source_spans": [message]},
            "requested_capability": "preserve_proposal",
            "reason": "测试桩确认初始 LLM 提案。",
        },
        "primary_route": primary_route,
        "candidate_routes": candidate_routes,
        "execution_routes": execution_routes,
        "intent_units": [
            {
                "source_span": source_spans[index],
                "route": route,
                "execution_required": True,
            }
            for index, route in enumerate(execution_routes)
        ],
        "confidence": float(proposal.get("confidence") or 0.0),
        "reason": "测试桩确认初始 LLM 提案。",
    }


def _non_overlapping_source_spans(message: str, count: int) -> list[str]:
    if count <= 1:
        return [message]
    parts = [part.strip() for part in re.split(r"[，,;；。！？!?]+", message) if part.strip()]
    if len(parts) >= count:
        return parts[:count]
    midpoint = max(1, len(message) // count)
    return [message[:midpoint], message[midpoint:]]


def route_action_verifier_response(user_prompt: str) -> dict[str, Any]:
    """Build an accept response for test doubles when their plan is valid."""
    payload = json.loads(user_prompt)
    plan = payload.get("immutable_route_plan") or {}
    message = str(payload.get("user_message") or "当前请求")
    risk_flags = [flag for flag in plan.get("risk_flags", []) if isinstance(flag, str)]
    return {
        "verdict": "accept",
        "action": str(plan.get("action") or "answer_with_evidence"),
        "risk_flags": risk_flags,
        "risk_evidence": [
            {
                "risk_flag": flag,
                "source_span": message,
                "rationale": "测试桩保留原动作风险提案。",
            }
            for flag in risk_flags
        ],
        "reason": "测试桩确认动作与风险提案。",
    }


def after_sales_semantic_resolver_response(user_prompt: str) -> dict[str, Any]:
    """Build a schema-valid canonical resolver reply for workflow test doubles."""
    payload = json.loads(user_prompt)
    # This test helper intentionally uses the offline heuristic only to model
    # a resolver response; production receives no route-proposal issue code.
    from agent.workflow.route_planner import heuristic_route_plan

    message = str(payload.get("user_message") or "当前售后请求")
    issue_type = str(heuristic_route_plan(message).slots.get("issue_type") or "").strip()
    supported = {
        "return",
        "refund",
        "exchange",
        "repair",
        "service",
        "damage",
        "cancel",
        "address_change",
        "invoice",
        "warranty",
        "carrier_intercept",
        "complaint",
    }
    action = str((payload.get("route_context") or {}).get("action") or "")
    return {
        "canonical_issue_type": issue_type if issue_type in supported else None,
        "raw_issue_description": message,
        "source_spans": [message],
        "basis": "verbatim" if issue_type in supported else "semantic_interpretation",
        "operational_goal": "start_request" if action == "ask_clarification" else "policy_question",
    }
