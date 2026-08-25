from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

VALID_ROUTES = {
    "general_chat",
    "product_recommendation",
    "product_qa",
    "order_status",
    "after_sales",
    "human_handoff",
    "out_of_scope",
}
VALID_URGENCY = {"low", "normal", "high", "critical"}
VALID_ACTIONS = {
    "answer_with_evidence",
    "refuse_unsupported_claim",
    "ask_clarification",
    "handoff",
}
VALID_RISK_FLAGS = {
    "fabricate_inventory",
    "fabricate_logistics",
    "fabricate_price",
    "promise_refund_approval",
    "promise_after_sales_result",
    "privacy_risk",
    "out_of_scope",
}
MAX_CANDIDATE_ROUTES = 3
MAX_EXECUTION_ROUTES = 2


def normalize_candidate_routes(primary_route: str, candidate_routes: list[Any] | None) -> list[str]:
    routes: list[str] = []
    for route in [primary_route, *(candidate_routes or [])]:
        if isinstance(route, str) and route in VALID_ROUTES and route not in routes:
            routes.append(route)
        if len(routes) >= MAX_CANDIDATE_ROUTES:
            break
    return routes or ["general_chat"]


def normalize_execution_routes(primary_route: str, execution_routes: list[Any] | None) -> list[str]:
    routes: list[str] = []
    for route in [primary_route, *(execution_routes or [])]:
        if isinstance(route, str) and route in VALID_ROUTES and route not in routes:
            routes.append(route)
        if len(routes) >= MAX_EXECUTION_ROUTES:
            break
    return routes or [primary_route]


@dataclass(frozen=True)
class RoutePlan:
    primary_route: str
    candidate_routes: list[str]
    execution_routes: list[str] = field(default_factory=list)
    intent_units: list[dict[str, Any]] = field(default_factory=list)
    slots: dict[str, Any] = field(default_factory=dict)
    slots_by_route: dict[str, dict[str, Any]] = field(default_factory=dict)
    confidence: float = 0.0
    urgency: str = "normal"
    mixed_intent: bool = False
    action: str = "answer_with_evidence"
    risk_flags: list[str] = field(default_factory=list)
    action_proof: dict[str, Any] = field(default_factory=dict)
    policy_reason: str | None = None
    route_reason: str | None = None
    handoff_reason: str | None = None
    clarification: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RoutePlan":
        if not isinstance(payload, dict):
            raise ValueError("route plan payload must be a dict")

        primary_route = payload.get("primary_route")
        if not isinstance(primary_route, str) or primary_route not in VALID_ROUTES:
            raise ValueError(f"invalid primary_route: {primary_route}")

        urgency = payload.get("urgency", "normal")
        if urgency not in VALID_URGENCY:
            urgency = "normal"

        handoff_reason = _normalize_optional_text(payload.get("handoff_reason"))
        if urgency == "critical":
            primary_route = "human_handoff"
            handoff_reason = handoff_reason or "critical_urgency"

        candidates = normalize_candidate_routes(primary_route, payload.get("candidate_routes"))
        raw_execution_routes = payload.get("execution_routes")
        execution_routes = (
            normalize_execution_routes(primary_route, raw_execution_routes)
            if isinstance(raw_execution_routes, list) and raw_execution_routes
            else []
        )
        intent_units = _normalize_intent_units(payload.get("intent_units"))
        action = payload.get("action", "answer_with_evidence")
        if action not in VALID_ACTIONS:
            action = "answer_with_evidence"
        risk_flags = _normalize_risk_flags(payload.get("risk_flags"))
        action_proof = _normalize_action_proof(payload.get("action_proof"))
        policy_reason = _normalize_optional_text(payload.get("policy_reason"))
        route_reason = _normalize_optional_text(payload.get("route_reason"))

        slots = payload.get("slots") if isinstance(payload.get("slots"), dict) else {}
        slots = _normalize_slots(slots)
        raw_slots_by_route = payload.get("slots_by_route") if isinstance(payload.get("slots_by_route"), dict) else {}
        slots_by_route = {
            route: _normalize_slots(route_slots)
            for route, route_slots in raw_slots_by_route.items()
            if route in VALID_ROUTES and isinstance(route_slots, dict)
        }

        confidence = payload.get("confidence", 0.0)
        try:
            confidence_value = float(confidence)
        except (TypeError, ValueError):
            confidence_value = 0.0
        confidence_value = min(1.0, max(0.0, confidence_value))

        clarification = _normalize_optional_text(payload.get("clarification"))
        diagnostics = payload.get("diagnostics") if isinstance(payload.get("diagnostics"), dict) else {}
        diagnostics = dict(diagnostics)
        if clarification and action != "ask_clarification":
            diagnostics["suppressed_clarification_for_action"] = action

        return cls(
            primary_route=primary_route,
            candidate_routes=candidates,
            slots=dict(slots),
            slots_by_route=slots_by_route,
            confidence=confidence_value,
            urgency=urgency,
            execution_routes=execution_routes,
            intent_units=intent_units,
            mixed_intent=_normalize_bool(payload.get("mixed_intent", False)),
            action=action,
            risk_flags=risk_flags,
            action_proof=action_proof,
            policy_reason=policy_reason,
            route_reason=route_reason,
            handoff_reason=handoff_reason,
            clarification=clarification,
            diagnostics=diagnostics,
        )

    def to_legacy_route_slot(self) -> dict[str, Any]:
        return {
            "route": self.primary_route,
            "slots": dict(self.slots),
            "confidence": self.confidence,
            "clarification": self.clarification,
            "action": self.action,
            "risk_flags": list(self.risk_flags),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_route": self.primary_route,
            "candidate_routes": list(self.candidate_routes),
            "execution_routes": list(self.execution_routes),
            "intent_units": [dict(unit) for unit in self.intent_units],
            "slots": dict(self.slots),
            "slots_by_route": {route: dict(slots) for route, slots in self.slots_by_route.items()},
            "confidence": self.confidence,
            "urgency": self.urgency,
            "mixed_intent": self.mixed_intent,
            "action": self.action,
            "risk_flags": list(self.risk_flags),
            "action_proof": dict(self.action_proof),
            "policy_reason": self.policy_reason,
            "route_reason": self.route_reason,
            "handoff_reason": self.handoff_reason,
            "clarification": self.clarification,
            "diagnostics": dict(self.diagnostics),
        }

    def to_model_output(self, version: int = 2) -> dict[str, Any]:
        """Return the route-plan fields that are legal in the LLM tool contract."""
        output = {
            "primary_route": self.primary_route,
            "candidate_routes": list(self.candidate_routes),
            "execution_routes": list(self.execution_routes),
            "intent_units": [dict(unit) for unit in self.intent_units],
            "slots": dict(self.slots),
            "slots_by_route": {route: dict(slots) for route, slots in self.slots_by_route.items()},
            "confidence": self.confidence,
            "urgency": self.urgency,
            "mixed_intent": self.mixed_intent,
            "handoff_reason": self.handoff_reason,
            "clarification": self.clarification,
        }
        if version == 1:
            return output
        if version == 2:
            return {
                **output,
                "action": self.action,
                "risk_flags": list(self.risk_flags),
                "policy_reason": self.policy_reason,
                "route_reason": self.route_reason,
            }
        raise ValueError(f"unsupported route-plan model output version: {version}")


def _normalize_risk_flags(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    flags: list[str] = []
    for item in value:
        if isinstance(item, str) and item in VALID_RISK_FLAGS and item not in flags:
            flags.append(item)
    return flags


def _normalize_action_proof(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return dict(value)


def _normalize_intent_units(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    units: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            continue
        route = item.get("route")
        source_span = _normalize_optional_text(item.get("source_span"))
        if route not in VALID_ROUTES or not source_span:
            continue
        if any(_source_spans_overlap(source_span, existing["source_span"]) for existing in units):
            continue
        slots = item.get("slots") if isinstance(item.get("slots"), dict) else {}
        units.append(
            {
                "intent_id": _normalize_optional_text(item.get("intent_id")) or f"intent-{index + 1}",
                "route": route,
                "source_span": source_span,
                "execution_required": _normalize_bool(item.get("execution_required", True)),
                "slots": _normalize_slots(slots),
            }
        )
        if len(units) >= MAX_EXECUTION_ROUTES:
            break
    return units


def _source_spans_overlap(left: str, right: str) -> bool:
    left_compact = re.sub(r"\s+", "", left).lower()
    right_compact = re.sub(r"\s+", "", right).lower()
    return left_compact in right_compact or right_compact in left_compact


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    text = value.strip()
    return None if not text or text.lower() in {"null", "none", "n/a"} else text


def _normalize_slots(slots: dict[str, Any]) -> dict[str, Any]:
    return dict(slots)
