from __future__ import annotations

from typing import Any

from agent.workflow.route_exemplars import RouteExemplarIndex
from agent.workflow.route_plan import (
    RoutePlan,
    VALID_ROUTES,
    normalize_candidate_routes,
    normalize_execution_routes,
)
from agent.workflow.slot_normalizer import normalize_route_plan_slots


ROUTE_SIGNAL_WEIGHTS = {
    "llm": 0.55,
    "keyword": 0.25,
    "embedding": 0.20,
}

HANDOFF_RISK_FLAGS = {"promise_refund_approval", "promise_after_sales_result", "privacy_risk"}
AFTER_SALES_DOMAIN_HANDOFF_RISK_FLAGS = {
    "promise_refund_approval",
    "promise_after_sales_result",
}
UNSUPPORTED_FACT_RISK_FLAGS = {"fabricate_inventory", "fabricate_logistics", "fabricate_price"}
CONTEXT_ONLY_SLOTS = {"locale"}


def fuse_route_signals(
    message: str,
    llm_plan: RoutePlan,
    keyword_plan: RoutePlan | None = None,
    exemplar_index: RouteExemplarIndex | None = None,
    exemplar_hits: list[dict[str, Any]] | None = None,
    signal_diagnostics: dict[str, dict[str, Any]] | None = None,
    keyword_signal: dict[str, Any] | None = None,
) -> RoutePlan:
    llm_plan = normalize_route_plan_slots(llm_plan)
    # Production passes a lexical signal rather than a keyword RoutePlan. The
    # optional plan remains only for older direct fusion-contract tests.
    if keyword_plan is not None:
        keyword_plan = normalize_route_plan_slots(keyword_plan)
    if exemplar_hits is None:
        exemplar_index = exemplar_index or RouteExemplarIndex.default()
        exemplar_hits = exemplar_index.search(message, limit=5)
    signal_diagnostics = signal_diagnostics or {}

    signal_sources = {
        "llm": {**_plan_signal_summary(llm_plan), **signal_diagnostics.get("llm", {})},
        "keyword": {
            **(_plan_signal_summary(keyword_plan) if keyword_plan is not None else _empty_keyword_signal_summary()),
            "lexical_signal": _safe_keyword_signal(keyword_signal),
            **signal_diagnostics.get("keyword", {}),
        },
        "embedding": {
            "top_hits": exemplar_hits,
            "primary_route": exemplar_hits[0]["route"] if exemplar_hits else None,
            "confidence": exemplar_hits[0]["score"] if exemplar_hits else 0.0,
            **signal_diagnostics.get("embedding", {}),
        },
    }

    risk_flags, risk_flags_source = list(llm_plan.risk_flags), ["llm"] if llm_plan.risk_flags else []
    signal_breakdown = _score_routes(llm_plan, keyword_plan, exemplar_hits)
    total_scores = {route: item["total"] for route, item in signal_breakdown.items()}
    # Scores remain observable diagnostics. A valid LLM plan, not the largest
    # blended score, owns normal business routing and business slots.
    selection_scores = dict(total_scores)
    after_sales_domain_handoff = False
    selected_route = llm_plan.primary_route
    candidate_routes = _merge_candidate_routes(selected_route, llm_plan)
    execution_routes = _resolve_execution_routes(
        selected_route,
        candidate_routes,
        llm_plan,
    )
    slots, slots_by_route = _merge_slots(selected_route, llm_plan, keyword_plan, candidate_routes)
    context_enriched = _has_context_only_enrichment(
        llm_plan,
        keyword_plan,
        candidate_routes,
    )
    route_source = "llm_context_enriched" if context_enriched else "llm_valid"
    signal_winner = _signal_winner(route_source, signal_sources)
    route_slot_provenance, route_repair_reasons = _slot_provenance(
        llm_plan,
        keyword_plan,
        candidate_routes,
    )
    selected_handoff_reason = llm_plan.handoff_reason
    action, action_source = llm_plan.action, "llm_valid"
    route_action_consistency = _route_action_consistent(selected_route, action, risk_flags)

    diagnostics = {
        "route_source": route_source,
        "route_signal_batch_id": signal_diagnostics.get("batch_id"),
        "route_signal_sources": signal_sources,
        "route_signal_winner": signal_winner,
        "route_signal_scores": total_scores,
        "route_selection_scores": selection_scores,
        "route_signal_breakdown": signal_breakdown,
        "route_slot_provenance": route_slot_provenance,
        "route_repair_reasons": route_repair_reasons,
        "route_selection": {
            "selected_route": selected_route,
            "llm_primary_route": llm_plan.primary_route,
            "keyword_primary_route": keyword_plan.primary_route if keyword_plan is not None else None,
            "embedding_primary_route": signal_sources["embedding"]["primary_route"],
        },
        "candidate_routes": list(candidate_routes),
        "execution_routes": list(execution_routes),
        "action_source": action_source,
        "risk_flags_source": risk_flags_source,
        "route_action_consistency": route_action_consistency,
        "after_sales_domain_handoff": after_sales_domain_handoff,
    }
    if exemplar_hits:
        diagnostics["route_exemplar_hits"] = exemplar_hits

    return normalize_route_plan_slots(
        RoutePlan.from_dict(
            {
                **llm_plan.to_dict(),
                "primary_route": selected_route,
                "candidate_routes": candidate_routes,
                "execution_routes": execution_routes,
                "slots": slots,
                "slots_by_route": slots_by_route,
                "action": action,
                "risk_flags": risk_flags,
                "policy_reason": llm_plan.policy_reason,
                "route_reason": llm_plan.route_reason,
                "handoff_reason": selected_handoff_reason,
                "mixed_intent": llm_plan.mixed_intent,
                "urgency": llm_plan.urgency,
                "diagnostics": diagnostics,
            }
        )
    )


def _resolve_execution_routes(
    selected_route: str,
    candidate_routes: list[str],
    llm_plan: RoutePlan,
) -> list[str]:
    """Build the executable plan from LLM intent evidence, not route candidates.

    candidate_routes remains useful for diagnostics and signal comparison. It is
    deliberately not an execution instruction because generic candidates such
    as general_chat are often emitted as uncertainty labels by an LLM.
    """
    if selected_route == "human_handoff":
        return ["human_handoff"]
    if llm_plan.intent_units:
        routes = [
            str(unit["route"])
            for unit in llm_plan.intent_units
            if unit.get("execution_required") and unit.get("route") in candidate_routes
        ]
        if routes:
            return normalize_execution_routes(selected_route, routes)

    if llm_plan.execution_routes:
        routes = [route for route in llm_plan.execution_routes if route in candidate_routes]
        return normalize_execution_routes(selected_route, routes)

    return [selected_route]


def _plan_signal_summary(plan: RoutePlan) -> dict[str, Any]:
    return {
        "primary_route": plan.primary_route,
        "candidate_routes": list(plan.candidate_routes),
        "confidence": plan.confidence,
        "slots": dict(plan.slots),
        "action": plan.action,
        "risk_flags": list(plan.risk_flags),
        "handoff_reason": plan.handoff_reason,
    }


def _empty_keyword_signal_summary() -> dict[str, Any]:
    return {
        "primary_route": None,
        "candidate_routes": [],
        "confidence": 0.0,
        "slots": {},
        "action": None,
        "risk_flags": [],
        "handoff_reason": None,
    }


def _safe_keyword_signal(signal: dict[str, Any] | None) -> dict[str, list[str]]:
    if not isinstance(signal, dict):
        return {"matched_spans": [], "terms": []}
    return {
        key: [item for item in signal.get(key, []) if isinstance(item, str) and item.strip()][:limit]
        if isinstance(signal.get(key), list)
        else []
        for key, limit in (("matched_spans", 12), ("terms", 24))
    }


def _score_routes(
    llm_plan: RoutePlan,
    keyword_plan: RoutePlan | None,
    exemplar_hits: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    scores = {route: {"llm": 0.0, "keyword": 0.0, "embedding": 0.0, "total": 0.0} for route in VALID_ROUTES}

    _add_plan_scores(scores, llm_plan, "llm")
    if keyword_plan is not None:
        _add_plan_scores(scores, keyword_plan, "keyword")

    for hit in exemplar_hits:
        route = hit.get("route")
        if route in scores:
            scores[route]["embedding"] = max(scores[route]["embedding"], float(hit.get("score", 0.0)))

    for route, item in scores.items():
        item["total"] = round(
            item["llm"] * ROUTE_SIGNAL_WEIGHTS["llm"]
            + item["keyword"] * ROUTE_SIGNAL_WEIGHTS["keyword"]
            + item["embedding"] * ROUTE_SIGNAL_WEIGHTS["embedding"],
            4,
        )
    return scores


def _add_plan_scores(scores: dict[str, dict[str, float]], plan: RoutePlan, signal_name: str) -> None:
    primary_weight = plan.confidence if plan.confidence > 0 else 0.7
    candidate_weight = max(0.15, primary_weight * 0.45)
    if plan.primary_route in scores:
        scores[plan.primary_route][signal_name] = max(scores[plan.primary_route][signal_name], primary_weight)
    for route in plan.candidate_routes:
        if route not in scores:
            continue
        scores[route][signal_name] = max(scores[route][signal_name], candidate_weight)
    for route in plan.slots_by_route:
        if route in scores:
            scores[route][signal_name] = max(scores[route][signal_name], candidate_weight)


def _signal_winner(route_source: str, signal_sources: dict[str, dict[str, Any]]) -> str:
    if route_source == "safety_override":
        return "keyword"
    ranked = sorted(
        signal_sources.items(),
        key=lambda item: (
            float(item[1].get("confidence", 0.0)),
            1 if item[0] == "llm" else 0,
            1 if item[0] == "embedding" else 0,
            1 if item[0] == "keyword" else 0,
        ),
        reverse=True,
    )
    return ranked[0][0] if ranked else "llm"


def _merge_candidate_routes(
    selected_route: str,
    llm_plan: RoutePlan,
) -> list[str]:
    return normalize_candidate_routes(selected_route, [selected_route, *llm_plan.candidate_routes])


def _merge_slots(
    selected_route: str,
    llm_plan: RoutePlan,
    keyword_plan: RoutePlan | None,
    candidate_routes: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    merged_slots = _merged_slots_for_route(selected_route, llm_plan, keyword_plan)
    slots_by_route: dict[str, dict[str, Any]] = {}
    for route in candidate_routes:
        slots_by_route[route] = _merged_slots_for_route(route, llm_plan, keyword_plan)
    return merged_slots, slots_by_route


def _merged_slots_for_route(route: str, llm_plan: RoutePlan, keyword_plan: RoutePlan | None) -> dict[str, Any]:
    slots = _plan_slots_for_route(llm_plan, route)
    keyword_context = _keyword_context_slots_for_route(keyword_plan, route) if keyword_plan is not None else {}
    for key, value in keyword_context.items():
        if _is_empty_slot(slots.get(key)):
            slots[key] = value
    return slots


def _keyword_context_slots_for_route(keyword_plan: RoutePlan, route: str) -> dict[str, Any]:
    slots = _plan_slots_for_route(keyword_plan, keyword_plan.primary_route)
    if route != keyword_plan.primary_route:
        slots = _merge_missing_slots(slots, _plan_slots_for_route(keyword_plan, route))
    return {
        key: value
        for key, value in slots.items()
        if key in CONTEXT_ONLY_SLOTS and not _is_empty_slot(value)
    }


def _has_context_only_enrichment(
    llm_plan: RoutePlan,
    keyword_plan: RoutePlan | None,
    candidate_routes: list[str],
) -> bool:
    if keyword_plan is None:
        return False
    for route in candidate_routes:
        llm_slots = _plan_slots_for_route(llm_plan, route)
        final_slots = _merged_slots_for_route(route, llm_plan, keyword_plan)
        for key in CONTEXT_ONLY_SLOTS:
            if _is_empty_slot(llm_slots.get(key)) and not _is_empty_slot(final_slots.get(key)):
                return True
    return False


def _merge_missing_slots(base: dict[str, Any], preferred: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in preferred.items():
        if value is not None and value != "":
            merged[key] = value
    return merged


def _slot_provenance(
    llm_plan: RoutePlan,
    keyword_plan: RoutePlan | None,
    candidate_routes: list[str],
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Explain where each final slot came from without changing fusion behavior."""
    provenance: dict[str, dict[str, str]] = {}
    repair_reasons: list[str] = []
    for route in candidate_routes:
        final_slots = _merged_slots_for_route(route, llm_plan, keyword_plan)
        llm_slots = _plan_slots_for_route(llm_plan, route)
        route_provenance: dict[str, str] = {}
        for key, final_value in final_slots.items():
            llm_value = llm_slots.get(key)
            llm_matches = _slot_value_matches(llm_value, final_value)
            if llm_matches:
                source = "llm"
            elif keyword_plan is not None and key in CONTEXT_ONLY_SLOTS:
                source = "keyword_context"
            else:
                source = "unattributed"
            route_provenance[key] = source
        if route_provenance:
            provenance[route] = route_provenance
    return provenance, list(dict.fromkeys(repair_reasons))


def _plan_slots_for_route(plan: RoutePlan, route: str) -> dict[str, Any]:
    slots = dict(plan.slots_by_route.get(route) or {})
    if route == plan.primary_route:
        slots = _merge_missing_slots(plan.slots, slots)
    return slots


def _is_empty_slot(value: Any) -> bool:
    return value is None or value == ""


def _slot_value_matches(left: Any, right: Any) -> bool:
    if _is_empty_slot(left) or _is_empty_slot(right):
        return _is_empty_slot(left) and _is_empty_slot(right)
    return str(left) == str(right)


def _route_action_consistent(selected_route: str, action: str, risk_flags: list[str]) -> bool:
    if any(flag in HANDOFF_RISK_FLAGS for flag in risk_flags):
        if (
            selected_route == "after_sales"
            and set(risk_flags).intersection(AFTER_SALES_DOMAIN_HANDOFF_RISK_FLAGS)
            and "privacy_risk" not in risk_flags
        ):
            return action == "handoff"
        return selected_route == "human_handoff" and action == "handoff"
    if any(flag in UNSUPPORTED_FACT_RISK_FLAGS for flag in risk_flags):
        return selected_route != "human_handoff" and action in {"refuse_unsupported_claim", "ask_clarification"}
    if selected_route == "human_handoff":
        return action == "handoff"
    return action in {"answer_with_evidence", "refuse_unsupported_claim", "ask_clarification"}
