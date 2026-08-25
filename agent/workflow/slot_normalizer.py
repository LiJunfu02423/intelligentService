from __future__ import annotations

from typing import Any


def normalize_slots_for_route(route: str, slots: dict[str, Any]) -> dict[str, Any]:
    """Compatibility boundary that preserves LLM-owned business semantics."""
    del route
    return dict(slots)


def normalize_route_plan_slots(plan):
    """Retain the legacy entry point without rewriting or copying route slots."""
    return plan
