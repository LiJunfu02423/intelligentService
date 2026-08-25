from __future__ import annotations

import re
from typing import Any

from api.schemas import ToolResult
from mcp.tool_manager import MCPToolManager


def run(slots: dict, manager: MCPToolManager, message: str) -> list[ToolResult]:
    results = [
        manager.call(
            "product_search",
            {
                "query": message,
                "category": slots.get("category"),
                "brand": slots.get("brand"),
                "budget": _comparable_budget_limit(slots),
                "skill_level": slots.get("skill_level"),
            },
        )
    ]
    products = results[0].data.get("products", [])
    for product in products:
        results.append(manager.call("price_lookup", {"product_id": product["product_id"]}))
    results[0].data["selected_product_id"] = None
    results[0].data["budget_limit"] = _comparable_budget_limit(slots)
    results[0].data["budget_currency"] = _budget_currency(slots)
    results[0].data["budget_comparable"] = _budget_is_comparable(slots)
    results[0].data["budget_match"] = False
    return results


def _budget_limit(slots: dict[str, Any]) -> int | None:
    value = slots.get("budget")
    if value is None:
        return None
    match = re.search(r"\d{2,5}", str(value))
    return int(match.group(0)) if match else None


def _budget_currency(slots: dict[str, Any]) -> str | None:
    value = slots.get("budget_currency")
    if value is None:
        return None
    currency = str(value).strip().upper()
    return currency if currency in {"CNY", "USD"} else None


def _budget_is_comparable(slots: dict[str, Any]) -> bool:
    currency = _budget_currency(slots)
    return currency is None or currency == "USD"


def _comparable_budget_limit(slots: dict[str, Any]) -> int | None:
    return _budget_limit(slots) if _budget_is_comparable(slots) else None
