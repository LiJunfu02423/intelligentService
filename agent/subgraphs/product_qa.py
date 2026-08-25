from __future__ import annotations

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
                "skill_level": slots.get("skill_level"),
            },
        )
    ]
    products = results[0].data.get("products", [])
    selected_product_id = products[0]["product_id"] if products else None
    results[0].data["selected_product_id"] = selected_product_id
    if selected_product_id and _asks_inventory(message):
        results.append(manager.call("inventory_lookup", {"product_id": selected_product_id}))
    if selected_product_id and _asks_price(message):
        results.append(manager.call("price_lookup", {"product_id": selected_product_id}))
    return results


def _asks_inventory(message: str) -> bool:
    text = message.lower()
    return any(token in text for token in ["库存", "有货", "现货", "stock", "available"])


def _asks_price(message: str) -> bool:
    text = message.lower()
    return any(token in text for token in ["价格", "多少钱", "售价", "price"])
