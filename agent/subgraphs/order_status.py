from __future__ import annotations

from api.schemas import ToolResult
from mcp.tool_manager import MCPToolManager


def run(slots: dict, manager: MCPToolManager, user_id: str) -> list[ToolResult]:
    order_id = slots.get("order_id", "")
    results = [manager.call("order_status_lookup", {"order_id": order_id, "user_id": user_id})]
    if any(word in str(slots).lower() for word in ["物流", "logistics", "shipping"]):
        results.append(manager.call("logistics_lookup", {"order_id": order_id, "user_id": user_id}))
    return results
