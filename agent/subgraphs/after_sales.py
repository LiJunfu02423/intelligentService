from __future__ import annotations

from api.schemas import ToolResult
from mcp.tool_manager import MCPToolManager
from agent.workflow.slot_normalizer import normalize_slots_for_route


def run(slots: dict, manager: MCPToolManager) -> list[ToolResult]:
    slots = normalize_slots_for_route("after_sales", slots)
    return [manager.call("policy_lookup", {"issue_type": slots.get("issue_type", "return")})]
