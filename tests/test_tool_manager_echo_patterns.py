from api.schemas import ToolResult
from mcp.tool_manager import MCPToolManager


def test_tool_cache_returns_cached_result_for_same_args():
    calls = {"count": 0}
    manager = MCPToolManager()

    def handler(**kwargs):
        calls["count"] += 1
        return ToolResult(tool_name="cached", source_system="test", status="ok", data={"count": calls["count"]})

    manager.register("cached", handler, cache_ttl_s=60)

    first = manager.call("cached", {"product_id": "p1"})
    second = manager.call("cached", {"product_id": "p1"})

    assert first.data == {"count": 1}
    assert second.data == {"count": 1}
    assert second.cached is True
    assert calls["count"] == 1


def test_tool_schema_validation_rejects_wrong_param_type_safely():
    manager = MCPToolManager()

    def handler(**kwargs):
        raise AssertionError("handler must not run")

    manager.register(
        "schema_tool",
        handler,
        schema={"required": ["product_id"], "properties": {"product_id": {"type": "string"}}},
    )

    result = manager.call("schema_tool", {"product_id": 123})

    assert result.status == "error"
    assert result.error_code == "tool_param_invalid"
    assert result.evidence == []


def test_default_tools_register_contracts():
    manager = MCPToolManager.with_default_tools()

    contracts = manager.contracts()

    assert contracts["product_search"]["schema"]["required"] == ["query"]
    assert contracts["price_lookup"]["cache_ttl_s"] > 0
    assert contracts["inventory_lookup"]["cache_ttl_s"] > 0
    assert contracts["order_status_lookup"]["timeout_s"] > 0
    assert contracts["order_status_lookup"]["schema"]["required"] == ["order_id", "user_id"]
    assert contracts["policy_lookup"]["fallback"] is True


def test_default_tool_param_validation_uses_schema():
    manager = MCPToolManager.with_default_tools()

    result = manager.call("order_status_lookup", {})

    assert result.status == "error"
    assert result.error_code == "tool_param_invalid"


def test_product_search_timeout_has_a_separate_configurable_local_retrieval_budget():
    manager = MCPToolManager.with_default_tools(product_search_timeout_s=30)

    contracts = manager.contracts()

    assert contracts["product_search"]["timeout_s"] == 30
    assert contracts["price_lookup"]["timeout_s"] == 2


def test_tool_timeout_returns_safe_error():
    import time

    manager = MCPToolManager()

    def slow_handler(**kwargs):
        time.sleep(0.2)
        return ToolResult(tool_name="slow", source_system="test", status="ok")

    manager.register("slow", slow_handler, timeout_s=0.01)

    result = manager.call("slow", {})

    assert result.status == "error"
    assert result.error_code == "tool_timeout"
    assert result.safe_user_message
