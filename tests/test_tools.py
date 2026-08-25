from mcp.tool_manager import MCPToolManager


def test_product_price_inventory_tools_return_evidence():
    manager = MCPToolManager.with_default_tools()

    products = manager.call("product_search", {"query": "新手 网球拍"})
    price = manager.call("price_lookup", {"product_id": "racket_beginner_001"})
    inventory = manager.call("inventory_lookup", {"product_id": "racket_beginner_001"})

    assert products.status == "ok"
    assert products.evidence[0].claim_type == "product_fact"
    assert price.evidence[0].claim_type == "price"
    assert inventory.evidence[0].claim_type == "inventory"


def test_order_tool_is_user_scoped():
    manager = MCPToolManager.with_default_tools()

    ok = manager.call("order_status_lookup", {"order_id": "T20260726001", "user_id": "user-123"})
    denied = manager.call("order_status_lookup", {"order_id": "T20260726001", "user_id": "other"})

    assert ok.status == "ok"
    assert ok.evidence[0].claim_type == "order_status"
    assert denied.status == "forbidden"
    assert denied.evidence == []


def test_policy_tool_returns_policy_evidence_and_not_found_is_safe():
    manager = MCPToolManager.with_default_tools()

    policy = manager.call("policy_lookup", {"issue_type": "return"})
    missing = manager.call("price_lookup", {"product_id": "missing"})

    assert policy.status == "ok"
    assert policy.evidence[0].claim_type == "policy"
    assert missing.status == "not_found"
    assert missing.safe_user_message
