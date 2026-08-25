from __future__ import annotations

from agent.workflow.business_agents import BusinessAgent, BusinessAgentRegistry
import pytest

from core.llm_client import FakeLLMClient, LLMServiceUnavailable
from mcp.tool_manager import MCPToolManager


def test_agent_pool_selects_healthier_instance_within_same_route():
    from agent.workflow.agent_pool import AgentPool

    pool = AgentPool("product_qa")
    pool.register("product-qa-unhealthy", object(), capabilities={"catalog"})
    pool.register("product-qa-healthy", object(), capabilities={"catalog"})
    for _ in range(3):
        pool.record("product-qa-unhealthy", success=False, latency_ms=100, fallback_used=True)

    selected = pool.select(required_capabilities={"catalog"})

    assert selected.agent_id == "product-qa-healthy"
    assert selected.route == "product_qa"
    snapshot = pool.stats_snapshot()
    assert snapshot["product-qa-unhealthy"]["consecutive_fails"] == 3
    assert snapshot["product-qa-healthy"]["enabled"] is True


def test_registry_retries_only_a_same_route_pool_instance():
    def broken_handler(slots, tool_manager, message, user_id):
        raise RuntimeError("primary instance down")

    def healthy_handler(slots, tool_manager, message, user_id):
        return []

    registry = BusinessAgentRegistry(
        {"product_qa": BusinessAgent(route="product_qa", handler=broken_handler)},
        llm=FakeLLMClient(),
    )
    registry.register_agent(
        "product_qa",
        BusinessAgent(route="product_qa", handler=healthy_handler),
        agent_id="product-qa-secondary",
    )

    result = registry.run(
        "product_qa",
        slots={"category": "racket"},
        tool_manager=MCPToolManager.with_default_tools(),
        message="这款球拍多重",
        user_id="user-123",
    )

    assert result.route == "product_qa"
    assert result.success is True
    assert result.metadata()["agent_id"] == "product-qa-secondary"
    assert result.metadata()["attempted_agent_ids"] == ["product_qa-default", "product-qa-secondary"]
    assert "general" not in result.metadata()["attempted_agent_ids"]


def test_registry_propagates_internal_error_when_no_same_route_instance_is_healthy():
    def broken_handler(slots, tool_manager, message, user_id):
        raise RuntimeError("product qa unavailable")

    registry = BusinessAgentRegistry(
        {"product_qa": BusinessAgent(route="product_qa", handler=broken_handler)}
    )

    with pytest.raises(RuntimeError, match="product qa unavailable"):
        registry.run(
            "product_qa",
            slots={"category": "racket"},
            tool_manager=MCPToolManager.with_default_tools(),
            message="这款球拍多重",
            user_id="user-123",
        )


def test_registry_preserves_llm_unavailable_for_the_api_503_contract():
    def unavailable_handler(slots, tool_manager, message, user_id):
        raise LLMServiceUnavailable(error_code="llm_http_error")

    registry = BusinessAgentRegistry(
        {"product_qa": BusinessAgent(route="product_qa", handler=unavailable_handler)}
    )

    try:
        registry.run(
            "product_qa",
            slots={"category": "racket"},
            tool_manager=MCPToolManager.with_default_tools(),
            message="这款球拍多重",
            user_id="user-123",
        )
    except LLMServiceUnavailable as exc:
        assert exc.error_code == "llm_http_error"
    else:
        raise AssertionError("expected LLMServiceUnavailable")
