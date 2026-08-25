from datetime import datetime, timezone

from mcp.tool_manager import MCPToolManager
from mcp.tools.exchange_tools import StaticExchangeRateProvider


def test_exchange_rate_tool_returns_auditable_evidence():
    provider = StaticExchangeRateProvider(
        rates={"USD/CNY": {"rate": "7.1800", "as_of": "2026-08-09T00:00:00+00:00"}},
        now=datetime(2026, 8, 9, tzinfo=timezone.utc),
        max_age_s=3600,
    )
    manager = MCPToolManager.with_default_tools(exchange_rate_provider=provider)

    result = manager.call(
        "exchange_rate_lookup",
        {"base_currency": "USD", "quote_currency": "CNY"},
    )

    assert result.status == "ok"
    assert result.data["rate"] == "7.1800"
    assert result.data["provider"] == "static_fixture"
    assert result.data["source_url"]
    assert result.evidence[0].claim_type == "exchange_rate"
    assert result.evidence[0].value["rate"] == "7.1800"


def test_exchange_rate_tool_marks_stale_rate_without_using_it_as_fresh():
    provider = StaticExchangeRateProvider(
        rates={"USD/CNY": {"rate": "7.1800", "as_of": "2026-08-01T00:00:00+00:00"}},
        now=datetime(2026, 8, 9, tzinfo=timezone.utc),
        max_age_s=3600,
    )
    manager = MCPToolManager.with_default_tools(exchange_rate_provider=provider)

    result = manager.call(
        "exchange_rate_lookup",
        {"base_currency": "USD", "quote_currency": "CNY"},
    )

    assert result.status == "ok"
    assert result.data["stale"] is True
    assert result.evidence[0].value["stale"] is True


def test_exchange_rate_tool_rejects_unknown_currency_pair():
    provider = StaticExchangeRateProvider(rates={})
    manager = MCPToolManager.with_default_tools(exchange_rate_provider=provider)

    result = manager.call(
        "exchange_rate_lookup",
        {"base_currency": "GBP", "quote_currency": "CNY"},
    )

    assert result.status == "error"
    assert result.error_code == "exchange_rate_not_found"
