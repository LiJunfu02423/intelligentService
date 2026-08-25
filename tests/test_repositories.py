import json

import httpx
import pytest

from mcp.repositories import FallbackCommerceRepository, HTTPCommerceRepository, JSONLCommerceRepository
from mcp.repository_factory import make_commerce_repository
from mcp.tool_manager import MCPToolManager
from core.config import Settings
from monitor.span_recorder import SpanRecorder


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def test_jsonl_repository_loads_products_prices_inventory_orders_logistics_and_policies(tmp_path):
    _write_jsonl(
        tmp_path / "products.jsonl",
        [
            {
                "product_id": "custom_racket_001",
                "name": "Custom 100 网球拍",
                "category": "racket",
                "brand": "Custom",
                "skill_level": "beginner",
                "updated_at": "2026-07-20",
            }
        ],
    )
    _write_jsonl(tmp_path / "prices.jsonl", [{"product_id": "custom_racket_001", "price": 777, "currency": "CNY", "updated_at": "2026-07-20"}])
    _write_jsonl(tmp_path / "inventory.jsonl", [{"product_id": "custom_racket_001", "stock": 9, "warehouse": "测试仓", "updated_at": "2026-07-20"}])
    _write_jsonl(tmp_path / "orders.jsonl", [{"order_id": "T999", "user_id": "u1", "status": "已发货", "items": ["custom_racket_001"], "updated_at": "2026-07-20"}])
    _write_jsonl(tmp_path / "logistics.jsonl", [{"order_id": "T999", "carrier": "测试快递", "tracking_no": "X1", "status": "运输中", "updated_at": "2026-07-20"}])
    _write_jsonl(tmp_path / "policies.jsonl", [{"policy_id": "p_return", "issue_type": "return", "title": "测试退货", "content": "测试政策", "updated_at": "2026-07-20"}])

    repo = JSONLCommerceRepository(tmp_path)

    assert repo.search_products(query="Custom 网球拍")[0]["product_id"] == "custom_racket_001"
    assert repo.get_price("custom_racket_001")["price"] == 777
    assert repo.get_inventory("custom_racket_001")["stock"] == 9
    assert repo.get_order("T999")["user_id"] == "u1"
    assert repo.get_logistics("T999")["carrier"] == "测试快递"
    assert repo.get_policy("return")["policy_id"] == "p_return"


def test_jsonl_repository_does_not_fallback_unknown_policy_to_first_policy(tmp_path):
    _write_jsonl(
        tmp_path / "policies.jsonl",
        [{"policy_id": "p_return", "issue_type": "return", "title": "测试退货", "content": "测试政策", "updated_at": "2026-07-20"}],
    )

    repo = JSONLCommerceRepository(tmp_path)

    assert repo.get_policy("address_change") is None


def test_tool_manager_can_use_injected_repository_instead_of_hardcoded_data(tmp_path):
    _write_jsonl(
        tmp_path / "products.jsonl",
        [
            {
                "product_id": "custom_racket_001",
                "name": "Custom 100 网球拍",
                "category": "racket",
                "brand": "Custom",
                "skill_level": "beginner",
                "updated_at": "2026-07-20",
            }
        ],
    )
    _write_jsonl(tmp_path / "prices.jsonl", [{"product_id": "custom_racket_001", "price": 777, "currency": "CNY", "updated_at": "2026-07-20"}])
    _write_jsonl(tmp_path / "inventory.jsonl", [{"product_id": "custom_racket_001", "stock": 9, "warehouse": "测试仓", "updated_at": "2026-07-20"}])
    _write_jsonl(tmp_path / "orders.jsonl", [])
    _write_jsonl(tmp_path / "logistics.jsonl", [])
    _write_jsonl(tmp_path / "policies.jsonl", [])
    repo = JSONLCommerceRepository(tmp_path)
    manager = MCPToolManager.with_default_tools(repository=repo)

    products = manager.call("product_search", {"query": "Custom 网球拍", "category": "racket"})
    price = manager.call("price_lookup", {"product_id": "custom_racket_001"})
    inventory = manager.call("inventory_lookup", {"product_id": "custom_racket_001"})

    assert products.data["products"][0]["name"] == "Custom 100 网球拍"
    assert products.evidence[0].source_id == "custom_racket_001"
    assert price.data["price"] == 777
    assert price.evidence[0].claim_type == "price"
    assert inventory.data["warehouse"] == "测试仓"


def test_http_repository_maps_remote_data_and_never_exposes_api_key():
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer commerce-secret"
        if request.url.path == "/products":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "product_id": "remote_racket_001",
                            "name": "Remote 网球拍",
                            "category": "racket",
                            "brand": "Remote",
                            "skill_level": "beginner",
                            "updated_at": "2026-07-20",
                        }
                    ]
                },
            )
        return httpx.Response(404, json={})

    repo = HTTPCommerceRepository(
        base_url="https://commerce.example.test",
        api_key="commerce-secret",
        transport=httpx.MockTransport(handler),
    )

    result = repo.search_products(query="Remote 网球拍", category="racket")

    assert result[0]["product_id"] == "remote_racket_001"
    assert "commerce-secret" not in repr(repo)
    assert requests[0].url.path == "/products"


def test_repository_factory_rejects_incomplete_http_configuration(tmp_path):
    settings = Settings(
        commerce_backend="http",
        commerce_base_url="",
        commerce_api_key="",
        commerce_mock_dir=str(tmp_path),
    )

    with pytest.raises(ValueError, match="requires COMMERCE_BASE_URL and COMMERCE_API_KEY"):
        make_commerce_repository(settings)


def test_repository_factory_uses_authoritative_http_by_default(tmp_path):
    settings = Settings(
        commerce_backend="http",
        commerce_base_url="https://commerce.example.test",
        commerce_api_key="commerce-secret",
        commerce_mock_dir=str(tmp_path),
    )

    repo = make_commerce_repository(settings)

    assert isinstance(repo, HTTPCommerceRepository)
    assert not isinstance(repo, FallbackCommerceRepository)


def test_repository_factory_allows_mock_fallback_only_when_explicitly_enabled(tmp_path):
    settings = Settings(
        commerce_backend="http",
        commerce_base_url="https://commerce.example.test",
        commerce_api_key="commerce-secret",
        commerce_mock_dir=str(tmp_path),
        commerce_allow_mock_fallback=True,
    )

    repo = make_commerce_repository(settings)

    assert settings.commerce_allow_mock_fallback is True
    assert isinstance(repo, FallbackCommerceRepository)


def test_fallback_repository_uses_jsonl_on_http_503_without_leaking_error(tmp_path):
    _write_jsonl(
        tmp_path / "products.jsonl",
        [
            {
                "product_id": "fallback_racket_001",
                "name": "Fallback 网球拍",
                "category": "racket",
                "brand": "Fallback",
                "skill_level": "beginner",
                "updated_at": "2026-07-20",
            }
        ],
    )
    _write_jsonl(tmp_path / "prices.jsonl", [])
    _write_jsonl(tmp_path / "inventory.jsonl", [])
    _write_jsonl(tmp_path / "orders.jsonl", [])
    _write_jsonl(tmp_path / "logistics.jsonl", [])
    _write_jsonl(tmp_path / "policies.jsonl", [])

    def handler(request):
        return httpx.Response(503, json={"error": "remote down"})

    primary = HTTPCommerceRepository(
        base_url="https://commerce.example.test",
        api_key="commerce-secret",
        transport=httpx.MockTransport(handler),
    )
    fallback = JSONLCommerceRepository(tmp_path)
    repo = FallbackCommerceRepository(primary=primary, fallback=fallback)

    products = repo.search_products(query="Fallback 网球拍", category="racket")

    assert products[0]["product_id"] == "fallback_racket_001"
    assert repo.last_fallback_reason == "HTTPStatusError"
    assert "commerce-secret" not in repr(repo)


def test_fallback_repository_preserves_http_404_as_not_found(tmp_path):
    def handler(request):
        return httpx.Response(404, json={})

    primary = HTTPCommerceRepository(
        base_url="https://commerce.example.test",
        api_key="commerce-secret",
        transport=httpx.MockTransport(handler),
    )
    fallback = JSONLCommerceRepository(tmp_path)
    repo = FallbackCommerceRepository(primary=primary, fallback=fallback)

    assert repo.get_price("missing") is None
    assert repo.last_fallback_reason is None


def test_tool_span_marks_repository_fallback_without_failing_tool(tmp_path):
    _write_jsonl(
        tmp_path / "products.jsonl",
        [
            {
                "product_id": "fallback_racket_001",
                "name": "Fallback 网球拍",
                "category": "racket",
                "brand": "Fallback",
                "skill_level": "beginner",
                "updated_at": "2026-07-20",
            }
        ],
    )
    for name in ["prices", "inventory", "orders", "logistics", "policies"]:
        _write_jsonl(tmp_path / f"{name}.jsonl", [])

    primary = HTTPCommerceRepository(
        base_url="https://commerce.example.test",
        api_key="commerce-secret",
        transport=httpx.MockTransport(lambda request: httpx.Response(503, json={})),
    )
    repo = FallbackCommerceRepository(primary=primary, fallback=JSONLCommerceRepository(tmp_path))
    recorder = SpanRecorder("trace-fallback")
    manager = MCPToolManager.with_default_tools(repository=repo, span_recorder=recorder)

    result = manager.call("product_search", {"query": "Fallback 网球拍", "category": "racket"})

    assert result.status == "ok"
    span = recorder.summary()["spans"][0]
    assert span["success"] is True
    assert span["error_code"] == "commerce_fallback:HTTPStatusError"


def test_authoritative_http_failure_returns_error_without_mock_evidence():
    repository = HTTPCommerceRepository(
        base_url="https://commerce.example.test",
        api_key="commerce-secret",
        transport=httpx.MockTransport(lambda request: httpx.Response(503, json={"error": "remote down"})),
    )
    recorder = SpanRecorder("trace-authoritative-http")
    manager = MCPToolManager.with_default_tools(repository=repository, span_recorder=recorder)

    result = manager.call("price_lookup", {"product_id": "remote_racket_001"})

    assert result.status == "error"
    assert result.data == {}
    assert result.evidence == []
    span = recorder.summary()["spans"][0]
    assert span["success"] is False
    assert not str(span["error_code"]).startswith("commerce_fallback:")
