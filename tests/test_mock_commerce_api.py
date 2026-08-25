from fastapi.testclient import TestClient

from api.mock_commerce import create_mock_commerce_app


def test_mock_commerce_products_endpoint_filters_catalog():
    client = TestClient(create_mock_commerce_app())

    response = client.get("/products", params={"query": "新手 网球拍", "category": "racket", "limit": 2})

    assert response.status_code == 200
    payload = response.json()
    assert payload["items"]
    assert payload["items"][0]["category"] == "racket"


def test_mock_commerce_price_inventory_order_and_policy_endpoints():
    client = TestClient(create_mock_commerce_app())

    price = client.get("/prices/racket_beginner_001")
    inventory = client.get("/inventory/racket_beginner_001")
    order = client.get("/orders/T20260726001")
    logistics = client.get("/logistics/T20260726001")
    policy = client.get("/policies/return")

    assert price.status_code == 200
    assert price.json()["price"] == 899
    assert inventory.status_code == 200
    assert inventory.json()["stock"] == 24
    assert order.status_code == 200
    assert order.json()["user_id"] == "user-123"
    assert logistics.status_code == 200
    assert logistics.json()["carrier"] == "顺丰"
    assert policy.status_code == 200
    assert policy.json()["policy_id"] == "policy_return_7d"


def test_mock_commerce_missing_resources_return_404():
    client = TestClient(create_mock_commerce_app())

    assert client.get("/prices/missing").status_code == 404
    assert client.get("/orders/missing").status_code == 404
