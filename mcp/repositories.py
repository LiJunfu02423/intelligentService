from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr


DEFAULT_MOCK_DIR = Path(__file__).resolve().parents[1] / "knowledge_base" / "mock"


class JSONLCommerceRepository:
    def __init__(self, base_dir: str | Path = DEFAULT_MOCK_DIR):
        self.base_dir = Path(base_dir)
        self.products = _read_jsonl(self.base_dir / "products.jsonl")
        self.prices = _index(_read_jsonl(self.base_dir / "prices.jsonl"), "product_id")
        self.inventory = _index(_read_jsonl(self.base_dir / "inventory.jsonl"), "product_id")
        self.orders = _index(_read_jsonl(self.base_dir / "orders.jsonl"), "order_id")
        self.logistics = _index(_read_jsonl(self.base_dir / "logistics.jsonl"), "order_id")
        self.policies = _read_jsonl(self.base_dir / "policies.jsonl")

    def search_products(
        self,
        query: str = "",
        category: str | None = None,
        brand: str | None = None,
        skill_level: str | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        query_tokens = _tokens(query)
        matches = []
        for product in self.products:
            if category and product.get("category") != category:
                continue
            if brand and str(product.get("brand", "")).lower() != str(brand).lower():
                continue
            if skill_level and product.get("skill_level") not in {skill_level, "all"}:
                continue
            if query_tokens and not _matches_product(product, query_tokens):
                continue
            matches.append(product)
        return matches[:limit]

    def get_price(self, product_id: str) -> dict[str, Any] | None:
        return self.prices.get(product_id)

    def get_inventory(self, product_id: str) -> dict[str, Any] | None:
        return self.inventory.get(product_id)

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        return self.orders.get(order_id)

    def get_logistics(self, order_id: str) -> dict[str, Any] | None:
        return self.logistics.get(order_id)

    def get_policy(self, issue_type: str = "return") -> dict[str, Any] | None:
        for policy in self.policies:
            if policy.get("issue_type") == issue_type:
                return policy
        return None


class HTTPCommerceRepository:
    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr = "",
        timeout_s: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if isinstance(api_key, SecretStr) else SecretStr(str(api_key))
        self.timeout_s = timeout_s
        self.transport = transport

    def __repr__(self) -> str:
        return f"HTTPCommerceRepository(base_url={self.base_url!r}, api_key=***, timeout_s={self.timeout_s!r})"

    def search_products(
        self,
        query: str = "",
        category: str | None = None,
        brand: str | None = None,
        skill_level: str | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        data = self._get(
            "/products",
            params={"query": query, "category": category, "brand": brand, "skill_level": skill_level, "limit": limit},
        )
        return data.get("items", data if isinstance(data, list) else [])

    def get_price(self, product_id: str) -> dict[str, Any] | None:
        return self._get_or_none(f"/prices/{product_id}")

    def get_inventory(self, product_id: str) -> dict[str, Any] | None:
        return self._get_or_none(f"/inventory/{product_id}")

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        return self._get_or_none(f"/orders/{order_id}")

    def get_logistics(self, order_id: str) -> dict[str, Any] | None:
        return self._get_or_none(f"/logistics/{order_id}")

    def get_policy(self, issue_type: str = "return") -> dict[str, Any] | None:
        return self._get_or_none(f"/policies/{issue_type}")

    def _get_or_none(self, path: str) -> dict[str, Any] | None:
        try:
            return self._get(path)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        clean_params = {key: value for key, value in (params or {}).items() if value is not None}
        with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
            response = client.get(
                f"{self.base_url}{path}",
                params=clean_params,
                headers=self._headers(),
            )
            response.raise_for_status()
            return response.json()

    def _headers(self) -> dict[str, str]:
        token = self.api_key.get_secret_value()
        return {"Authorization": f"Bearer {token}"} if token else {}


class FallbackCommerceRepository:
    def __init__(self, primary: HTTPCommerceRepository, fallback: JSONLCommerceRepository):
        self.primary = primary
        self.fallback = fallback
        self.last_fallback_reason: str | None = None

    def __repr__(self) -> str:
        return f"FallbackCommerceRepository(primary={self.primary!r}, fallback={self.fallback.__class__.__name__})"

    def search_products(
        self,
        query: str = "",
        category: str | None = None,
        brand: str | None = None,
        skill_level: str | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        return self._with_fallback(
            lambda repo: repo.search_products(
                query=query,
                category=category,
                brand=brand,
                skill_level=skill_level,
                limit=limit,
            )
        )

    def get_price(self, product_id: str) -> dict[str, Any] | None:
        return self._with_fallback(lambda repo: repo.get_price(product_id))

    def get_inventory(self, product_id: str) -> dict[str, Any] | None:
        return self._with_fallback(lambda repo: repo.get_inventory(product_id))

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        return self._with_fallback(lambda repo: repo.get_order(order_id))

    def get_logistics(self, order_id: str) -> dict[str, Any] | None:
        return self._with_fallback(lambda repo: repo.get_logistics(order_id))

    def get_policy(self, issue_type: str = "return") -> dict[str, Any] | None:
        return self._with_fallback(lambda repo: repo.get_policy(issue_type))

    def _with_fallback(self, operation):
        self.last_fallback_reason = None
        try:
            return operation(self.primary)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            self.last_fallback_reason = exc.__class__.__name__
            return operation(self.fallback)
        except (httpx.TimeoutException, httpx.NetworkError, httpx.TransportError) as exc:
            self.last_fallback_reason = exc.__class__.__name__
            return operation(self.fallback)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _index(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {str(row[key]): row for row in rows if key in row}


def _tokens(query: str) -> list[str]:
    normalized = query.lower()
    rough_tokens = normalized.replace("，", " ").replace("。", " ").replace("?", " ").replace("？", " ").split()
    tokens = list(rough_tokens)
    if "新手" in query or "初学" in query or "beginner" in normalized:
        tokens.append("beginner")
    if "网球拍" in query or "拍子" in query or "球拍" in query or "racket" in normalized:
        tokens.append("racket")
    if "网球鞋" in query or "鞋" in query or "shoes" in normalized:
        tokens.append("shoes")
    if "网球线" in query or "拍线" in query or "string" in normalized:
        tokens.append("string")
    if "网球包" in query or "包" in query or "bag" in normalized:
        tokens.append("bag")
    return [token for token in tokens if token]


def _matches_product(product: dict[str, Any], tokens: list[str]) -> bool:
    haystack = " ".join(str(value).lower() for value in product.values())
    return any(token.lower() in haystack for token in tokens)
