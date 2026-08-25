from __future__ import annotations

from core.config import Settings
from mcp.catalog_repository import CatalogRepository
from mcp.repositories import FallbackCommerceRepository, HTTPCommerceRepository, JSONLCommerceRepository


def make_commerce_repository(settings: Settings):
    if settings.commerce_backend == "jsonl":
        return JSONLCommerceRepository(settings.commerce_mock_dir)
    if not settings.commerce_base_url or not settings.commerce_api_key.get_secret_value():
        raise ValueError("COMMERCE_BACKEND=http requires COMMERCE_BASE_URL and COMMERCE_API_KEY")

    primary = HTTPCommerceRepository(
        base_url=settings.commerce_base_url,
        api_key=settings.commerce_api_key,
        timeout_s=settings.commerce_timeout_s,
    )
    if not settings.commerce_allow_mock_fallback:
        return primary
    return FallbackCommerceRepository(
        primary=primary,
        fallback=JSONLCommerceRepository(settings.commerce_mock_dir),
    )


def make_catalog_repository(settings: Settings) -> CatalogRepository | None:
    if settings.catalog_backend == "disabled":
        return None
    return CatalogRepository(settings.catalog_path)
