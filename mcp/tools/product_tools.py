from __future__ import annotations

from api.schemas import Evidence, ToolResult
from agent.workflow.catalog_resolution import resolve_product_entity
from mcp.catalog_repository import CatalogRepository
from mcp.product_family_retriever import ProductFamilyRetriever
from mcp.repositories import JSONLCommerceRepository


def search_products(
    query: str = "",
    category: str | None = None,
    brand: str | None = None,
    skill_level: str | None = None,
    budget: str | int | float | None = None,
    budget_currency: str | None = None,
    repository: JSONLCommerceRepository | None = None,
    catalog_repository: CatalogRepository | None = None,
    family_retriever: ProductFamilyRetriever | None = None,
    **_: object,
) -> ToolResult:
    referenced_products: list[dict] = []
    family_trace: dict | None = None
    if catalog_repository:
        referenced_products = catalog_repository.resolve_named_product_families(query)
        if family_retriever is not None:
            family_result = family_retriever.search(
                query,
                category=category,
                brand=brand,
                skill_level=skill_level,
                budget=budget,
                budget_currency=budget_currency,
                limit=20,
            )
            matches = family_result.products
            family_trace = family_result.trace
        else:
            matches = None
        entity_candidates = catalog_repository.search_product_families(query=query, brand=brand, limit=20)
        entity_match = resolve_product_entity(query, entity_candidates, requested_category=category)
        if entity_match["kind"] == "exact":
            selected_id = entity_match["selected_product_id"]
            eligible_entities = catalog_repository.search_product_families(
                query=query,
                category=None,
                brand=brand,
                skill_level=skill_level,
                budget=budget,
                limit=20,
            )
            exact_matches = [item for item in eligible_entities if item.get("product_id") == selected_id]
            if exact_matches:
                matches = exact_matches
            elif matches is not None:
                matches = _expand_exact_family_variant(matches, selected_id, catalog_repository)
        elif matches is None:
            matches = catalog_repository.search_product_families(
                query=query,
                category=category,
                brand=brand,
                skill_level=skill_level,
                budget=budget,
            )
    else:
        repo = repository or JSONLCommerceRepository()
        matches = repo.search_products(query=query, category=category, brand=brand, skill_level=skill_level)
        entity_match = resolve_product_entity(query, matches, requested_category=category)
    if not matches:
        reason = "skill_level_no_match" if skill_level else "catalog_no_match"
        return ToolResult(
            tool_name="product_search",
            source_system="product_catalog",
            status="not_found",
            safe_user_message="暂时没有找到匹配商品，可以调整预算、品牌或品类再试。",
            data={
                "reason": reason,
                "requested_skill_level": skill_level,
                "products": [],
                "referenced_products": referenced_products,
                "product_family_retrieval": family_trace,
            },
            evidence=_product_fact_evidence(referenced_products),
        )
    evidence_products = _unique_products([*matches[:3], *referenced_products])
    return ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={
            "products": matches[:3],
            "entity_match": entity_match,
            "referenced_products": referenced_products,
            "product_family_retrieval": family_trace,
        },
        evidence=_product_fact_evidence(evidence_products),
    )


def _unique_products(products: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for product in products:
        product_id = product.get("product_id")
        if not product_id or str(product_id) in seen:
            continue
        seen.add(str(product_id))
        unique.append(product)
    return unique


def _expand_exact_family_variant(
    matches: list[dict], selected_id: str | None, catalog_repository: CatalogRepository
) -> list[dict]:
    if not selected_id:
        return []
    for family in matches:
        variant_ids = family.get("variant_product_ids") or []
        if str(selected_id) not in {str(item) for item in variant_ids}:
            continue
        product = catalog_repository.get_product(str(selected_id))
        if product is None:
            return []
        expanded = dict(product)
        expanded["family_id"] = family.get("family_id")
        expanded["variant_product_ids"] = list(variant_ids)
        expanded["variant_count"] = len(variant_ids)
        return [expanded]
    return []


def _product_fact_evidence(products: list[dict]) -> list[Evidence]:
    return [
        Evidence(
            claim_type="product_fact",
            source_id=str(item["product_id"]),
            value=item,
            updated_at=item.get("updated_at"),
        )
        for item in _unique_products(products)
        if item.get("product_id")
    ]


def lookup_price(
    product_id: str,
    repository: JSONLCommerceRepository | None = None,
    catalog_repository: CatalogRepository | None = None,
    **_: object,
) -> ToolResult:
    repo = repository or JSONLCommerceRepository()
    price = repo.get_price(product_id)
    if not price and catalog_repository:
        product = catalog_repository.get_product(product_id)
        if product and product.get("store_price_usd") is not None:
            price = {
                "product_id": product_id,
                "price": product["store_price_usd"],
                "currency": "USD",
                "price_source": "catalog",
                "updated_at": product.get("updated_at"),
            }
    if not price:
        return ToolResult(
            tool_name="price_lookup",
            source_system="pricing",
            status="not_found",
            safe_user_message="暂时查不到该商品的实时价格，具体价格请以商品页为准。",
        )
    return ToolResult(
        tool_name="price_lookup",
        source_system="pricing",
        status="ok",
        data={"product_id": product_id, **price},
        evidence=[Evidence(claim_type="price", source_id=product_id, value=price, updated_at=price["updated_at"])],
    )


def lookup_inventory(
    product_id: str,
    repository: JSONLCommerceRepository | None = None,
    **_: object,
) -> ToolResult:
    repo = repository or JSONLCommerceRepository()
    inventory = repo.get_inventory(product_id)
    if not inventory:
        return ToolResult(
            tool_name="inventory_lookup",
            source_system="inventory",
            status="not_found",
            safe_user_message="暂时查不到该商品库存，是否有货请以商品页为准。",
        )
    return ToolResult(
        tool_name="inventory_lookup",
        source_system="inventory",
        status="ok",
        data={"product_id": product_id, **inventory},
        evidence=[
            Evidence(claim_type="inventory", source_id=product_id, value=inventory, updated_at=inventory["updated_at"])
        ],
    )
