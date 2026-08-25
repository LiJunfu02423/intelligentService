from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from api.schemas import Evidence, ToolResult


CatalogResolutionKind = Literal[
    "exact_tool_match",
    "recommendation_candidates",
    "referenced_tool_matches",
    "retrieval_only_match",
    "no_match",
]
ProductEntityMatchKind = Literal["exact", "ambiguous", "no_match"]

_NON_ENTITY_TOKENS = {
    "a",
    "an",
    "and",
    "available",
    "adult",
    "bag",
    "before",
    "but",
    "can",
    "check",
    "confirm",
    "current",
    "do",
    "does",
    "for",
    "frame",
    "in",
    "inventory",
    "is",
    "junior",
    "need",
    "not",
    "now",
    "of",
    "order",
    "or",
    "price",
    "product",
    "racquet",
    "racket",
    "recommend",
    "shoe",
    "sure",
    "spec",
    "specs",
    "stock",
    "that",
    "the",
    "to",
    "want",
    "what",
    "with",
    "you",
}
_CATEGORY_TOKENS = {"bag", "ball", "grip", "racket", "shoe", "string"}
_BRAND_TOKENS = {"babolat", "dunlop", "head", "prince", "tecnifibre", "wilson", "yonex"}
_SPECIFICATION_PATTERN = re.compile(r"\b\d{1,2}\s*[xX]\s*\d{1,2}\b")
_TENSION_PATTERN = re.compile(r"\b\d{2}\s*(?:磅|lbs?|pounds?)\b", re.IGNORECASE)


@dataclass(frozen=True)
class CatalogResolution:
    kind: CatalogResolutionKind
    product_id: str | None = None
    product: dict[str, Any] = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)
    referenced_product_ids: list[str] = field(default_factory=list)
    recommendation_candidate_ids: list[str] = field(default_factory=list)
    allowed_claim_types: frozenset[str] = field(default_factory=frozenset)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "product_id": self.product_id,
            "product": dict(self.product),
            "evidence_ids": list(self.evidence_ids),
            "referenced_product_ids": list(self.referenced_product_ids),
            "recommendation_candidate_ids": list(self.recommendation_candidate_ids),
            "allowed_claim_types": sorted(self.allowed_claim_types),
        }


def resolve_catalog_resolution(
    tool_results: list[ToolResult],
    retrieval_evidence: list[Evidence],
    query: str = "",
    route: str = "",
) -> CatalogResolution:
    """Reconcile live catalog results with stable product-fact retrieval evidence."""
    exact_product = _selected_tool_product(tool_results, query=query)
    if exact_product:
        product_id = _product_id(exact_product)
        return CatalogResolution(
            kind="exact_tool_match",
            product_id=product_id,
            product=exact_product,
            allowed_claim_types=frozenset({"product_fact", "price", "inventory"}),
        )

    recommendation_products = _recommendation_tool_products(tool_results) if route == "product_recommendation" else []
    if recommendation_products:
        candidate_ids = [_product_id(product) for product in recommendation_products]
        stable_candidate_ids = [product_id for product_id in candidate_ids if product_id]
        selected_product_id = _selected_tool_product_id(tool_results)
        selected_product = next(
            (product for product in recommendation_products if _product_id(product) == selected_product_id),
            {},
        )
        return CatalogResolution(
            kind="recommendation_candidates",
            product_id=selected_product_id,
            product=dict(selected_product),
            evidence_ids=stable_candidate_ids,
            recommendation_candidate_ids=stable_candidate_ids,
            allowed_claim_types=frozenset({"product_fact", "price", "inventory"}),
        )

    referenced_products = _referenced_tool_products(tool_results)
    if referenced_products:
        product_ids = [_product_id(product) for product in referenced_products]
        stable_product_ids = [product_id for product_id in product_ids if product_id]
        return CatalogResolution(
            kind="referenced_tool_matches",
            referenced_product_ids=stable_product_ids,
            evidence_ids=stable_product_ids,
            allowed_claim_types=frozenset({"product_fact"}),
        )

    candidates = [item for item in retrieval_evidence if item.claim_type == "product_fact" and isinstance(item.value, dict)]
    matched = [item for item in candidates if _retrieval_matches_query(item.value, query)]
    if len(matched) == 1:
        evidence = matched[0]
        product = dict(evidence.value)
        return CatalogResolution(
            kind="retrieval_only_match",
            product_id=_product_id(product) or evidence.source_id,
            product=product,
            evidence_ids=[evidence.source_id],
            allowed_claim_types=frozenset({"product_fact"}),
        )
    return CatalogResolution(kind="no_match")


def _referenced_tool_products(tool_results: list[ToolResult]) -> list[dict[str, Any]]:
    result = next((item for item in tool_results if item.tool_name == "product_search"), None)
    if result is None:
        return []
    products = result.data.get("referenced_products")
    if not isinstance(products, list):
        return []
    seen: set[str] = set()
    resolved: list[dict[str, Any]] = []
    for product in products:
        if not isinstance(product, dict):
            continue
        product_id = _product_id(product)
        if not product_id or product_id in seen:
            continue
        seen.add(product_id)
        resolved.append(dict(product))
    return resolved


def _recommendation_tool_products(tool_results: list[ToolResult]) -> list[dict[str, Any]]:
    result = next(
        (item for item in tool_results if item.tool_name == "product_search" and item.status == "ok"),
        None,
    )
    if result is None:
        return []
    products = result.data.get("products")
    if not isinstance(products, list):
        return []
    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for product in products:
        if not isinstance(product, dict):
            continue
        product_id = _product_id(product)
        if not product_id or product_id in seen:
            continue
        seen.add(product_id)
        candidates.append(dict(product))
    return candidates


def _selected_tool_product_id(tool_results: list[ToolResult]) -> str | None:
    result = next((item for item in tool_results if item.tool_name == "product_search"), None)
    if result is None:
        return None
    selected_product_id = result.data.get("selected_product_id")
    return str(selected_product_id) if selected_product_id else None


def resolve_product_entity(
    query: str,
    products: list[dict[str, Any]],
    requested_category: str | None = None,
) -> dict[str, Any]:
    """Resolve a named product only when its model/pack identity is unambiguous."""
    candidates = [dict(product) for product in products if isinstance(product, dict) and _product_id(product)]
    requested_tokens = _requested_identity_tokens(query)
    if not candidates:
        return _entity_match_payload("no_match", None, requested_tokens, False)
    if not _has_specific_identity(requested_tokens):
        return _entity_match_payload("ambiguous", None, requested_tokens, False)
    exact_display_matches = [product for product in candidates if _display_name_matches_query(product, query)]
    alias_matches = [product for product in candidates if _product_alias_matches_query(product, query)]
    if exact_display_matches:
        matches = exact_display_matches
    elif alias_matches:
        matches = alias_matches
    else:
        matches = [product for product in candidates if _product_matches_identity(product, requested_tokens)]
    if len(matches) != 1:
        kind: ProductEntityMatchKind = "ambiguous" if not requested_tokens or len(matches) > 1 else "no_match"
        return _entity_match_payload(kind, None, requested_tokens, False)
    selected = matches[0]
    actual_category = str(selected.get("category") or "").lower()
    category_conflict = bool(requested_category and actual_category and actual_category != str(requested_category).lower())
    return _entity_match_payload("exact", _product_id(selected), requested_tokens, category_conflict)


def _selected_tool_product(tool_results: list[ToolResult], query: str = "") -> dict[str, Any] | None:
    result = next(
        (item for item in tool_results if item.tool_name == "product_search" and item.status == "ok"),
        None,
    )
    if result is None:
        return None
    products = result.data.get("products")
    if not isinstance(products, list):
        return None
    entity_match = result.data.get("entity_match")
    if isinstance(entity_match, dict):
        if entity_match.get("kind") != "exact":
            return None
        selected_product_id = entity_match.get("selected_product_id")
    else:
        inferred = resolve_product_entity(query, [item for item in products if isinstance(item, dict)])
        if inferred["kind"] != "exact":
            return None
        selected_product_id = inferred["selected_product_id"]
    for product in products:
        if isinstance(product, dict) and selected_product_id and product.get("product_id") == selected_product_id:
            return dict(product)
    return None


def _retrieval_matches_query(product: dict[str, Any], query: str) -> bool:
    if not query.strip():
        return True
    title = " ".join(
        str(product.get(key) or "") for key in ("display_name", "name", "brand", "series", "model", "product_id")
    )
    query_tokens = _latin_tokens(query)
    title_tokens = _latin_tokens(title)
    shared = query_tokens & title_tokens
    if len(shared) >= 2:
        return True
    if any(len(token) >= 5 for token in shared):
        return True
    normalized_query = _normalize_text(query)
    normalized_title = _normalize_text(title)
    return bool(normalized_query and normalized_title and normalized_title in normalized_query)


def _requested_identity_tokens(query: str) -> list[str]:
    tokens = _identity_tokens(_without_generic_specifications(query))
    return sorted(
        token
        for token in tokens
        if token not in _NON_ENTITY_TOKENS and token not in _CATEGORY_TOKENS
    )


def _product_matches_identity(product: dict[str, Any], requested_tokens: list[str]) -> bool:
    if not _has_specific_identity(requested_tokens):
        return False
    title = " ".join(
        [
            str(product.get("display_name") or product.get("name") or ""),
            " ".join(str(item) for item in product.get("aliases", []) or []),
            str(product.get("product_id") or ""),
        ]
    )
    product_tokens = _identity_tokens(title)
    return set(requested_tokens) <= product_tokens


def _display_name_matches_query(product: dict[str, Any], query: str) -> bool:
    display_name = _normalize_text(str(product.get("display_name") or product.get("name") or ""))
    normalized_query = _normalize_text(query)
    return bool(len(display_name) >= 8 and display_name in normalized_query)


def _product_alias_matches_query(product: dict[str, Any], query: str) -> bool:
    normalized_query = _normalize_text(query)
    if not normalized_query:
        return False
    aliases = [
        *[str(item) for item in product.get("aliases", []) or [] if isinstance(item, (str, int, float))],
        str(product.get("model") or ""),
    ]
    return any(
        len(normalized_alias) >= 8 and normalized_alias in normalized_query
        for normalized_alias in (_normalize_text(alias) for alias in aliases)
    )


def _has_specific_identity(tokens: list[str]) -> bool:
    non_brand_words = [token for token in tokens if token not in _BRAND_TOKENS and not token.isdigit()]
    numeric_tokens = [token for token in tokens if token.isdigit()]
    alphanumeric_tokens = [token for token in tokens if any(char.isdigit() for char in token) and not token.isdigit()]
    return bool(alphanumeric_tokens) or bool(numeric_tokens and non_brand_words) or len(non_brand_words) >= 2


def _without_generic_specifications(value: str) -> str:
    text = _SPECIFICATION_PATTERN.sub(" ", str(value or ""))
    return _TENSION_PATTERN.sub(" ", text)


def _entity_match_payload(
    kind: ProductEntityMatchKind,
    selected_product_id: str | None,
    requested_tokens: list[str],
    category_conflict: bool,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "selected_product_id": selected_product_id,
        "requested_identity_tokens": list(requested_tokens),
        "category_conflict": category_conflict,
    }


def _product_id(product: dict[str, Any]) -> str | None:
    value = product.get("product_id") or product.get("id")
    return str(value) if value else None


def _latin_tokens(value: str) -> set[str]:
    return {token.lower() for token in re.findall(r"[A-Za-z0-9]+", value) if len(token) >= 2}


def _identity_tokens(value: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"\d{1,2}[xX]\d{1,2}|[A-Za-z]*\d+[A-Za-z]+|[A-Za-z]+\d+|[A-Za-z]+|\d+", value)
        if len(token) >= 2 or token.isdigit()
    }


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", value.lower())
