from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "catalog" / "products.jsonl"
DEFAULT_PROFILE_PATH = DEFAULT_CATALOG_PATH.with_name("recommendation_profiles.jsonl")

_CATEGORY_ALIASES = {
    "shoe": "shoe",
    "shoes": "shoe",
    "网球鞋": "shoe",
    "鞋": "shoe",
    "racket": "racket",
    "rackets": "racket",
    "网球拍": "racket",
    "球拍": "racket",
    "拍子": "racket",
    "string": "string",
    "strings": "string",
    "网球线": "string",
    "拍线": "string",
    "bag": "bag",
    "bags": "bag",
    "网球包": "bag",
    "包": "bag",
    "ball": "ball",
    "网球": "ball",
    "grip": "grip",
    "手胶": "grip",
    "accessory": "accessory",
    "accessories": "accessory",
    "配件": "accessory",
    "junior_racket": "junior_racket",
    "junior racket": "junior_racket",
    "儿童拍": "junior_racket",
}


class CatalogRepository:
    """Read-only product facts repository independent from price and inventory services."""

    def __init__(self, path: str | Path = DEFAULT_CATALOG_PATH, profile_path: str | Path | None = None):
        self.path = Path(path)
        self.products = _read_jsonl(self.path)
        resolved_profile_path = Path(profile_path) if profile_path is not None else self.path.with_name("recommendation_profiles.jsonl")
        self.profiles = {
            str(item["family_id"]): item
            for item in _read_jsonl(resolved_profile_path)
            if item.get("family_id")
        }
        self._by_id = {str(item["product_id"]): item for item in self.products if item.get("product_id")}
        self._family_members: dict[str, list[dict[str, Any]]] = {}
        for product in self.products:
            self._family_members.setdefault(_family_id(product), []).append(product)

    def get_product(self, product_id: str) -> dict[str, Any] | None:
        product = self._by_id.get(str(product_id))
        return self._with_profile(product) if product else None

    def search_products(
        self,
        query: str = "",
        category: str | None = None,
        brand: str | None = None,
        skill_level: str | None = None,
        budget: str | int | float | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        normalized_category = _normalize_category(category)
        query_terms = _query_terms(query)
        budget_limit = _number(budget)
        ranked: list[tuple[int, int, dict[str, Any]]] = []
        for index, product in enumerate(self.products):
            product = self._with_profile(product)
            if normalized_category and _normalize_category(product.get("category")) != normalized_category:
                continue
            if brand and str(product.get("brand", "")).lower() != str(brand).lower():
                continue
            if skill_level and not _profile_allows_skill(product, skill_level):
                continue
            if budget_limit is not None and _number(product.get("store_price_usd")) is not None:
                if _number(product.get("store_price_usd")) > budget_limit:
                    continue
            text_score = _match_score(product, query_terms)
            if query_terms and text_score == 0:
                continue
            score = text_score + _skill_score(product, skill_level)
            ranked.append((score, index, product))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [copy.deepcopy(item[2]) for item in ranked[: max(0, limit)]]

    def _with_profile(self, product: dict[str, Any]) -> dict[str, Any]:
        enriched = copy.deepcopy(product)
        profile = self.profiles.get(_family_id(enriched))
        if profile is None and isinstance(enriched.get("recommendation_profile"), dict):
            profile = enriched["recommendation_profile"]
        if profile is None and enriched.get("skill_level"):
            profile = {"skill_levels": [str(enriched["skill_level"])]}
        if profile is not None:
            enriched["recommendation_profile"] = copy.deepcopy(profile)
        return enriched

    def search_text(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        return self.search_products(query=query, limit=limit)

    def search_product_families(
        self,
        query: str = "",
        category: str | None = None,
        brand: str | None = None,
        skill_level: str | None = None,
        budget: str | int | float | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Return one stable representative SKU for every matching product family."""
        ranked_products = self.search_products(
            query=query,
            category=category,
            brand=brand,
            skill_level=skill_level,
            budget=budget,
            limit=len(self.products),
        )
        families: list[dict[str, Any]] = []
        seen: set[str] = set()
        for product in ranked_products:
            family_id = _family_id(product)
            if family_id in seen:
                continue
            seen.add(family_id)
            representative = copy.deepcopy(product)
            members = self._family_members.get(family_id, [])
            representative["family_id"] = family_id
            representative["variant_product_ids"] = [str(item["product_id"]) for item in members if item.get("product_id")]
            representative["variant_count"] = len(representative["variant_product_ids"])
            families.append(representative)
            if len(families) >= max(0, limit):
                break
        return families

    def resolve_named_product_families(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        """Return uniquely identified catalog families explicitly named in a user query.

        This deliberately does not apply recommendation eligibility filters.  A named
        product can be useful comparison evidence even when it is not an eligible
        recommendation for the shopper's stated level or budget.
        """
        query_tokens = _identity_tokens(query)
        if not query_tokens:
            return []
        matches: list[dict[str, Any]] = []
        for family_id, members in self._family_members.items():
            if not members:
                continue
            representative = self._with_profile(members[0])
            aliases = [
                str(value)
                for value in [
                    representative.get("display_name"),
                    representative.get("name"),
                    *list(representative.get("aliases", []) or []),
                ]
                if value
            ]
            if not any(_is_named_product_alias(alias, query_tokens) for alias in aliases):
                continue
            representative["family_id"] = family_id
            representative["variant_product_ids"] = [
                str(item["product_id"]) for item in members if item.get("product_id")
            ]
            representative["variant_count"] = len(representative["variant_product_ids"])
            matches.append(representative)
            if len(matches) >= max(0, limit):
                break
        return matches


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _normalize_category(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return _CATEGORY_ALIASES.get(text, text) or None


def category_terms_for_query(query: str) -> list[str]:
    text = str(query or "").lower()
    return list(dict.fromkeys(category for alias, category in _CATEGORY_ALIASES.items() if alias in text))


def _query_terms(query: str) -> list[str]:
    text = str(query or "").lower()
    terms = [item for item in re.split(r"[\s,，。！？?!；;:：/]+", text) if item]
    for alias, category in _CATEGORY_ALIASES.items():
        if alias in text and category not in terms:
            terms.append(category)
    ascii_terms = re.findall(r"[a-z][a-z0-9.-]*", text)
    for term in ascii_terms:
        if term not in terms:
            terms.append(term)
    return list(dict.fromkeys(terms))


_IDENTITY_STOP_TOKENS = {
    "a",
    "an",
    "and",
    "between",
    "choose",
    "comparison",
    "compare",
    "for",
    "grip",
    "i",
    "is",
    "it",
    "of",
    "or",
    "racquet",
    "racket",
    "the",
    "to",
    "vs",
    "which",
    "with",
}
_IDENTITY_BRANDS = {"babolat", "dunlop", "head", "prince", "tecnifibre", "wilson", "yonex"}


def _identity_tokens(value: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z]*\d+[A-Za-z]+|[A-Za-z]+\d+|[A-Za-z]+|\d+", str(value or ""))
        if len(token) >= 2 or token.isdigit()
    }


def _is_named_product_alias(alias: str, query_tokens: set[str]) -> bool:
    alias_tokens = _identity_tokens(alias) - _IDENTITY_STOP_TOKENS
    if not alias_tokens or not alias_tokens <= query_tokens:
        return False
    non_brand_tokens = alias_tokens - _IDENTITY_BRANDS
    return any(any(char.isdigit() for char in token) for token in alias_tokens) or len(non_brand_tokens) >= 2


def _match_score(product: dict[str, Any], terms: list[str]) -> int:
    if not terms:
        return 1
    display_name = str(product.get("display_name", product.get("name", ""))).lower()
    aliases = " ".join(str(item).lower() for item in product.get("aliases", []) or [])
    brand = str(product.get("brand", "")).lower()
    category = _normalize_category(product.get("category")) or ""
    searchable = " ".join(
        [
            display_name,
            aliases,
            brand,
            category,
            str(product.get("summary", "")).lower(),
            _flatten_text(product.get("fit")),
            _flatten_text(product.get("scenarios")),
            _flatten_text(product.get("comparison")),
            _flatten_text(product.get("compatibility")),
            _flatten_text(product.get("specs")),
            _flatten_text(product.get("faq")),
        ]
    )
    score = 0
    for term in terms:
        if term in display_name or term in aliases:
            score += 4
        elif term == brand or term == category or term in searchable:
            score += 2
    return score


def _skill_score(product: dict[str, Any], skill_level: str | None) -> int:
    if not skill_level or product.get("skill_level"):
        return 0
    fields = ["summary", "fit", "scenarios", "positioning", "comparison"]
    positive = {
        "beginner": ("beginner", "newer", "recreational", "forgiving", "easy", "lower-intermediate"),
        "intermediate": ("intermediate", "developing", "all-around", "recreational"),
        "advanced": ("advanced", "aggressive", "high swing", "demanding", "control"),
    }
    negative = {
        "beginner": ("advanced", "aggressive", "demanding", "high swing", "intermediate"),
        "intermediate": ("junior", "advanced", "aggressive"),
        "advanced": ("beginner", "newer", "junior", "forgiving"),
    }
    normalized = str(skill_level).lower()
    positive_terms = positive.get(normalized, ())
    negative_terms = negative.get(normalized, ())
    score = 0
    for field in fields:
        text = _flatten_text(product.get(field))
        weight = 4 if field == "fit" else 1
        score += weight * sum(term in text for term in positive_terms)
        score -= weight * sum(term in text for term in negative_terms)
    return 3 * score


def _profile_allows_skill(product: dict[str, Any], skill_level: str) -> bool:
    profile = product.get("recommendation_profile")
    if not isinstance(profile, dict):
        return False
    levels = profile.get("skill_levels")
    if not isinstance(levels, list):
        return False
    requested = str(skill_level).strip().lower()
    normalized = {str(item).strip().lower() for item in levels}
    return requested in normalized or "all" in normalized


def _flatten_text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(f"{key} {item}" for key, item in value.items()).lower()
    if isinstance(value, list):
        return " ".join(_flatten_text(item) for item in value).lower()
    return str(value or "").lower()


def _number(value: Any) -> float | None:
    if value is None:
        return None
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


def _family_id(product: dict[str, Any]) -> str:
    fields = [
        _normalize_family_value(product.get("category")),
        _normalize_family_value(product.get("brand")),
        _normalize_family_value(product.get("series")),
        _normalize_family_value(product.get("model")),
        _normalize_family_value(product.get("release_family")),
    ]
    meaningful = [item for item in fields if item]
    if len(meaningful) >= 3:
        return "catalog:" + ":".join(meaningful)
    product_id = _normalize_family_value(product.get("product_id"))
    return f"catalog:sku:{product_id or 'unknown'}"


def _normalize_family_value(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")
