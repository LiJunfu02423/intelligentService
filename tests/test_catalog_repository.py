import json

from mcp.catalog_repository import CatalogRepository
from mcp.repositories import JSONLCommerceRepository
from mcp.tool_manager import MCPToolManager


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def test_catalog_repository_preserves_rich_fields_and_matches_alias_and_category(tmp_path):
    path = tmp_path / "products.jsonl"
    _write_jsonl(
        path,
        [
            {
                "product_id": "racket_yonex_easy_001",
                "display_name": "Yonex Easy 100 - 4 1/2 Grip",
                "aliases": ["Easy 100", "轻量拍"],
                "category": "racket",
                "brand": "Yonex",
                "summary": "Easy response for newer players.",
                "fit": ["Forgiving and easy to swing."],
                "scenarios": ["Weekend beginner play."],
                "comparison": ["Lighter than control frames."],
                "compatibility": ["Compatible with standard grip sizes."],
                "specs": {"Weight": "285g"},
                "store_price_usd": 129.0,
                "updated_at": "2026-04-08",
            },
            {
                "product_id": "shoe_support_001",
                "display_name": "Support Court Shoe",
                "aliases": ["支撑网球鞋"],
                "category": "shoe",
                "brand": "TestBrand",
                "summary": "Stable hard-court support.",
                "store_price_usd": 99.0,
                "updated_at": "2026-04-08",
            },
        ],
    )

    repo = CatalogRepository(path)

    racket = repo.search_products(query="轻量拍", category="racket")
    shoe = repo.search_products(query="支撑", category="shoes")

    assert racket[0]["product_id"] == "racket_yonex_easy_001"
    assert racket[0]["display_name"] == "Yonex Easy 100 - 4 1/2 Grip"
    assert racket[0]["fit"] == ["Forgiving and easy to swing."]
    assert racket[0]["specs"] == {"Weight": "285g"}
    assert shoe[0]["product_id"] == "shoe_support_001"
    assert repo.get_product("racket_yonex_easy_001")["store_price_usd"] == 129.0


def test_product_tools_use_catalog_for_facts_and_static_price_but_never_infer_inventory(tmp_path):
    catalog_path = tmp_path / "products.jsonl"
    _write_jsonl(
        catalog_path,
        [
            {
                "product_id": "racket_yonex_easy_001",
                "display_name": "Yonex Easy 100",
                "aliases": ["轻量拍"],
                "category": "racket",
                "brand": "Yonex",
                "summary": "Easy response.",
                "store_price_usd": 129.0,
                "updated_at": "2026-04-08",
            }
        ],
    )
    commerce_dir = tmp_path / "commerce"
    commerce_dir.mkdir()
    for name in ["products", "prices", "inventory", "orders", "logistics", "policies"]:
        _write_jsonl(commerce_dir / f"{name}.jsonl", [])

    manager = MCPToolManager.with_default_tools(
        repository=JSONLCommerceRepository(commerce_dir),
        catalog_repository=CatalogRepository(catalog_path),
    )

    products = manager.call("product_search", {"query": "轻量拍"})
    price = manager.call("price_lookup", {"product_id": "racket_yonex_easy_001"})
    inventory = manager.call("inventory_lookup", {"product_id": "racket_yonex_easy_001"})

    assert products.status == "ok"
    assert products.data["products"][0]["display_name"] == "Yonex Easy 100"
    assert products.evidence[0].value["summary"] == "Easy response."
    assert price.status == "ok"
    assert price.data["price"] == 129.0
    assert price.data["currency"] == "USD"
    assert price.evidence[0].claim_type == "price"
    assert inventory.status == "not_found"


def test_catalog_search_uses_inline_profile_for_skill_level_filter(tmp_path):
    path = tmp_path / "products.jsonl"
    _write_jsonl(
        path,
        [
            {
                "product_id": "racket_advanced",
                "display_name": "Control Pro",
                "category": "racket",
                "brand": "Test",
                "recommendation_profile": {"skill_levels": ["intermediate"]},
                "fit": ["Best for intermediate players who already create their own swing speed."],
                "store_price_usd": 220,
            },
            {
                "product_id": "racket_newer",
                "display_name": "Easy Start",
                "category": "racket",
                "brand": "Test",
                "recommendation_profile": {"skill_levels": ["beginner"]},
                "fit": ["Best for newer players who want a forgiving frame."],
                "store_price_usd": 220,
            },
        ],
    )

    products = CatalogRepository(path).search_products(query="网球拍", category="racket", skill_level="beginner")

    assert products[0]["product_id"] == "racket_newer"


def test_catalog_strict_skill_filter_uses_family_profile(tmp_path):
    catalog = tmp_path / "products.jsonl"
    profiles = tmp_path / "recommendation_profiles.jsonl"
    _write_jsonl(
        catalog,
        [
            {
                "product_id": "racket-advanced",
                "display_name": "Control Pro",
                "category": "racket",
                "brand": "Test",
                "series": "Control",
                "model": "Pro",
                "release_family": "current",
            },
            {
                "product_id": "racket-intermediate",
                "display_name": "Comfort Mid",
                "category": "racket",
                "brand": "Test",
                "series": "Comfort",
                "model": "Mid",
                "release_family": "current",
            },
        ],
    )
    _write_jsonl(
        profiles,
        [
            {
                "family_id": "catalog:racket:test:control:pro:current",
                "skill_levels": ["advanced"],
                "review_status": "curated",
            },
            {
                "family_id": "catalog:racket:test:comfort:mid:current",
                "skill_levels": ["intermediate"],
                "review_status": "curated",
            },
        ],
    )

    products = CatalogRepository(catalog, profile_path=profiles).search_products(
        query="网球拍", category="racket", skill_level="advanced"
    )

    assert [item["product_id"] for item in products] == ["racket-advanced"]
    assert products[0]["recommendation_profile"]["skill_levels"] == ["advanced"]


def test_catalog_strict_skill_filter_does_not_treat_missing_profile_as_all(tmp_path):
    catalog = tmp_path / "products.jsonl"
    _write_jsonl(
        catalog,
        [{"product_id": "unknown", "display_name": "Unknown", "category": "racket"}],
    )

    assert CatalogRepository(catalog).search_products(category="racket", skill_level="advanced") == []


def test_catalog_family_search_deduplicates_sku_variants_with_stable_representative(tmp_path):
    path = tmp_path / "products.jsonl"
    _write_jsonl(
        path,
        [
            {
                "product_id": "racket_head_boom_mp_g2",
                "display_name": "HEAD Boom MP - 4 1/4 Grip",
                "category": "racket",
                "brand": "Head",
                "series": "Boom",
                "model": "MP",
                "release_family": "2024",
                "recommendation_profile": {"skill_levels": ["intermediate"]},
                "summary": "Balanced all-court racquet for intermediate players.",
                "store_price_usd": 209,
            },
            {
                "product_id": "racket_head_boom_mp_g4",
                "display_name": "HEAD Boom MP - 4 1/2 Grip",
                "category": "racket",
                "brand": "Head",
                "series": "Boom",
                "model": "MP",
                "release_family": "2024",
                "recommendation_profile": {"skill_levels": ["intermediate"]},
                "summary": "Balanced all-court racquet for intermediate players.",
                "store_price_usd": 209,
            },
            {
                "product_id": "racket_head_speed_mp_g2",
                "display_name": "HEAD Speed MP - 4 1/4 Grip",
                "category": "racket",
                "brand": "Head",
                "series": "Speed",
                "model": "MP",
                "release_family": "2024",
                "recommendation_profile": {"skill_levels": ["intermediate"]},
                "summary": "Control-oriented racquet for intermediate players.",
                "store_price_usd": 219,
            },
        ],
    )

    families = CatalogRepository(path).search_product_families(category="racket", skill_level="intermediate")

    assert [item["product_id"] for item in families] == ["racket_head_boom_mp_g2", "racket_head_speed_mp_g2"]
    assert families[0]["family_id"] != families[1]["family_id"]
    assert families[0]["variant_product_ids"] == ["racket_head_boom_mp_g2", "racket_head_boom_mp_g4"]


def test_product_search_tool_returns_one_representative_sku_per_catalog_family(tmp_path):
    catalog_path = tmp_path / "products.jsonl"
    _write_jsonl(
        catalog_path,
        [
            {
                "product_id": "racket_head_boom_mp_g2",
                "display_name": "HEAD Boom MP - 4 1/4 Grip",
                "category": "racket",
                "brand": "Head",
                "series": "Boom",
                "model": "MP",
                "release_family": "2024",
                "summary": "Balanced racquet for intermediate players.",
                "store_price_usd": 209,
                "updated_at": "2026-04-08",
            },
            {
                "product_id": "racket_head_boom_mp_g4",
                "display_name": "HEAD Boom MP - 4 1/2 Grip",
                "category": "racket",
                "brand": "Head",
                "series": "Boom",
                "model": "MP",
                "release_family": "2024",
                "summary": "Balanced racquet for intermediate players.",
                "store_price_usd": 209,
                "updated_at": "2026-04-08",
            },
            {
                "product_id": "racket_head_speed_mp_g2",
                "display_name": "HEAD Speed MP - 4 1/4 Grip",
                "category": "racket",
                "brand": "Head",
                "series": "Speed",
                "model": "MP",
                "release_family": "2024",
                "summary": "Control racquet for intermediate players.",
                "store_price_usd": 219,
                "updated_at": "2026-04-08",
            },
        ],
    )
    commerce_dir = tmp_path / "commerce"
    commerce_dir.mkdir()
    for name in ["products", "prices", "inventory", "orders", "logistics", "policies"]:
        _write_jsonl(commerce_dir / f"{name}.jsonl", [])
    manager = MCPToolManager.with_default_tools(
        repository=JSONLCommerceRepository(commerce_dir),
        catalog_repository=CatalogRepository(catalog_path),
    )

    result = manager.call("product_search", {"query": "racket", "category": "racket"})

    assert result.status == "ok"
    assert [item["product_id"] for item in result.data["products"]] == [
        "racket_head_boom_mp_g2",
        "racket_head_speed_mp_g2",
    ]
    assert result.data["products"][0]["variant_product_ids"] == [
        "racket_head_boom_mp_g2",
        "racket_head_boom_mp_g4",
    ]
