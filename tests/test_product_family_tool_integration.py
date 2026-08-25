from __future__ import annotations

import json

from mcp.catalog_repository import CatalogRepository
from mcp.product_family_retriever import ProductFamilySearchResult
from mcp.repositories import JSONLCommerceRepository
from mcp.tool_manager import MCPToolManager


class StaticFamilyRetriever:
    def search(self, query: str, **kwargs) -> ProductFamilySearchResult:
        return ProductFamilySearchResult(
            products=[
                {
                    "product_id": "racket-control-g2",
                    "family_id": "family-control",
                    "variant_product_ids": ["racket-control-g2", "racket-control-g4"],
                    "display_name": "Control Pro",
                    "category": "racket",
                    "brand": "Test",
                    "summary": "控制型球拍",
                }
            ],
            trace={
                "channels": [{"channel": "constraint", "status": "ok"}],
                "merge": {"candidate_family_ids": ["family-control"]},
            },
        )


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def test_product_search_uses_family_retriever_and_preserves_evidence(tmp_path):
    catalog_path = tmp_path / "products.jsonl"
    _write_jsonl(
        catalog_path,
        [
            {
                "product_id": "racket-control-g2",
                "display_name": "Control Pro",
                "category": "racket",
                "brand": "Test",
                "summary": "控制型球拍",
            },
            {
                "product_id": "racket-control-g4",
                "display_name": "Control Pro",
                "category": "racket",
                "brand": "Test",
                "summary": "控制型球拍",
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
        product_family_retriever=StaticFamilyRetriever(),
    )

    result = manager.call("product_search", {"query": "控制型球拍", "category": "racket"})

    assert result.status == "ok"
    assert result.data["products"][0]["product_id"] == "racket-control-g2"
    assert result.data["product_family_retrieval"]["merge"]["candidate_family_ids"] == ["family-control"]
    assert result.evidence[0].source_id == "racket-control-g2"
