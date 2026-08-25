import json
from concurrent.futures import ThreadPoolExecutor

from mcp.catalog_repository import CatalogRepository
from mcp.product_family_retriever import LocalBGEEmbedder, ProductFamilyRetriever, SemanticSearchResult


class StaticChannel:
    def __init__(self, items):
        self.items = list(items)

    def search(self, query, **kwargs):
        return [dict(item) for item in self.items]


def test_family_retriever_fuses_three_channels_without_sku_special_cases():
    retriever = ProductFamilyRetriever(
        constraint_channel=StaticChannel(
            [
                {"product_id": "sku-a-1", "family_id": "family-a", "score": 0.8},
            ]
        ),
        lexical_channel=StaticChannel(
            [
                {"product_id": "sku-b-1", "family_id": "family-b", "score": 0.9},
                {"product_id": "sku-a-2", "family_id": "family-a", "score": 0.7},
            ]
        ),
        semantic_channel=StaticChannel(
            [
                {"product_id": "sku-a-3", "family_id": "family-a", "score": 0.7},
                {"product_id": "sku-b-2", "family_id": "family-b", "score": 0.6},
            ]
        ),
    )

    result = retriever.search("新手球拍", limit=3)

    assert [item["family_id"] for item in result.products] == ["family-a", "family-b"]
    assert result.products[0]["variant_product_ids"] == ["sku-a-1", "sku-a-2", "sku-a-3"]
    assert set(result.products[0]["retrieval_provenance"]["channels"]) == {
        "constraint",
        "lexical",
        "semantic",
    }
    assert result.trace["merge"]["duplicate_family_count"] == 3


class FakeSemanticIndex:
    def search(self, query: str, *, limit: int):
        return SemanticSearchResult(
            items=[
                {
                    "family_id": "catalog:racket:test:comfort:mid:2026",
                    "product_id": "sku-b",
                    "score": 0.8,
                }
            ]
        )


def test_family_retriever_prewarm_delegates_only_to_semantic_index():
    class WarmableSemanticIndex(FakeSemanticIndex):
        def __init__(self):
            self.calls = 0

        def prewarm(self):
            self.calls += 1
            return None

    index = WarmableSemanticIndex()
    retriever = ProductFamilyRetriever(semantic_index=index)

    assert retriever.prewarm_semantic() is None
    assert index.calls == 1


def test_local_bge_embedder_loads_model_once_when_concurrent_requests_arrive(monkeypatch):
    embedder = LocalBGEEmbedder("unit-test-bge")
    calls = {"count": 0}

    def fake_load_model():
        calls["count"] += 1
        embedder._tokenizer = object()
        embedder._model = object()

    monkeypatch.setattr(embedder, "_load_model", fake_load_model)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: embedder._load(), range(4)))

    assert calls["count"] == 1


class FakeLexicalRetrieval:
    def search(self, query, *, filters, min_score, limit):
        return [
            {
                "doc_id": "sku-a",
                "family_id": "catalog:racket:test:control:pro:2026",
                "snippet": "控制球拍",
                "score": 0.7,
                "metadata": {
                    "product_id": "sku-a",
                    "family_id": "catalog:racket:test:control:pro:2026",
                },
            }
        ]


def test_runtime_retriever_has_constraint_lexical_semantic_channels(tmp_path):
    catalog_path = tmp_path / "products.jsonl"
    rows = [
        {
            "product_id": "sku-a",
            "display_name": "Test Control Pro",
            "category": "racket",
            "brand": "Test",
            "series": "Control",
            "model": "Pro",
            "release_family": "2026",
            "summary": "控制球拍",
        },
        {
            "product_id": "sku-b",
            "display_name": "Test Comfort Mid",
            "category": "racket",
            "brand": "Test",
            "series": "Comfort",
            "model": "Mid",
            "release_family": "2026",
            "summary": "舒适球拍",
        },
    ]
    catalog_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    repository = CatalogRepository(catalog_path)
    retriever = ProductFamilyRetriever.from_runtime(
        catalog_repository=repository,
        lexical_retrieval=FakeLexicalRetrieval(),
        semantic_index=FakeSemanticIndex(),
    )

    result = retriever.search("网球拍", category="racket", limit=2)

    assert [entry["channel"] for entry in result.trace["channels"]] == ["constraint", "lexical", "semantic"]
    assert all(entry["status"] == "ok" for entry in result.trace["channels"])
    assert {item["family_id"] for item in result.products} == {
        "catalog:racket:test:control:pro:2026",
        "catalog:racket:test:comfort:mid:2026",
    }
    assert all(item["display_name"].startswith("Test ") for item in result.products)
