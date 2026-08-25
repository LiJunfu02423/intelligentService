import json

import pytest

from mcp.product_family_retriever import ProductFamilySemanticIndex
from scripts.build_product_family_index import family_documents_from_catalog


class FakeEmbedder:
    model_id = "fake-bge-m3"

    def embed(self, texts):
        vectors = []
        for text in texts:
            value = str(text).lower()
            vectors.append([float(value.count("球拍")), float(value.count("鞋")), float(len(value))])
        return vectors


class FailingEmbedder(FakeEmbedder):
    def embed(self, texts):
        raise RuntimeError("model_missing")


class WarmableEmbedder(FakeEmbedder):
    def __init__(self):
        self.warm_calls = 0

    def warm(self):
        self.warm_calls += 1


def family_doc(family_id, text, product_id=None):
    return {
        "family_id": family_id,
        "product_id": product_id or f"{family_id}-sku",
        "display_name": text,
        "snippet": text,
        "category": "racket",
        "brand": "Test",
    }


def test_semantic_index_is_read_only_by_default(tmp_path):
    store = ProductFamilySemanticIndex(chroma_path=tmp_path, embedder=FakeEmbedder())

    result = store.search("新手网球拍", limit=3)

    assert result.reason == "semantic_index_missing"
    assert not list(tmp_path.iterdir())


def test_failed_build_does_not_leave_a_partial_collection(tmp_path):
    store = ProductFamilySemanticIndex(chroma_path=tmp_path, embedder=FailingEmbedder())

    with pytest.raises(RuntimeError, match="model_missing"):
        store.build([family_doc("family-a", "舒适入门球拍")], allow_write=True)

    assert not (tmp_path / "chroma.sqlite3").exists()


def test_build_records_model_and_corpus_identity(tmp_path):
    store = ProductFamilySemanticIndex(
        chroma_path=tmp_path,
        embedder=FakeEmbedder(),
        model_id="fake-bge-m3",
    )

    audit = store.build([family_doc("family-a", "舒适入门球拍")], allow_write=True)

    assert audit.complete is True
    assert audit.model_id == "fake-bge-m3"
    assert audit.actual_document_count == 1
    result = store.search("入门球拍", limit=1)
    assert result.reason is None
    assert result.items[0]["family_id"] == "family-a"


def test_prewarm_reads_a_complete_index_without_writing_and_warms_embedder(tmp_path):
    embedder = WarmableEmbedder()
    store = ProductFamilySemanticIndex(
        chroma_path=tmp_path,
        embedder=embedder,
        model_id="fake-bge-m3",
    )
    store.build([family_doc("family-a", "舒适入门球拍")], allow_write=True)
    before = (tmp_path / "chroma.sqlite3").read_bytes()

    reason = store.prewarm()

    assert reason is None
    assert embedder.warm_calls == 1
    assert (tmp_path / "chroma.sqlite3").read_bytes() == before


def test_build_audit_preserves_variant_identity_in_chroma_metadata(tmp_path):
    docs = [family_doc("family-a", "舒适入门球拍", product_id="sku-g2")]
    docs[0]["variant_product_ids"] = ["sku-g2", "sku-g4"]
    store = ProductFamilySemanticIndex(chroma_path=tmp_path, embedder=FakeEmbedder(), model_id="fake-bge-m3")

    audit = store.build(docs, allow_write=True)
    result = store.search("入门球拍", limit=1)

    assert audit.complete is True
    assert result.audit is not None and result.audit.complete is True
    assert result.items[0]["variant_product_ids"] == ["sku-g2", "sku-g4"]


def test_search_rejects_index_when_runtime_corpus_identity_changes(tmp_path):
    docs = [family_doc("family-a", "舒适入门球拍")]
    writer = ProductFamilySemanticIndex(chroma_path=tmp_path, embedder=FakeEmbedder(), model_id="fake-bge-m3")
    writer.build(docs, allow_write=True)

    reader = ProductFamilySemanticIndex(
        chroma_path=tmp_path,
        embedder=FakeEmbedder(),
        model_id="fake-bge-m3",
        expected_documents=[family_doc("family-b", "另一款球拍")],
    )

    result = reader.search("入门球拍", limit=1)

    assert result.items == []
    assert result.reason == "semantic_index_corpus_mismatch"
    assert result.audit is not None
    assert result.audit.complete is False


def test_family_document_builder_uses_catalog_family_identity_without_hardcoded_skus(tmp_path):
    catalog_path = tmp_path / "products.jsonl"
    rows = [
        {
            "product_id": "sku-a-g2",
            "display_name": "Test Control G2",
            "category": "racket",
            "brand": "Test",
            "series": "Control",
            "model": "Pro",
            "release_family": "2026",
            "summary": "Control racket",
        },
        {
            "product_id": "sku-a-g4",
            "display_name": "Test Control G4",
            "category": "racket",
            "brand": "Test",
            "series": "Control",
            "model": "Pro",
            "release_family": "2026",
            "summary": "Control racket",
        },
        {
            "product_id": "sku-b",
            "display_name": "Test Comfort",
            "category": "racket",
            "brand": "Test",
            "series": "Comfort",
            "model": "Mid",
            "release_family": "2026",
            "summary": "Comfort racket",
        },
    ]
    catalog_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")

    docs = family_documents_from_catalog(catalog_path)

    assert len(docs) == 2
    by_family = {doc["family_id"]: doc for doc in docs}
    control = by_family["catalog:racket:test:control:pro:2026"]
    assert control["product_id"] == "sku-a-g2"
    assert control["variant_product_ids"] == ["sku-a-g2", "sku-a-g4"]
    assert "Control racket" in control["snippet"]
