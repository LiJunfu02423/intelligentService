from mcp.retrieval_adapter import JSONLRetrievalAdapter
from mcp.catalog_repository import CatalogRepository


def test_retrieval_returns_docs_with_filters_and_threshold():
    adapter = JSONLRetrievalAdapter.default()

    docs = adapter.search("退货 政策", filters={"doc_type": "policy"}, min_score=0.1)
    low = adapter.search("完全无关的问题", min_score=0.9)

    assert docs
    assert docs[0]["source"]
    assert docs[0]["doc_id"]
    assert low == []


def test_retrieval_evidence_conversion_is_limited():
    adapter = JSONLRetrievalAdapter.default()

    policy_doc = adapter.search("退款 审核", filters={"doc_type": "policy"})[0]
    price_like_doc = {
        "doc_id": "price-doc",
        "doc_type": "price",
        "source": "manual",
        "snippet": "价格999元",
        "updated_at": "2026-07-01",
    }

    policy_evidence = adapter.to_evidence(policy_doc)
    denied = adapter.to_evidence(price_like_doc)

    assert policy_evidence
    assert policy_evidence.claim_type == "policy"
    assert denied is None


def test_default_retrieval_uses_complete_catalog_product_facts_not_mock_products():
    adapter = JSONLRetrievalAdapter.default()
    product_docs = [doc for doc in adapter.docs if doc["doc_type"] == "product_fact"]

    assert len(product_docs) == len(CatalogRepository().products)
    docs = adapter.search("Pure Drive", filters={"doc_type": "product_fact"}, min_score=0.1)
    assert docs
    assert docs[0]["metadata"]["series"] == "Pure Drive"


def test_catalog_product_documents_expose_stable_family_id_for_diagnostics():
    adapter = JSONLRetrievalAdapter.default()
    product_doc = next(doc for doc in adapter.docs if doc["doc_type"] == "product_fact")

    assert product_doc["family_id"]
    assert product_doc["family_id"] == product_doc["metadata"].get("family_id", product_doc["family_id"])
