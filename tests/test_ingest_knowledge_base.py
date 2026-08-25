from pathlib import Path

from scripts.ingest_knowledge_base import build_documents


def test_build_documents_ingests_only_public_product_facts_and_policies():
    docs = build_documents(Path("knowledge_base/mock"))

    doc_types = {doc["doc_type"] for doc in docs}
    sources = {doc["source"] for doc in docs}

    assert {"product_fact", "policy"} == doc_types
    assert "pricing" not in sources
    assert "inventory" not in sources
    assert "orders" not in sources
    assert "logistics" not in sources
    assert all(doc["doc_id"] and doc["snippet"] for doc in docs)
