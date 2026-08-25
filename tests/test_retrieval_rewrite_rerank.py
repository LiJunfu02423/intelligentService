import pytest

from core.llm_client import LLMClientError, LLMServiceUnavailable
from mcp.retrieval_pipeline import LLMQueryRewriter, LLMReranker, RetrievalPipeline
from mcp.knowledge_base import KnowledgeBase


class FailingRewriter:
    def rewrite(self, query, n=3):
        raise RuntimeError("rewrite down")


class DuplicateAdapter:
    def search(self, query, filters=None, min_score=0.0, limit=3):
        return [
            {"doc_id": "policy-return", "doc_type": "policy", "source": "policy", "snippet": "退货政策", "score": 0.8},
            {"doc_id": "policy-return", "doc_type": "policy", "source": "policy", "snippet": "退货政策重复", "score": 0.7},
            {"doc_id": "policy-refund", "doc_type": "policy", "source": "policy", "snippet": "退款政策", "score": 0.6},
        ]


def test_rewrite_failure_uses_original_query():
    pipeline = RetrievalPipeline(adapter=DuplicateAdapter(), rewriter=FailingRewriter())

    docs = pipeline.search("退货政策", filters={"doc_type": "policy"}, limit=2)

    assert docs
    assert docs[0]["doc_id"] == "policy-return"


def test_rewrite_llm_failure_propagates_service_unavailable():
    class FailingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise LLMClientError("llm_api_overloaded")

    pipeline = RetrievalPipeline(adapter=DuplicateAdapter(), rewriter=LLMQueryRewriter(FailingLLM()))

    with pytest.raises(LLMServiceUnavailable) as raised:
        pipeline.search("退货政策")

    assert raised.value.error_code == "llm_api_overloaded"


def test_rerank_keeps_top_k_and_deduplicates_doc_ids():
    pipeline = RetrievalPipeline(adapter=DuplicateAdapter())

    docs = pipeline.search("退货政策", filters={"doc_type": "policy"}, limit=2)

    assert len(docs) == 2
    assert len({doc["doc_id"] for doc in docs}) == 2


def test_reranker_failure_preserves_deduplicated_order():
    class FailingReranker:
        def rerank(self, query, docs):
            raise RuntimeError("rerank down")

    pipeline = RetrievalPipeline(adapter=DuplicateAdapter(), reranker=FailingReranker())

    docs = pipeline.search("退货政策", filters={"doc_type": "policy"}, limit=2)

    assert [doc["doc_id"] for doc in docs] == ["policy-return", "policy-refund"]


def test_rerank_llm_failure_propagates_service_unavailable():
    class FailingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise LLMClientError("llm_timeout")

    pipeline = RetrievalPipeline(adapter=DuplicateAdapter(), reranker=LLMReranker(FailingLLM()))

    with pytest.raises(LLMServiceUnavailable) as raised:
        pipeline.search("退货政策")

    assert raised.value.error_code == "llm_timeout"


def test_knowledge_base_uses_rewrite_and_rerank_pipeline_when_no_chroma_collection():
    class TrackingAdapter:
        def __init__(self):
            self.queries = []

        def search(self, query, filters=None, min_score=0.0, limit=3):
            self.queries.append(query)
            return [
                {"doc_id": f"doc-{query}", "doc_type": "policy", "source": "policy", "snippet": query, "score": 0.5}
            ]

        def to_evidence(self, doc):
            return None

    class Rewriter:
        def rewrite(self, query, n=3):
            return [f"{query} 流程", f"{query} 条件"]

    class Reranker:
        def rerank(self, query, docs):
            return list(reversed(docs))

    adapter = TrackingAdapter()
    kb = KnowledgeBase(
        chroma_client_factory=lambda: (_ for _ in ()).throw(RuntimeError("no chroma")),
        fallback=adapter,
        rewriter=Rewriter(),
        reranker=Reranker(),
    )

    docs = kb.search("退货", filters={"doc_type": "policy"}, limit=2)

    assert adapter.queries == ["退货", "退货 流程", "退货 条件"]
    assert [doc["doc_id"] for doc in docs] == ["doc-退货 条件", "doc-退货 流程"]


def test_request_scoped_knowledge_base_does_not_mutate_shared_pipeline():
    class FirstLLM:
        pass

    class SecondLLM:
        pass

    kb = KnowledgeBase(chroma_client_factory=lambda: (_ for _ in ()).throw(RuntimeError("no chroma")))

    first = kb.for_request(FirstLLM(), rewrite_enabled=True)
    second = kb.for_request(SecondLLM(), rerank_enabled=True)

    assert kb.rewriter is None
    assert kb.reranker is None
    assert first.rewriter.llm.__class__ is FirstLLM
    assert first.reranker is None
    assert second.rewriter is None
    assert second.reranker.llm.__class__ is SecondLLM


def test_llm_query_rewriter_parses_json_array_and_preserves_unique_queries():
    class LLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "query_rewrite_v2"
            return {"queries": ["退货流程", "退货条件", "退货流程"]}

    rewriter = LLMQueryRewriter(LLM(), timeout_s=2)

    assert rewriter.rewrite("退货", n=3) == ["退货流程", "退货条件"]


def test_llm_reranker_reorders_by_json_index_array_and_appends_unmentioned_docs():
    class LLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "retrieval_rerank_v1"
            return {"ranked_doc_ids": ["c", "a", "b"]}

    docs = [
        {"doc_id": "a", "snippet": "A"},
        {"doc_id": "b", "snippet": "B"},
        {"doc_id": "c", "snippet": "C"},
    ]
    reranker = LLMReranker(LLM(), timeout_s=2)

    assert [doc["doc_id"] for doc in reranker.rerank("退货", docs)] == ["c", "a", "b"]


def test_llm_reranker_preserves_docs_outside_the_structured_rerank_window():
    class LLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "retrieval_rerank_v1"
            return {"ranked_doc_ids": [f"doc-{index}" for index in range(19, -1, -1)]}

    docs = [{"doc_id": f"doc-{index}", "snippet": str(index)} for index in range(21)]
    reranker = LLMReranker(LLM(), timeout_s=2)

    assert [doc["doc_id"] for doc in reranker.rerank("退货", docs)] == [
        *[f"doc-{index}" for index in range(19, -1, -1)],
        "doc-20",
    ]


def test_llm_reranker_rejects_a_structurally_valid_but_semantically_invalid_permutation():
    class LLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {"ranked_doc_ids": ["unknown"]}

    reranker = LLMReranker(LLM(), timeout_s=2)

    with pytest.raises(LLMServiceUnavailable, match="llm_schema_invalid"):
        reranker.rerank("退货", [{"doc_id": "a", "snippet": "A"}, {"doc_id": "b", "snippet": "B"}])
