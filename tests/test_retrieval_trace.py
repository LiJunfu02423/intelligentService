import json

from mcp.knowledge_base import KnowledgeBase
from mcp.retrieval_trace import RetrievalTrace


def test_retrieval_trace_hashes_query_and_projects_candidates():
    query = "高级选手想要一双网球鞋"
    trace = RetrievalTrace.start(query, {"doc_type": "product_fact"})
    trace.record_channel(
        "original",
        query,
        [
            {
                "doc_id": "shoe-1",
                "score": 0.9,
                "snippet": "这段商品全文不能写进 trace。",
                "metadata": {"family_id": "family:shoe:1", "display_name": "Private Shoe"},
            }
        ],
    )

    payload = trace.to_dict()
    serialized = json.dumps(payload, ensure_ascii=False)

    assert query not in serialized
    assert "商品全文" not in serialized
    assert "Private Shoe" not in serialized
    assert payload["query"]["sha256"]
    assert payload["query"]["length"] == len(query)
    assert payload["filter_keys"] == ["doc_type"]
    assert payload["channels"][0]["candidates"] == [
        {
            "doc_id": "shoe-1",
            "score": 0.9,
            "family_id": "family:shoe:1",
            "rank": 1,
        }
    ]


def test_retrieval_trace_debug_mode_keeps_query_only_when_explicitly_requested():
    trace = RetrievalTrace.start("退货政策是什么", None, include_query=True)

    assert trace.to_dict()["query"]["raw"] == "退货政策是什么"


def test_knowledge_base_debug_trace_is_request_scoped():
    base = KnowledgeBase(use_chroma=False, configured_backend="jsonl")
    debug_view = base.for_request(debug_trace=True)

    base.search("退货政策", filters={"doc_type": "policy"})
    debug_view.search("退货政策", filters={"doc_type": "policy"})

    assert "raw" not in base.last_trace.to_dict()["query"]
    assert debug_view.last_trace.to_dict()["query"]["raw"] == "退货政策"


def test_jsonl_selection_is_not_reported_as_fallback():
    kb = KnowledgeBase(use_chroma=False, configured_backend="jsonl")

    kb.search("退货政策", filters={"doc_type": "policy"})

    terminal = kb.last_trace.to_dict()["terminal"]
    assert terminal["fallback_reason"] is None
    assert terminal["selection_reason"] == "jsonl_selected"


def test_empty_chroma_trace_records_fallback_reason():
    class EmptyCollection:
        def count(self):
            return 0

    class EmptyClient:
        def get_or_create_collection(self, name):
            return EmptyCollection()

    kb = KnowledgeBase(chroma_client_factory=EmptyClient)

    kb.search("退货政策", filters={"doc_type": "policy"})

    trace = kb.last_trace.to_dict()
    assert trace["terminal"]["actual_backend"] == "jsonl_fallback"
    assert trace["terminal"]["fallback_reason"] == "chroma_empty_collection"


def test_index_audit_marks_incomplete_chroma_without_writing():
    expected_docs = [
        {
            "doc_id": "policy-return",
            "source": "policy",
            "doc_type": "policy",
            "snippet": "return policy",
            "updated_at": "2026-01-01",
        },
        {
            "doc_id": "policy-refund",
            "source": "policy",
            "doc_type": "policy",
            "snippet": "refund policy",
            "updated_at": "2026-01-01",
        },
    ]

    class PartialCollection:
        def count(self):
            return 1

        def get(self, include):
            assert include == ["documents", "metadatas"]
            return {
                "ids": ["policy-return"],
                "documents": ["return policy"],
                "metadatas": [
                    {
                        "source": "policy",
                        "doc_type": "policy",
                        "updated_at": "2026-01-01",
                    }
                ],
            }

    class PartialClient:
        def get_or_create_collection(self, name):
            return PartialCollection()

    audit = KnowledgeBase(chroma_client_factory=PartialClient).audit_index(expected_docs)

    assert audit.complete is False
    assert audit.missing_doc_count == 1
    assert audit.unexpected_doc_count == 0
    assert audit.actual_document_count == 1


def test_pipeline_trace_keeps_channel_merge_and_rerank_stages():
    class Adapter:
        def search(self, query, filters=None, min_score=0.0, limit=3):
            if query == "退款步骤":
                return [
                    {"doc_id": "return", "source": "policy", "score": 0.8},
                    {"doc_id": "refund", "source": "policy", "score": 0.7},
                ]
            return [{"doc_id": "return", "source": "policy", "score": 0.9}]

    class Rewriter:
        def rewrite(self, query, n=3):
            return ["退款步骤"]

    class ReverseReranker:
        def rerank(self, query, docs):
            return list(reversed(docs))

    kb = KnowledgeBase(
        fallback=Adapter(),
        rewriter=Rewriter(),
        reranker=ReverseReranker(),
        use_chroma=False,
        configured_backend="jsonl",
    )

    docs = kb.search("退货政策", filters={"doc_type": "policy"}, limit=2)
    trace = kb.last_trace.to_dict()

    assert [item["channel"] for item in trace["channels"]] == ["original", "rewrite:1"]
    assert trace["merge"]["candidate_doc_ids"] == ["return", "refund"]
    assert trace["rerank"] == {
        "enabled": True,
        "input_doc_ids": ["return", "refund"],
        "output_doc_ids": ["refund", "return"],
    }
    assert [doc["doc_id"] for doc in docs] == ["refund", "return"]
