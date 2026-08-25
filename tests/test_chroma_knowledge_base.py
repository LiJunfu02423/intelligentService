from core.config import Settings
from mcp.knowledge_base import KnowledgeBase


def test_knowledge_base_falls_back_to_jsonl_when_chroma_unavailable():
    kb = KnowledgeBase(chroma_client_factory=lambda: (_ for _ in ()).throw(RuntimeError("down")))

    docs = kb.search("退货政策", filters={"doc_type": "policy"}, min_score=0.05)

    assert docs
    assert docs[0]["doc_type"] == "policy"
    assert kb.backend_name == "jsonl_fallback"


def test_knowledge_base_only_authorizes_policy_and_product_fact_evidence():
    kb = KnowledgeBase(chroma_client_factory=lambda: (_ for _ in ()).throw(RuntimeError("down")))

    policy_doc = kb.search("退款", filters={"doc_type": "policy"}, min_score=0.05)[0]
    price_doc = {"doc_id": "p1-price", "doc_type": "price", "source": "knowledge_base"}

    assert kb.to_evidence(policy_doc).claim_type == "policy"
    assert kb.to_evidence(price_doc) is None


def test_auto_rag_backend_uses_jsonl_without_initializing_chroma(monkeypatch):
    def forbidden_chroma_client(*args, **kwargs):
        raise AssertionError("auto backend must not initialize chroma during default /chat")

    monkeypatch.setattr("mcp.knowledge_base._settings_chroma_client", forbidden_chroma_client)

    kb = KnowledgeBase.from_settings(Settings(rag_backend="auto"))

    assert kb.backend_name == "jsonl"


def test_empty_chroma_knowledge_base_falls_back_without_embedding_query():
    class EmptyCollection:
        def __init__(self):
            self.queried = False

        def count(self):
            return 0

        def query(self, *args, **kwargs):
            self.queried = True
            raise AssertionError("empty collection must not query embeddings")

    class Client:
        def __init__(self):
            self.collection = EmptyCollection()

        def get_or_create_collection(self, name):
            return self.collection

    client = Client()
    kb = KnowledgeBase(chroma_client_factory=lambda: client)

    docs = kb.search("退货政策", filters={"doc_type": "policy"}, min_score=0.05)

    assert docs
    assert client.collection.queried is False
    assert kb.backend_name == "jsonl_fallback"
