from agent.workflow.answer_claim_verifier import AnswerClaimReview
from agent.workflow.quality_gate import QualityGate
from mcp.knowledge_base import KnowledgeBase


def test_rag_docs_never_authorize_strong_commerce_facts():
    kb = KnowledgeBase(chroma_client_factory=lambda: (_ for _ in ()).throw(RuntimeError("no chroma")))

    for doc_type in ["price", "inventory", "order_status", "logistics"]:
        assert kb.to_evidence({"doc_id": f"{doc_type}-doc", "doc_type": doc_type}) is None


def test_quality_gate_blocks_strong_facts_without_matching_evidence():
    gate = QualityGate()

    review = AnswerClaimReview("rewrite_safe", ["unregistered_affirmative_claim"])
    assert not gate.check("这款价格是999元。", [], locale="zh", review=review).allowed
    assert not gate.check("这款目前现货。", [], locale="zh", review=review).allowed
    assert not gate.check("订单状态是已发货。", [], locale="zh", review=review).allowed
    assert not gate.check("物流已经在运输中。", [], locale="zh", review=review).allowed
