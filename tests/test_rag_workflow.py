import json

from agent.runner import AgentRunner
from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from api.schemas import Evidence
from core.llm_client import FakeLLMClient
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import semantic_route_arbiter_response


def test_product_qa_returns_retrieved_docs():
    runner = AgentRunner.fake()

    response = runner.chat("这款拍子的重量是多少", user_id="user-123")

    assert response.route == "product_qa"
    assert response.retrieved_docs


def test_agent_runner_enables_query_rewrite_and_rerank_in_request_scope():
    runner = AgentRunner.fake()

    response = runner.chat("退货政策是什么", user_id="user-123")

    assert runner.settings.rag_rewrite_enabled is True
    assert runner.settings.rag_rerank_enabled is True
    assert response.retrieved_docs
    assert runner.retrieval.rewriter is None
    assert runner.retrieval.reranker is None
    assert runner.retrieval._pipeline is None


def test_workflow_metadata_contains_safe_retrieval_trace():
    message = "给我推荐一支新手球拍"
    response = AgentRunner.fake().chat(message, user_id="user-123", session_id="trace-session")

    trace = response.metadata["retrieval"]["trace"]

    assert trace["query"]["sha256"]
    assert trace["terminal"]
    assert message not in json.dumps(trace, ensure_ascii=False)


def test_after_sales_policy_uses_retrieval_without_breaking_evidence_gate():
    runner = AgentRunner.fake()

    response = runner.chat("退货政策是什么", user_id="user-123")

    assert response.route == "after_sales"
    assert response.retrieved_docs
    assert not response.metadata["quality_gate"]["blocked"]


def test_product_recommendation_passes_retrieval_evidence_into_answer_synthesis():
    class Retrieval:
        backend_name = "test"

        def search(self, query, filters=None, min_score=0.0, limit=3):
            assert filters == {"doc_type": "product_fact"}
            return [
                {
                    "doc_id": "catalog-retrieved-1",
                    "doc_type": "product_fact",
                    "source": "product_catalog",
                    "snippet": "Balanced racket for intermediate players.",
                    "metadata": {"product_id": "catalog-retrieved-1", "display_name": "Test Racket"},
                }
            ]

        def to_evidence(self, doc):
            return Evidence(
                claim_type="product_fact",
                source_id=doc["doc_id"],
                value=doc["metadata"],
            )

    class SynthesisSpyLLM(FakeLLMClient):

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "product_recommendation",
                    "candidate_routes": ["product_recommendation"],
                    "slots": {"category": "racket", "skill_level": "intermediate"},
                    "slots_by_route": {
                        "product_recommendation": {"category": "racket", "skill_level": "intermediate"}
                    },
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "confidence": 0.9,
                    "urgency": "normal",
                    "mixed_intent": False,
                }
            if schema_name == "recommendation_decision_v2":
                payload = json.loads(user_prompt)
                candidates = payload["candidates"]
                evaluations = [
                    {
                        "product_id": candidate["product_id"],
                        "satisfies": [],
                        "tradeoffs": [],
                        "evidence_ids": list(candidate["evidence_ids"]),
                    }
                    for candidate in candidates
                ]
                primary = next(
                    (item["product_id"] for item in evaluations if item["evidence_ids"]),
                    None,
                )
                return {
                    "user_constraints": [],
                    "candidate_evaluations": evaluations,
                    "primary_product_id": primary,
                    "alternative_product_ids": [],
                    "clarification_needed": [] if primary else ["candidate_constraints"],
                    "decision_reason": "test fixture selects one verified candidate",
                }
            if schema_name == "answer_synthesis_v3":
                payload = json.loads(user_prompt)
                assert "catalog-retrieved-1" in user_prompt
                evidence_ids = [item["source_id"] for item in payload["evidence"]]
                return {
                    "answer": "已基于检索到的目录证据生成进阶球拍建议。",
                    "handoff_required": False,
                    "handoff_reason": None,
                    "used_evidence_ids": evidence_ids,
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "referenced_product_ids": [],
                    "claims": [],
                    "obligation_coverage": [
                        {
                            "obligation_id": item["id"],
                            "status": "clarification_needed"
                            if item["kind"] == "request_missing_field"
                            else "addressed",
                            "evidence_ids": list(item["evidence_ids"]),
                            "referenced_product_ids": [],
                            "used_memory_ids": [],
                        }
                        for item in payload["answer_obligations"]
                    ],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("retrieval-to-synthesis")
    workflow = TennisWorkflowAgent(
        llm=SynthesisSpyLLM(),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        retrieval=Retrieval(),
    )

    response = workflow.run("推荐一支进阶网球拍", user_id="user-123", session_id="s1")

    assert response.retrieved_docs[0]["doc_id"] == "catalog-retrieved-1"
    assert "catalog-retrieved-1" in response.metadata["answer_synthesis"]["used_evidence_ids"]
