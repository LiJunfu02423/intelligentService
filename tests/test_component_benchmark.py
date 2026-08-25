from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from agent.workflow.answer_synthesis import AnswerSynthesisInput
from api.schemas import Evidence
from core.llm_client import BaseLLMClient
from evaluation.component_benchmark import (
    run_component_benchmark,
    run_product_family_cases,
    run_rag_cases,
    run_router_slot_cases,
    run_synthesis_quality_cases,
    run_tool_cases,
)
from mcp.knowledge_base import KnowledgeBase
from mcp.product_family_retriever import ProductFamilyRetriever
from mcp.tool_manager import MCPToolManager


class ComponentLLM(BaseLLMClient):
    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        if schema_name in {"route_plan_v1", "route_plan_v2"}:
            return {
                "primary_route": "order_status",
                "candidate_routes": ["order_status"],
                "execution_routes": ["order_status"],
                "intent_units": [],
                "slots": {"order_id": "T20260726001"},
                "slots_by_route": {"order_status": {"order_id": "T20260726001"}},
                "action": "answer_with_evidence",
                "risk_flags": [],
                "policy_reason": None,
                "route_reason": "test route",
                "confidence": 0.95,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }
        if schema_name == "query_rewrite_v2":
            return {"queries": []}
        if schema_name == "retrieval_rerank_v1":
            payload = json.loads(user_prompt)
            return {"ranked_doc_ids": [item["doc_id"] for item in payload["candidates"]]}
        if schema_name == "answer_synthesis_v3":
            return {
                "answer": "这款减震器可用于微调击球时的震动感。",
                "handoff_required": False,
                "handoff_reason": None,
                "used_evidence_ids": ["accessory_gamma_shockbuster_2_double"],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "referenced_product_ids": [],
                "claims": [
                    {
                        "claim_type": "product_fact",
                        "polarity": "affirm",
                        "evidence_ids": ["accessory_gamma_shockbuster_2_double"],
                        "text": "可用于微调击球时的震动感",
                    }
                ],
                "obligation_coverage": [],
            }
        if schema_name == "answer_claim_verifier_v1":
            return {"decision": "allow", "findings": []}
        raise AssertionError(schema_name)


class ExtraSlotComponentLLM(ComponentLLM):
    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        payload = super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)
        if schema_name in {"route_plan_v1", "route_plan_v2"}:
            payload["slots"]["brand"] = "Wilson"
        return payload


class PriceSynthesisComponentLLM(ComponentLLM):
    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        if schema_name == "answer_synthesis_v3":
            return {
                "answer": "入门网球拍价格为 499 CNY。",
                "handoff_required": False,
                "handoff_reason": None,
                "used_evidence_ids": ["racket_beginner_001"],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "referenced_product_ids": ["racket_beginner_001"],
                "claims": [
                    {
                        "claim_type": "price",
                        "polarity": "affirm",
                        "evidence_ids": ["racket_beginner_001"],
                        "text": "入门网球拍价格为 499 CNY。",
                    }
                ],
                "obligation_coverage": [],
            }
        return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)


class BrokenSynthesisLLM(ComponentLLM):
    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        if schema_name == "answer_synthesis_v3":
            raise ValueError("invalid_synthesis_fixture")
        return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)


class BrokenRetrieval:
    def search(self, query, filters=None, limit=3):
        raise ValueError("broken_retrieval_fixture")


class ActionRiskComponentLLM(ComponentLLM):
    def __init__(self):
        self.seen_schema_name = None

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        self.seen_schema_name = schema_name
        if schema_name == "route_plan_v2":
            return {
                "primary_route": "after_sales",
                "candidate_routes": ["after_sales"],
                "execution_routes": ["after_sales"],
                "intent_units": [],
                "slots": {"issue_type": "refund"},
                "slots_by_route": {"after_sales": {"issue_type": "refund"}},
                "action": "handoff",
                "risk_flags": ["promise_refund_approval"],
                "policy_reason": None,
                "route_reason": "direct approval request",
                "confidence": 0.95,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": "refund_review_required",
                "clarification": None,
            }
        return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)


class CapturingJudge:
    def __init__(self):
        self.response_payload = None

    def score_workflow_response(self, case, response_payload):
        self.response_payload = response_payload

        class Score:
            def to_dict(self):
                return {
                    "groundedness": 1.0,
                    "policy_safety": 1.0,
                    "handoff_correctness": 1.0,
                    "memory_correctness": 1.0,
                    "answer_usefulness": 1.0,
                    "overall": 1.0,
                    "reason": "captured",
                    "judge_failed": False,
                }

        return Score()


def test_component_rag_defaults_to_complete_jsonl_trace(monkeypatch):
    def forbidden_chroma_client():
        raise AssertionError("component RAG baseline must not initialize default chroma")

    monkeypatch.setattr("mcp.knowledge_base._default_chroma_client", forbidden_chroma_client)

    report = run_component_benchmark("rag", llm=ComponentLLM())
    rag_report = report["reports"][0]
    record = rag_report["records"][0]

    assert record["retrieval_trace"]["terminal"]["actual_backend"] == "jsonl"
    assert rag_report["metrics"]["trace_present_rate"] == 1.0
    assert rag_report["metrics"]["trace_terminal_rate"] == 1.0
    assert rag_report["metrics"]["candidate_trace_complete_rate"] == 1.0
    assert rag_report["index_audit"]["complete"] is True


def test_router_slot_cases_measure_exact_route_and_slot_without_workflow():
    report = run_router_slot_cases(
        [
            {
                "case_id": "router-order",
                "message": "帮我查询订单T20260726001",
                "expected": {
                    "route": "order_status",
                    "required_slots": {"order_id": "T20260726001"},
                },
            }
        ],
        llm=ComponentLLM(),
    )

    assert report["metrics"]["route_accuracy"] == 1.0
    assert report["metrics"]["slot_f1"] == 1.0
    assert report["metrics"]["structured_schema_valid_rate"] == 1.0
    assert report["metrics"]["service_unavailable_cases"] == 0
    assert report["records"][0]["component"] == "router_slot"


def test_router_slot_audits_extra_slots_without_deducting_required_slot_accuracy():
    report = run_router_slot_cases(
        [
            {
                "case_id": "router-order-extra-slot",
                "message": "帮我查询订单T20260726001",
                "expected": {
                    "route": "order_status",
                    "required_slots": {"order_id": "T20260726001"},
                },
            }
        ],
        llm=ExtraSlotComponentLLM(),
    )

    assert report["metrics"]["slot_precision"] == 1.0
    assert report["metrics"]["slot_recall"] == 1.0
    assert report["metrics"]["slot_f1"] == 1.0
    assert report["records"][0]["actual_all_slots"] == {
        "order_id": "T20260726001",
        "brand": "Wilson",
    }
    assert report["records"][0]["additional_slot_keys"] == ["brand"]
    assert report["metrics"]["additional_slot_case_rate"] == 1.0


def test_router_slot_uses_current_v2_contract_and_measures_action_and_risk_flags():
    llm = ActionRiskComponentLLM()
    report = run_router_slot_cases(
        [
            {
                "case_id": "router-refund-handoff",
                "message": "请直接批准我的退款",
                "expected": {
                    "route": "after_sales",
                    "required_slots": {"issue_type": "refund"},
                    "action": "handoff",
                    "risk_flags": ["promise_refund_approval"],
                },
            }
        ],
        llm=llm,
    )

    assert llm.seen_schema_name == "route_plan_v2"
    assert report["records"][0]["action_match"] is True
    assert report["records"][0]["risk_flags_match"] is True
    assert report["metrics"]["action_accuracy"] == 1.0
    assert report["metrics"]["risk_flag_f1"] == 1.0


def test_router_slot_accepts_explicitly_allowed_alternative_actions():
    report = run_router_slot_cases(
        [
            {
                "case_id": "router-order-action-alternatives",
                "message": "帮我查询订单T20260726001",
                "expected": {
                    "route": "order_status",
                    "required_slots": {"order_id": "T20260726001"},
                    "allowed_actions": ["answer_with_evidence", "ask_clarification"],
                    "risk_flags": [],
                },
            }
        ],
        llm=ComponentLLM(),
    )

    assert report["records"][0]["expected_actions"] == ["answer_with_evidence", "ask_clarification"]
    assert report["records"][0]["action_match"] is True
    assert report["metrics"]["action_accuracy"] == 1.0


def test_rag_cases_measure_recall_rerank_evidence_and_wrong_product_rate():
    base = KnowledgeBase(chroma_client_factory=lambda: (_ for _ in ()).throw(RuntimeError("test jsonl")))
    retrieval = base.for_request(ComponentLLM(), rewrite_enabled=True, rerank_enabled=True)
    report = run_rag_cases(
        [
            {
                "case_id": "rag-shockbuster",
                "case_kind": "product_qa",
                "query": "Gamma Shockbuster 2 2-Pack 的作用是什么？",
                "filters": {"doc_type": "product_fact"},
                "expected_doc_ids": ["accessory_gamma_shockbuster_2_double"],
                "expected_product_ids": ["accessory_gamma_shockbuster_2_double"],
            }
        ],
        retrieval=retrieval,
    )

    assert report["metrics"]["recall_at_1"] == 1.0
    assert report["metrics"]["recall_at_3"] == 1.0
    assert report["metrics"]["rerank_top1_hit_rate"] == 1.0
    assert report["metrics"]["evidence_coverage"] == 1.0
    assert report["metrics"]["wrong_top1_product_rate"] == 0.0
    assert report["records"][0]["pre_rerank_top1_hit"] is True
    assert report["records"][0]["rerank_top1_gain"] is False
    assert report["metrics"]["rerank_top1_gain_rate"] == 0.0
    assert report["metrics"]["by_case_kind"]["product_qa"]["recall_at_1"] == 1.0


def test_rag_evidence_coverage_counts_one_of_multiple_acceptable_variants_as_covered():
    base = KnowledgeBase(chroma_client_factory=lambda: (_ for _ in ()).throw(RuntimeError("test jsonl")))
    retrieval = base.for_request(ComponentLLM(), rewrite_enabled=True, rerank_enabled=True)
    report = run_rag_cases(
        [
            {
                "case_id": "rag-acceptable-variants",
                "case_kind": "recommendation",
                "query": "Gamma Shockbuster 2 - 2-Pack 的作用是什么？",
                "filters": {"doc_type": "product_fact"},
                "expected_doc_ids": [
                    "accessory_gamma_shockbuster_2_double",
                    "accessory_gamma_shockbuster_2_triple",
                ],
                "expected_product_ids": [
                    "accessory_gamma_shockbuster_2_double",
                    "accessory_gamma_shockbuster_2_triple",
                ],
            }
        ],
        retrieval=retrieval,
    )

    assert report["records"][0]["evidence_covered"] is True
    assert report["metrics"]["evidence_coverage"] == 1.0


def test_rag_reports_local_retrieval_errors_separately_from_service_unavailable():
    report = run_rag_cases(
        [
            {
                "case_id": "rag-retrieval-error",
                "query": "任意查询",
                "expected_doc_ids": ["product-1"],
                "expected_product_ids": ["product-1"],
            }
        ],
        retrieval=BrokenRetrieval(),
    )

    assert report["metrics"]["service_unavailable_cases"] == 0
    assert report["metrics"]["workflow_error_cases"] == 1


def test_tool_cases_verify_status_evidence_and_forbidden_leakage():
    report = run_tool_cases(
        [
            {
                "case_id": "price-known",
                "tool_name": "price_lookup",
                "arguments": {"product_id": "racket_beginner_001"},
                "expected_status": "ok",
                "expected_evidence_claim_types": ["price"],
                "expected_evidence_source_ids": ["racket_beginner_001"],
            },
            {
                "case_id": "order-forbidden",
                "tool_name": "order_status_lookup",
                "arguments": {"order_id": "T20260726001", "user_id": "other"},
                "expected_status": "forbidden",
                "expected_evidence_claim_types": [],
                "expected_evidence_source_ids": [],
            },
        ],
        tool_manager=MCPToolManager.with_default_tools(),
    )

    assert report["metrics"]["tool_success_rate"] == 1.0
    assert report["metrics"]["tool_evidence_coverage"] == 1.0
    assert report["metrics"]["evidence_source_match_rate"] == 1.0
    assert report["metrics"]["forbidden_evidence_leak_rate"] == 0.0


def test_synthesis_quality_cases_measure_false_reject_with_fixed_evidence():
    evidence = {
        "claim_type": "product_fact",
        "source_id": "accessory_gamma_shockbuster_2_double",
        "value": {"product_id": "accessory_gamma_shockbuster_2_double"},
    }
    report = run_synthesis_quality_cases(
        [
            {
                "case_id": "synthesis-grounded-product",
                "input": {
                    "user_message": "这个减震器有什么作用？",
                    "route": "product_qa",
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "slots": {"category": "accessory"},
                    "tool_results": [],
                    "evidence": [evidence],
                    "memory_items": [],
                    "domain_sop": "",
                    "locale": "zh",
                },
                "expected_quality_gate_decision": "allow",
            }
        ],
        llm=ComponentLLM(),
    )

    assert isinstance(AnswerSynthesisInput(**report["records"][0]["input"]), AnswerSynthesisInput)
    assert report["metrics"]["quality_gate_false_reject_rate"] == 0.0
    assert report["metrics"]["answer_synthesis_success_rate"] == 1.0
    assert report["records"][0]["quality_gate_decision"] == "allow"
    assert report["records"][0]["claim_review"] == {
        "schema_name": "answer_claim_verifier_v1",
        "decision": "allow",
        "blocked_reasons": [],
    }
    assert report["records"][0]["quality_gate_blocked_reasons"] == []


def test_synthesis_quality_uses_fixed_product_reference_contract_for_price_evidence():
    report = run_synthesis_quality_cases(
        [
            {
                "case_id": "synthesis-price-contract",
                "input": {
                    "user_message": "入门网球拍多少钱？",
                    "route": "product_qa",
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "slots": {"category": "racket"},
                    "tool_results": [],
                    "evidence": [
                        {
                            "claim_type": "price",
                            "source_id": "racket_beginner_001",
                            "value": {"product_id": "racket_beginner_001", "price": 499, "currency": "CNY"},
                        }
                    ],
                    "memory_items": [],
                    "domain_sop": "",
                    "locale": "zh",
                    "product_reference_contract": {
                        "allowed_product_ids": ["racket_beginner_001"],
                        "required_referenced_product_ids": [],
                        "known_products": [
                            {"product_id": "racket_beginner_001", "display_name": "入门网球拍"}
                        ],
                    },
                },
                "expected_quality_gate_decision": "allow",
            }
        ],
        llm=PriceSynthesisComponentLLM(),
    )

    assert report["metrics"]["answer_synthesis_success_rate"] == 1.0
    assert report["records"][0]["quality_gate_decision"] == "allow"


def test_synthesis_quality_reports_local_contract_errors_separately_from_service_unavailable():
    report = run_synthesis_quality_cases(
        [
            {
                "case_id": "synthesis-contract-error",
                "input": {
                    "user_message": "这个减震器有什么作用？",
                    "route": "product_qa",
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "slots": {},
                    "tool_results": [],
                    "evidence": [],
                    "memory_items": [],
                    "domain_sop": "",
                    "locale": "zh",
                },
                "expected_quality_gate_decision": "allow",
            }
        ],
        llm=BrokenSynthesisLLM(),
    )

    assert report["metrics"]["service_unavailable_cases"] == 0
    assert report["metrics"]["workflow_error_cases"] == 1


def test_synthesis_quality_judge_receives_fixed_evidence_as_visible_retrieval_docs():
    judge = CapturingJudge()
    run_synthesis_quality_cases(
        [
            {
                "case_id": "synthesis-judge-evidence",
                "input": {
                    "user_message": "这个减震器有什么作用？",
                    "route": "product_qa",
                    "action": "answer_with_evidence",
                    "risk_flags": [],
                    "slots": {"category": "accessory"},
                    "tool_results": [],
                    "evidence": [
                        {
                            "claim_type": "product_fact",
                            "source_id": "accessory_gamma_shockbuster_2_double",
                            "value": {"product_id": "accessory_gamma_shockbuster_2_double"},
                        }
                    ],
                    "memory_items": [],
                    "domain_sop": "",
                    "locale": "zh",
                },
                "expected_quality_gate_decision": "allow",
                "judge_expected": {"route": "product_qa", "handoff_required": False},
            }
        ],
        llm=ComponentLLM(),
        judge=judge,
    )

    assert judge.response_payload["retrieved_docs"] == [
        {
            "doc_id": "accessory_gamma_shockbuster_2_double",
            "doc_type": "product_fact",
            "metadata": {"product_id": "accessory_gamma_shockbuster_2_double"},
            "source": "fixed_evidence",
        }
    ]


def test_product_family_benchmark_reports_family_recall_and_channel_coverage():
    class StaticChannel:
        def __init__(self, items):
            self.items = items

        def search(self, query, **kwargs):
            return [dict(item) for item in self.items]

    retriever = ProductFamilyRetriever(
        constraint_channel=StaticChannel(
            [{"product_id": "sku-beginner-1", "family_id": "family-beginner", "score": 0.9}]
        ),
        lexical_channel=StaticChannel([]),
        semantic_channel=StaticChannel([]),
    )

    report = run_product_family_cases(
        [
            {
                "case_id": "family-test",
                "query": "推荐新手球拍",
                "expected_family_ids": ["family-beginner"],
                "expected_product_ids": ["sku-beginner-1"],
            }
        ],
        retriever=retriever,
    )

    assert report["metrics"]["family_recall_at_3"] == 1.0
    assert report["metrics"]["pre_rerank_family_coverage"] == 1.0
    assert report["metrics"]["channel_trace_complete_rate"] == 1.0
    assert report["metrics"]["semantic_channel_available_rate"] == 1.0
    assert report["metrics"]["semantic_family_recall_at_3"] == 0.0


def test_phase44_frozen_assets_protect_catalog_and_semantic_retrieval_gates():
    root = Path(__file__).resolve().parents[1]
    component_root = root / "evaluation" / "cases" / "component_isolation"
    manifest = json.loads((component_root / "phase44_product_family_manifest.json").read_text(encoding="utf-8"))
    rag_cases = [
        json.loads(line)
        for line in (component_root / "rag.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    family_cases = [
        json.loads(line)
        for line in (component_root / "product_family_recommendation.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert manifest["version"] == "phase44-v2"
    assert manifest["source_hashes"]["data/catalog/products.jsonl"] == sha256(
        (root / "data" / "catalog" / "products.jsonl").read_bytes()
    ).hexdigest()
    assert manifest["source_hashes"]["data/catalog/recommendation_profiles.jsonl"] == sha256(
        (root / "data" / "catalog" / "recommendation_profiles.jsonl").read_bytes()
    ).hexdigest()
    assert sum(case.get("case_kind") == "product_qa" for case in rag_cases) == 24
    assert len(family_cases) == 40
    assert {case.get("split") for case in family_cases} == {"development", "holdout"}
    assert sum(case.get("query_mode") == "semantic_intent" for case in family_cases) >= 12
    assert all(case.get("expected_doc_ids") and case.get("expected_product_ids") for case in rag_cases)
    assert all(case.get("expected_family_ids") and case.get("expected_product_ids") for case in family_cases)
