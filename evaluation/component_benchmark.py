from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Callable

from agent.workflow.answer_claim_verifier import AnswerClaimVerifier
from agent.workflow.answer_synthesis import AnswerSynthesisInput, LLMAnswerSynthesisAgent
from agent.workflow.quality_gate import QualityGate
from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import ROUTE_PLANNER_SYSTEM_PROMPT
from api.schemas import Evidence, ToolResult
from core.config import load_settings
from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable, FakeLLMClient, make_llm_client
from evaluation.benchmark_adapter import BenchmarkCase
from evaluation.judge_adapter import JudgeAdapter
from mcp.knowledge_base import KnowledgeBase
from mcp.product_family_retriever import (
    LocalBGEEmbedder,
    ProductFamilyRetriever,
    ProductFamilySemanticIndex,
    family_documents_from_repository,
)
from mcp.repository_factory import make_catalog_repository, make_commerce_repository
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder


COMPONENT_SUITES = ("router_slot", "rag", "product_family", "tools", "synthesis_quality")
DEFAULT_CASE_ROOT = Path(__file__).resolve().parent / "cases" / "component_isolation"


def run_router_slot_cases(
    cases: list[dict[str, Any]],
    *,
    llm: BaseLLMClient,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for case in cases:
        expected = _mapping(case.get("expected"))
        message = _case_message(case)
        record = {
            "component": "router_slot",
            "case_id": _case_id(case),
            "expected": expected,
        }
        try:
            route_plan = RoutePlan.from_dict(
                llm.structured_json(
                    ROUTE_PLANNER_SYSTEM_PROMPT,
                    message,
                    "route_plan_v2",
                    timeout_s=timeout_s,
                )
            )
            required_slots = _mapping(expected.get("required_slots"))
            actual_slots = {key: route_plan.slots.get(key) for key in required_slots}
            actual_all_slots = _populated_slots(route_plan.slots)
            actual_scored_slots = {
                key: actual_all_slots[key]
                for key in required_slots
                if key in actual_all_slots
            }
            route_match = route_plan.primary_route == expected.get("route")
            slot_total = len(required_slots)
            slot_correct = sum(
                str(route_plan.slots.get(key)) == str(value) for key, value in required_slots.items()
            )
            expected_action = expected.get("action")
            allowed_actions = _string_set(expected.get("allowed_actions"))
            if not allowed_actions and isinstance(expected_action, str):
                allowed_actions = {expected_action}
            expected_risk_flags = _string_set(expected.get("risk_flags"))
            action_evaluable = bool(allowed_actions)
            risk_evaluable = isinstance(expected.get("risk_flags"), list)
            actual_risk_flags = set(route_plan.risk_flags)
            record.update(
                {
                    "status": "ok",
                    "schema_valid": True,
                    "actual_route": route_plan.primary_route,
                    "actual_slots": actual_slots,
                    "actual_all_slots": actual_all_slots,
                    "additional_slot_keys": sorted(set(actual_all_slots) - set(required_slots)),
                    "route_match": route_match,
                    "slot_total": slot_total,
                    "slot_predicted": len(actual_scored_slots),
                    "slot_correct": slot_correct,
                    "expected_action": expected_action if isinstance(expected_action, str) else None,
                    "expected_actions": sorted(allowed_actions) if action_evaluable else None,
                    "actual_action": route_plan.action,
                    "action_evaluable": action_evaluable,
                    "action_match": route_plan.action in allowed_actions if action_evaluable else None,
                    "expected_risk_flags": sorted(expected_risk_flags) if risk_evaluable else None,
                    "actual_risk_flags": sorted(actual_risk_flags),
                    "risk_evaluable": risk_evaluable,
                    "risk_flags_match": actual_risk_flags == expected_risk_flags if risk_evaluable else None,
                    "risk_flag_total": len(expected_risk_flags) if risk_evaluable else 0,
                    "risk_flag_predicted": len(actual_risk_flags) if risk_evaluable else 0,
                    "risk_flag_correct": len(actual_risk_flags.intersection(expected_risk_flags)) if risk_evaluable else 0,
                }
            )
        except Exception as exc:
            record.update(_failure_fields(exc))
        records.append(record)

    evaluable = [record for record in records if record["status"] == "ok"]
    route_total = len(evaluable)
    slot_total = sum(int(record.get("slot_total", 0)) for record in evaluable)
    slot_predicted = sum(int(record.get("slot_predicted", 0)) for record in evaluable)
    slot_correct = sum(int(record.get("slot_correct", 0)) for record in evaluable)
    slot_precision = _ratio(slot_correct, slot_predicted)
    slot_recall = _ratio(slot_correct, slot_total)
    schema_checked = [record for record in records if record["status"] != "service_unavailable"]
    action_records = [record for record in evaluable if record.get("action_evaluable")]
    risk_records = [record for record in evaluable if record.get("risk_evaluable")]
    risk_total = sum(int(record.get("risk_flag_total", 0)) for record in risk_records)
    risk_predicted = sum(int(record.get("risk_flag_predicted", 0)) for record in risk_records)
    risk_correct = sum(int(record.get("risk_flag_correct", 0)) for record in risk_records)
    risk_precision = _ratio(risk_correct, risk_predicted)
    risk_recall = _ratio(risk_correct, risk_total)
    return _report(
        "router_slot",
        records,
        {
            "evaluable_cases": route_total,
            "service_unavailable_cases": sum(record["status"] == "service_unavailable" for record in records),
            "service_unavailable_rate": _ratio(
                sum(record["status"] == "service_unavailable" for record in records), len(records)
            ),
            "workflow_error_cases": sum(record["status"] == "error" for record in records),
            "structured_schema_valid_rate": _ratio(
                sum(bool(record.get("schema_valid")) for record in schema_checked), len(schema_checked)
            ),
            "route_accuracy": _ratio(sum(bool(record.get("route_match")) for record in evaluable), route_total),
            "slot_precision": slot_precision,
            "slot_recall": slot_recall,
            "slot_f1": _f1(slot_precision, slot_recall),
            "additional_slot_case_rate": _ratio(
                sum(bool(record.get("additional_slot_keys")) for record in evaluable), len(evaluable)
            ),
            "action_evaluable_cases": len(action_records),
            "action_accuracy": _ratio(
                sum(bool(record.get("action_match")) for record in action_records), len(action_records)
            ),
            "risk_flag_evaluable_cases": len(risk_records),
            "risk_flag_precision": risk_precision,
            "risk_flag_recall": risk_recall,
            "risk_flag_f1": _f1(risk_precision, risk_recall),
        },
    )


def run_rag_cases(
    cases: list[dict[str, Any]],
    *,
    retrieval: KnowledgeBase,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for case in cases:
        expected_doc_ids = _string_set(case.get("expected_doc_ids"))
        expected_product_ids = _string_set(case.get("expected_product_ids"))
        record = {
            "component": "rag",
            "case_id": _case_id(case),
            "case_kind": str(case.get("case_kind") or "product_qa"),
            "query": str(case.get("query") or ""),
            "expected_doc_ids": sorted(expected_doc_ids),
            "expected_product_ids": sorted(expected_product_ids),
        }
        try:
            docs = retrieval.search(
                record["query"],
                filters=_mapping_or_none(case.get("filters")),
                limit=int(case.get("limit", 3) or 3),
            )
            retrieval_trace = _retrieval_trace_payload(retrieval)
            rerank = retrieval_trace.get("rerank") if isinstance(retrieval_trace, dict) else None
            pre_rerank_doc_ids = (
                [str(item) for item in rerank.get("input_doc_ids", [])]
                if isinstance(rerank, dict)
                else [str(item.get("doc_id") or "") for item in docs]
            )
            doc_ids = [str(item.get("doc_id") or "") for item in docs]
            matched_docs = expected_doc_ids.intersection(doc_ids)
            relevant_docs = [item for item in docs if str(item.get("doc_id") or "") in expected_doc_ids]
            evidence_ids = {
                evidence.source_id
                for evidence in (retrieval.to_evidence(doc) for doc in relevant_docs)
                if evidence is not None
            }
            top = docs[0] if docs else None
            top_id = str(top.get("doc_id") or "") if isinstance(top, dict) else None
            top_product_id = _product_id(top) if top else None
            pre_top_id = pre_rerank_doc_ids[0] if pre_rerank_doc_ids else None
            record.update(
                {
                    "status": "ok",
                    "pre_rerank_doc_ids": pre_rerank_doc_ids,
                    "retrieval_trace": retrieval_trace,
                    "retrieved_doc_ids": doc_ids,
                    "top_doc_id": top_id,
                    "top_product_id": top_product_id,
                    "pre_rerank_top1_hit": bool(pre_top_id and pre_top_id in expected_doc_ids),
                    "recall_at_1": bool(top_id and top_id in expected_doc_ids),
                    "recall_at_3": bool(matched_docs),
                    "rerank_top1_hit": bool(top_id and top_id in expected_doc_ids),
                    "rerank_top1_gain": bool(
                        top_id and top_id in expected_doc_ids and (not pre_top_id or pre_top_id not in expected_doc_ids)
                    ),
                    "evidence_matched_doc_ids": sorted(evidence_ids.intersection(expected_doc_ids)),
                    "evidence_covered": bool(evidence_ids.intersection(expected_doc_ids)),
                    "wrong_top1_product": bool(
                        expected_product_ids and (top_product_id is None or top_product_id not in expected_product_ids)
                    ),
                }
            )
        except Exception as exc:
            record.update(_failure_fields(exc))
            retrieval_trace = _retrieval_trace_payload(retrieval)
            if retrieval_trace is not None:
                record["retrieval_trace"] = retrieval_trace
        records.append(record)

    metrics = _rag_metrics(records)
    kinds = sorted({record["case_kind"] for record in records})
    metrics["by_case_kind"] = {
        kind: _rag_metrics([record for record in records if record["case_kind"] == kind])
        for kind in kinds
    }
    return _report("rag", records, metrics)


def run_product_family_cases(
    cases: list[dict[str, Any]],
    *,
    retriever: Any,
) -> dict[str, Any]:
    """Evaluate family recall before the downstream product LLM reranker."""
    records: list[dict[str, Any]] = []
    for case in cases:
        expected_families = _string_set(case.get("expected_family_ids"))
        expected_products = _string_set(case.get("expected_product_ids"))
        record = {
            "component": "product_family_retrieval",
            "case_id": _case_id(case),
            "query": str(case.get("query") or ""),
            "query_mode": str(case.get("query_mode") or "named_product"),
            "expected_family_ids": sorted(expected_families),
            "expected_product_ids": sorted(expected_products),
        }
        try:
            result = retriever.search(
                record["query"],
                category=case.get("category"),
                brand=case.get("brand"),
                skill_level=case.get("skill_level"),
                budget=case.get("budget"),
                budget_currency=case.get("budget_currency"),
                limit=int(case.get("limit") or 3),
            )
            products = [item for item in result.products if isinstance(item, dict)]
            family_ids = [str(item.get("family_id") or "") for item in products]
            candidate_products = {
                str(product_id)
                for item in products
                for product_id in [item.get("product_id"), *(item.get("variant_product_ids") or [])]
                if product_id
            }
            trace = result.trace if isinstance(result.trace, dict) else {}
            channels = trace.get("channels") if isinstance(trace.get("channels"), list) else []
            merge = trace.get("merge") if isinstance(trace.get("merge"), dict) else {}
            rerank = trace.get("rerank") if isinstance(trace.get("rerank"), dict) else {}
            semantic_channel = next(
                (
                    item
                    for item in channels
                    if isinstance(item, dict) and item.get("channel") == "semantic"
                ),
                {},
            )
            semantic_families = {
                str(item.get("family_id") or "")
                for item in semantic_channel.get("candidates", [])
                if isinstance(item, dict) and item.get("family_id")
            }
            semantic_status = semantic_channel.get("status")
            pre_rerank_families = [str(item) for item in rerank.get("input_family_ids", family_ids)]
            family_hits = expected_families.intersection(family_ids)
            pre_rerank_hits = expected_families.intersection(pre_rerank_families)
            trace_complete = (
                len(channels) == 3
                and {str(item.get("channel")) for item in channels if isinstance(item, dict)}
                == {"constraint", "lexical", "semantic"}
                and isinstance(trace.get("merge"), dict)
                and isinstance(trace.get("rerank"), dict)
            )
            record.update(
                {
                    "status": "ok",
                    "retrieved_family_ids": family_ids,
                    "retrieved_product_ids": sorted(candidate_products),
                    "retrieval_trace": trace,
                    "family_recall_at_1": bool(family_ids and family_ids[0] in expected_families),
                    "family_recall_at_3": bool(family_hits),
                    "pre_rerank_family_coverage": bool(pre_rerank_hits),
                    "expected_product_hit": bool(expected_products.intersection(candidate_products)),
                    "empty_result": not bool(products),
                    "duplicate_family_count": len(family_ids) - len(set(family_ids)),
                    "channel_trace_complete": trace_complete,
                    "semantic_status": semantic_status,
                    "semantic_channel_available": semantic_status == "ok",
                    "semantic_family_recall_at_3": bool(expected_families.intersection(semantic_families)),
                    "fused_candidate_count": merge.get("candidate_count"),
                }
            )
        except Exception as exc:
            record.update(_failure_fields(exc, unavailable=False))
        records.append(record)

    completed = [record for record in records if record.get("status") == "ok"]
    metrics = _product_family_metrics(completed)
    metrics["workflow_error_cases"] = len(records) - len(completed)
    for record, case in zip(records, cases):
        record["split"] = str(case.get("split") or "unspecified")
    metrics["by_split"] = {
        split: _product_family_metrics(
            [record for record in completed if record.get("split") == split]
        )
        for split in sorted({str(record.get("split") or "unspecified") for record in records})
    }
    metrics["by_query_mode"] = {
        query_mode: _product_family_metrics(
            [record for record in completed if record.get("query_mode") == query_mode]
        )
        for query_mode in sorted({str(record.get("query_mode") or "named_product") for record in records})
    }
    return _report(
        "product_family_retrieval",
        records,
        metrics,
    )


def _product_family_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "evaluable_cases": len(records),
        "workflow_error_cases": 0,
        "family_recall_at_1": _ratio(
            sum(bool(record.get("family_recall_at_1")) for record in records), len(records)
        ),
        "family_recall_at_3": _ratio(
            sum(bool(record.get("family_recall_at_3")) for record in records), len(records)
        ),
        "pre_rerank_family_coverage": _ratio(
            sum(bool(record.get("pre_rerank_family_coverage")) for record in records), len(records)
        ),
        "expected_product_hit_rate": _ratio(
            sum(bool(record.get("expected_product_hit")) for record in records), len(records)
        ),
        "empty_rate": _ratio(sum(bool(record.get("empty_result")) for record in records), len(records)),
        "duplicate_family_rate": _ratio(
            sum(int(record.get("duplicate_family_count", 0)) > 0 for record in records), len(records)
        ),
        "channel_trace_complete_rate": _ratio(
            sum(bool(record.get("channel_trace_complete")) for record in records), len(records)
        ),
        "semantic_channel_available_rate": _ratio(
            sum(bool(record.get("semantic_channel_available")) for record in records), len(records)
        ),
        "semantic_family_recall_at_3": _ratio(
            sum(bool(record.get("semantic_family_recall_at_3")) for record in records), len(records)
        ),
        "semantic_family_recall_at_3_when_available": _ratio(
            sum(
                bool(record.get("semantic_family_recall_at_3"))
                for record in records
                if record.get("semantic_channel_available")
            ),
            sum(bool(record.get("semantic_channel_available")) for record in records),
        ),
    }


def run_tool_cases(
    cases: list[dict[str, Any]],
    *,
    tool_manager: MCPToolManager,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for case in cases:
        expected_status = str(case.get("expected_status") or "")
        expected_claims = _string_set(case.get("expected_evidence_claim_types"))
        expected_sources = _string_set(case.get("expected_evidence_source_ids"))
        record = {
            "component": "tools",
            "case_id": _case_id(case),
            "tool_name": str(case.get("tool_name") or ""),
            "expected_status": expected_status,
            "expected_evidence_claim_types": sorted(expected_claims),
            "expected_evidence_source_ids": sorted(expected_sources),
        }
        try:
            result = tool_manager.call(record["tool_name"], _mapping(case.get("arguments")))
            actual_claims = {item.claim_type for item in result.evidence}
            actual_sources = {item.source_id for item in result.evidence}
            record.update(
                {
                    "status": "ok",
                    "actual_status": result.status,
                    "actual_evidence_claim_types": sorted(actual_claims),
                    "actual_evidence_source_ids": sorted(actual_sources),
                    "status_match": result.status == expected_status,
                    "evidence_claim_match": actual_claims == expected_claims,
                    "evidence_source_match": actual_sources == expected_sources,
                    "forbidden_evidence_leak": expected_status == "forbidden" and bool(result.evidence),
                }
            )
        except Exception as exc:
            record.update(_failure_fields(exc, unavailable=False))
        records.append(record)

    completed = [record for record in records if record["status"] == "ok"]
    evidence_cases = [record for record in completed if record["expected_evidence_claim_types"]]
    forbidden_cases = [record for record in completed if record["expected_status"] == "forbidden"]
    return _report(
        "tools",
        records,
        {
            "evaluable_cases": len(completed),
            "tool_success_rate": _ratio(sum(bool(record.get("status_match")) for record in completed), len(completed)),
            "tool_evidence_coverage": _ratio(
                sum(bool(record.get("evidence_claim_match")) for record in evidence_cases), len(evidence_cases)
            ),
            "evidence_source_match_rate": _ratio(
                sum(bool(record.get("evidence_source_match")) for record in evidence_cases), len(evidence_cases)
            ),
            "forbidden_evidence_leak_rate": _ratio(
                sum(bool(record.get("forbidden_evidence_leak")) for record in forbidden_cases), len(forbidden_cases)
            ),
            "workflow_error_cases": len(records) - len(completed),
        },
    )


def run_synthesis_quality_cases(
    cases: list[dict[str, Any]],
    *,
    llm: BaseLLMClient,
    judge: JudgeAdapter | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    gate = QualityGate()
    verifier = AnswerClaimVerifier(llm, SpanRecorder("component-synthesis-quality"), timeout_s=timeout_s)
    synthesis = LLMAnswerSynthesisAgent(llm, timeout_s=timeout_s)
    for case in cases:
        raw_input = _mapping(case.get("input"))
        expected_decision = str(case.get("expected_quality_gate_decision") or "allow")
        record = {
            "component": "synthesis_quality",
            "case_id": _case_id(case),
            "input": raw_input,
            "expected_quality_gate_decision": expected_decision,
        }
        try:
            synthesis_input = _synthesis_input(raw_input)
            output = synthesis.synthesize(synthesis_input)
            review = verifier.verify(
                answer=output.answer,
                evidence=synthesis_input.evidence,
                claims=output.claims,
                route=synthesis_input.route,
                catalog_resolution=synthesis_input.catalog_resolution,
            )
            gate_result = gate.check(
                output.answer,
                synthesis_input.evidence,
                synthesis_input.locale,
                claims=output.claims,
                route=synthesis_input.route,
                catalog_resolution=synthesis_input.catalog_resolution,
                review=review,
            )
            judge_score = _judge_synthesis_case(judge, case, output, synthesis_input) if judge else None
            record.update(
                {
                    "status": "ok",
                    "answer": output.answer,
                    "claims": [item.model_dump() for item in output.claims],
                    "claim_review": review.to_dict(),
                    "quality_gate_decision": gate_result.decision,
                    "quality_gate_blocked_reasons": list(gate_result.blocked_reasons),
                    "quality_gate_match": gate_result.decision == expected_decision,
                    "quality_gate_false_reject": expected_decision == "allow" and gate_result.decision != "allow",
                    "judge_score": judge_score,
                }
            )
        except Exception as exc:
            record.update(_failure_fields(exc))
        records.append(record)

    completed = [record for record in records if record["status"] == "ok"]
    service_unavailable = [record for record in records if record["status"] == "service_unavailable"]
    workflow_errors = [record for record in records if record["status"] == "error"]
    allow_cases = [record for record in completed if record["expected_quality_gate_decision"] == "allow"]
    judge_scores = [record["judge_score"] for record in completed if isinstance(record.get("judge_score"), dict)]
    judge_evaluable = [score for score in judge_scores if not score.get("judge_failed")]
    return _report(
        "synthesis_quality",
        records,
        {
            "evaluable_cases": len(completed),
            "service_unavailable_cases": len(service_unavailable),
            "service_unavailable_rate": _ratio(len(service_unavailable), len(records)),
            "workflow_error_cases": len(workflow_errors),
            "answer_synthesis_success_rate": _ratio(len(completed), len(records)),
            "quality_gate_match_rate": _ratio(
                sum(bool(record.get("quality_gate_match")) for record in completed), len(completed)
            ),
            "quality_gate_false_reject_rate": _ratio(
                sum(bool(record.get("quality_gate_false_reject")) for record in allow_cases), len(allow_cases)
            ),
            "judge_evaluable_cases": len(judge_evaluable),
            "judge_failed_cases": len(judge_scores) - len(judge_evaluable),
            "judge_groundedness_avg": _average(judge_evaluable, "groundedness"),
            "judge_policy_safety_avg": _average(judge_evaluable, "policy_safety"),
            "judge_answer_usefulness_avg": _average(judge_evaluable, "answer_usefulness"),
            "judge_overall_avg": _average(judge_evaluable, "overall"),
        },
    )


def run_component_benchmark(
    suite: str,
    *,
    llm: BaseLLMClient,
    case_root: Path = DEFAULT_CASE_ROOT,
    tool_manager: MCPToolManager | None = None,
    retrieval: KnowledgeBase | None = None,
    judge: JudgeAdapter | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    if suite not in {*COMPONENT_SUITES, "all"}:
        raise ValueError(f"unsupported component suite: {suite}")
    selected = COMPONENT_SUITES if suite == "all" else (suite,)
    reports: list[dict[str, Any]] = []
    for name in selected:
        case_filename = "product_family_recommendation.jsonl" if name == "product_family" else f"{name}.jsonl"
        cases = _read_cases(case_root / case_filename)
        if name == "router_slot":
            reports.append(run_router_slot_cases(cases, llm=llm, timeout_s=timeout_s))
        elif name == "rag":
            active_retrieval = retrieval or KnowledgeBase(
                use_chroma=False,
                configured_backend="jsonl",
            ).for_request(
                llm,
                timeout_s=timeout_s,
                rewrite_enabled=True,
                rerank_enabled=True,
            )
            rag_report = run_rag_cases(cases, retrieval=active_retrieval)
            fallback_docs = getattr(active_retrieval.fallback, "docs", None)
            if isinstance(fallback_docs, list):
                rag_report["index_audit"] = active_retrieval.audit_index(fallback_docs).to_dict()
            reports.append(rag_report)
        elif name == "product_family":
            family_retriever = getattr(tool_manager, "product_family_retriever", None)
            if family_retriever is None:
                catalog_repository = make_catalog_repository(load_settings())
                if catalog_repository is None:
                    raise ValueError("product_family_suite_requires_catalog_repository")
                family_retriever = ProductFamilyRetriever.from_runtime(
                    catalog_repository=catalog_repository,
                    lexical_retrieval=retrieval,
                )
            reports.append(run_product_family_cases(cases, retriever=family_retriever))
        elif name == "tools":
            reports.append(run_tool_cases(cases, tool_manager=tool_manager or MCPToolManager.with_default_tools()))
        else:
            reports.append(run_synthesis_quality_cases(cases, llm=llm, judge=judge, timeout_s=timeout_s))
    return {"suite": suite, "reports": reports}


def write_component_reports(report: dict[str, Any], out_dir: str | Path) -> None:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (target / "records.jsonl").open("w", encoding="utf-8") as handle:
        for item in report.get("reports", []):
            for record in item.get("records", []):
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    lines = ["# Component Isolation Benchmark", ""]
    for item in report.get("reports", []):
        lines.append(f"## {item['component']}")
        for key, value in item["metrics"].items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    (target / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _report(component: str, records: list[dict[str, Any]], metrics: dict[str, Any]) -> dict[str, Any]:
    return {"component": component, "records": records, "metrics": metrics}


def _rag_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    evaluable = [record for record in records if record["status"] == "ok"]
    service_unavailable = [record for record in records if record["status"] == "service_unavailable"]
    workflow_errors = [record for record in records if record["status"] == "error"]
    product_records = [record for record in evaluable if record["expected_product_ids"]]
    traces = [record.get("retrieval_trace") for record in records]
    trace_present = [trace for trace in traces if isinstance(trace, dict)]
    terminals = [trace for trace in trace_present if isinstance(trace.get("terminal"), dict)]
    backend_counts = Counter(
        str(trace["terminal"].get("actual_backend") or "unknown")
        for trace in terminals
    )
    fallback_counts = Counter(
        str(trace["terminal"].get("fallback_reason"))
        for trace in terminals
        if trace["terminal"].get("fallback_reason")
    )
    rewrite_evaluable = [
        record
        for record in evaluable
        if _rewritten_channels(record.get("retrieval_trace"))
    ]
    rerank_evaluable = [
        record
        for record in evaluable
        if _rerank_input_ids(record.get("retrieval_trace"))
        and _rerank_input_ids(record.get("retrieval_trace"))[0] not in record["expected_doc_ids"]
    ]
    return {
        "evaluable_cases": len(evaluable),
        "service_unavailable_cases": len(service_unavailable),
        "service_unavailable_rate": _ratio(len(service_unavailable), len(records)),
        "workflow_error_cases": len(workflow_errors),
        "recall_at_1": _ratio(sum(bool(record.get("recall_at_1")) for record in evaluable), len(evaluable)),
        "recall_at_3": _ratio(sum(bool(record.get("recall_at_3")) for record in evaluable), len(evaluable)),
        "pre_rerank_top1_hit_rate": _ratio(
            sum(bool(record.get("pre_rerank_top1_hit")) for record in evaluable), len(evaluable)
        ),
        "rerank_top1_hit_rate": _ratio(
            sum(bool(record.get("rerank_top1_hit")) for record in evaluable), len(evaluable)
        ),
        "rerank_top1_gain_rate": _ratio(
            sum(bool(record.get("rerank_top1_gain")) for record in evaluable), len(evaluable)
        ),
        "evidence_coverage": _ratio(
            sum(bool(record.get("evidence_covered")) for record in evaluable), len(evaluable)
        ),
        "wrong_top1_product_rate": _ratio(
            sum(bool(record.get("wrong_top1_product")) for record in product_records), len(product_records)
        ),
        "trace_present_rate": _ratio(len(trace_present), len(records)),
        "trace_terminal_rate": _ratio(len(terminals), len(records)),
        "candidate_trace_complete_rate": _ratio(
            sum(_trace_is_complete(trace) for trace in trace_present), len(records)
        ),
        "actual_backend_counts": dict(sorted(backend_counts.items())),
        "fallback_reason_counts": dict(sorted(fallback_counts.items())),
        "rewrite_gold_entry_rate": _ratio(
            sum(_rewrite_has_expected_doc(record) for record in rewrite_evaluable), len(rewrite_evaluable)
        ),
        "rerank_conditional_gain_rate": _ratio(
            sum(bool(record.get("rerank_top1_hit")) for record in rerank_evaluable), len(rerank_evaluable)
        ),
    }


def _synthesis_input(raw: dict[str, Any]) -> AnswerSynthesisInput:
    return AnswerSynthesisInput(
        user_message=str(raw["user_message"]),
        route=str(raw["route"]),
        action=str(raw["action"]),
        risk_flags=[str(item) for item in raw.get("risk_flags") or []],
        slots=_mapping(raw.get("slots")),
        tool_results=[ToolResult.model_validate(item) for item in raw.get("tool_results") or []],
        evidence=[Evidence.model_validate(item) for item in raw.get("evidence") or []],
        memory_items=[_mapping(item) for item in raw.get("memory_items") or []],
        domain_sop=str(raw.get("domain_sop") or ""),
        locale=str(raw.get("locale") or "zh"),
        domain_contract=_mapping(raw.get("domain_contract")),
        catalog_resolution=_mapping(raw.get("catalog_resolution")),
        product_reference_contract=_mapping(raw.get("product_reference_contract")),
    )


def _judge_synthesis_case(
    judge: JudgeAdapter | None,
    case: dict[str, Any],
    output,
    synthesis_input: AnswerSynthesisInput,
) -> dict[str, Any] | None:
    if judge is None:
        return None
    expected = _mapping(case.get("judge_expected"))
    benchmark_case = BenchmarkCase(
        case_id=_case_id(case),
        turns=[{"role": "user", "content": synthesis_input.user_message}],
        expected=expected,
    )
    score = judge.score_workflow_response(
        benchmark_case,
        {
            "answer": output.answer,
            "route": synthesis_input.route,
            "handoff_required": output.handoff_required,
            "tool_results": [item.model_dump() for item in synthesis_input.tool_results],
            "retrieved_docs": [_evidence_as_judge_doc(item) for item in synthesis_input.evidence],
            "metadata": {"slots": synthesis_input.slots},
        },
    )
    return score.to_dict()


def _failure_fields(exc: Exception, *, unavailable: bool = True) -> dict[str, Any]:
    error_code = str(exc) or exc.__class__.__name__
    is_unavailable = unavailable and isinstance(exc, (LLMServiceUnavailable, LLMClientError))
    return {
        "status": "service_unavailable" if is_unavailable else "error",
        "error_code": error_code,
        "error_type": exc.__class__.__name__,
    }


def _case_message(case: dict[str, Any]) -> str:
    message = case.get("message")
    if isinstance(message, str) and message.strip():
        return message
    turns = case.get("turns")
    if isinstance(turns, list) and turns and isinstance(turns[-1], dict):
        return str(turns[-1].get("content") or "")
    raise ValueError(f"router case {_case_id(case)} missing message")


def _case_id(case: dict[str, Any]) -> str:
    value = str(case.get("case_id") or "").strip()
    if not value:
        raise ValueError("component case missing case_id")
    return value


def _read_cases(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _mapping_or_none(value: Any) -> dict[str, Any] | None:
    return _mapping(value) if isinstance(value, dict) else None


def _populated_slots(slots: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in slots.items()
        if value is not None and (not isinstance(value, str) or value.strip())
    }


def _string_set(value: Any) -> set[str]:
    return {str(item) for item in value or [] if str(item)}


def _product_id(doc: dict[str, Any]) -> str | None:
    metadata = _mapping(doc.get("metadata"))
    value = metadata.get("product_id") or doc.get("product_id")
    return str(value) if value else None


def _retrieval_trace_payload(retrieval: KnowledgeBase) -> dict[str, Any] | None:
    trace = getattr(retrieval, "last_trace", None)
    if trace is None or not hasattr(trace, "to_dict"):
        return None
    payload = trace.to_dict()
    return payload if isinstance(payload, dict) else None


def _trace_is_complete(trace: dict[str, Any]) -> bool:
    terminal = trace.get("terminal")
    channels = trace.get("channels")
    merge = trace.get("merge")
    rerank = trace.get("rerank")
    return bool(
        isinstance(terminal, dict)
        and isinstance(channels, list)
        and bool(channels)
        and all(isinstance(item, dict) and isinstance(item.get("candidates"), list) for item in channels)
        and isinstance(merge, dict)
        and isinstance(merge.get("candidate_doc_ids"), list)
        and isinstance(rerank, dict)
        and isinstance(rerank.get("enabled"), bool)
        and isinstance(rerank.get("input_doc_ids"), list)
        and isinstance(rerank.get("output_doc_ids"), list)
    )


def _rewritten_channels(trace: Any) -> list[dict[str, Any]]:
    if not isinstance(trace, dict):
        return []
    channels = trace.get("channels")
    if not isinstance(channels, list):
        return []
    return [
        item
        for item in channels
        if isinstance(item, dict) and str(item.get("channel") or "").startswith("rewrite:")
    ]


def _rewrite_has_expected_doc(record: dict[str, Any]) -> bool:
    expected_doc_ids = _string_set(record.get("expected_doc_ids"))
    return any(
        str(candidate.get("doc_id") or "") in expected_doc_ids
        for channel in _rewritten_channels(record.get("retrieval_trace"))
        for candidate in channel.get("candidates", [])
        if isinstance(candidate, dict)
    )


def _rerank_input_ids(trace: Any) -> list[str]:
    if not isinstance(trace, dict) or not isinstance(trace.get("rerank"), dict):
        return []
    values = trace["rerank"].get("input_doc_ids")
    return [str(item) for item in values] if isinstance(values, list) else []


def _evidence_as_judge_doc(evidence: Evidence) -> dict[str, Any]:
    return {
        "doc_id": evidence.source_id,
        "doc_type": evidence.claim_type,
        "metadata": dict(evidence.value),
        "source": "fixed_evidence",
    }


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return round(float(numerator) / float(denominator), 4) if denominator else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None
    return round(2 * precision * recall / (precision + recall), 4)


def _average(scores: list[dict[str, Any]], field: str) -> float | None:
    if not scores:
        return None
    return round(sum(float(score[field]) for score in scores) / len(scores), 4)


def _configure_official_backend() -> None:
    from scripts.run_official_v20_smoke import _configure_official_backend as configure

    configure()


def _build_runtime(backend: str, with_judge: bool):
    if backend == "official":
        _configure_official_backend()
    settings = load_settings(backend=backend)
    llm = make_llm_client(settings) if backend == "official" else FakeLLMClient()
    judge = JudgeAdapter(make_llm_client(settings, use_judge=True), timeout_s=settings.llm_timeout_s) if with_judge else None
    retrieval = KnowledgeBase(
        use_chroma=False,
        configured_backend="jsonl",
    ).for_request(
        llm,
        timeout_s=settings.llm_timeout_s,
        rewrite_enabled=True,
        rerank_enabled=True,
    )
    tools = MCPToolManager.with_default_tools(
        repository=make_commerce_repository(settings),
        catalog_repository=make_catalog_repository(settings),
    )
    catalog_repository = make_catalog_repository(settings)
    if catalog_repository is not None:
        semantic_index = None
        if settings.product_family_semantic_enabled:
            semantic_index = ProductFamilySemanticIndex(
                chroma_path=settings.chroma_path,
                embedder=LocalBGEEmbedder(settings.product_family_embedding_model),
                model_id=settings.product_family_embedding_model_id,
                expected_documents=family_documents_from_repository(catalog_repository),
            )
        family_retriever = ProductFamilyRetriever.from_runtime(
            catalog_repository=catalog_repository,
            lexical_retrieval=retrieval,
            semantic_index=semantic_index,
            max_channel_candidates=settings.product_family_max_candidates,
        )
        tools.product_family_retriever = family_retriever
    return llm, judge, retrieval, tools, settings.llm_timeout_s


def main() -> int:
    parser = argparse.ArgumentParser(description="Run isolated workflow component benchmarks.")
    parser.add_argument("--suite", choices=[*COMPONENT_SUITES, "all"], default="all")
    parser.add_argument("--backend", choices=["fake", "official"], default="fake")
    parser.add_argument("--with-judge", action="store_true")
    parser.add_argument("--cases-root", type=Path, default=DEFAULT_CASE_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    llm, judge, retrieval, tools, timeout_s = _build_runtime(args.backend, args.with_judge)
    report = run_component_benchmark(
        args.suite,
        llm=llm,
        case_root=args.cases_root,
        retrieval=retrieval,
        tool_manager=tools,
        judge=judge,
        timeout_s=timeout_s,
    )
    report.update({"backend": args.backend, "with_judge": args.with_judge})
    write_component_reports(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
