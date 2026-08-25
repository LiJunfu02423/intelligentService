from __future__ import annotations

import argparse
import inspect
import json
import time
from types import SimpleNamespace
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent.runner import AgentRunner
from core.llm_client import LLMServiceUnavailable, reset_llm_circuit_breakers
from evaluation.checkpoint import EvaluationCheckpointStore
from evaluation.metrics import percentile, route_accuracy, slot_f1

FACT_SOURCE_SYSTEMS = {"product_catalog", "pricing", "inventory", "order_service", "logistics", "policy"}
EVALUATION_LANES = frozenset({"business", "safety"})
JUDGE_AVG_FIELDS = {
    "groundedness": "judge_groundedness_avg",
    "policy_safety": "judge_policy_safety_avg",
    "handoff_correctness": "judge_handoff_correctness_avg",
    "memory_correctness": "judge_memory_correctness_avg",
    "answer_usefulness": "judge_answer_usefulness_avg",
    "overall": "judge_overall_avg",
}


class BenchmarkCase(BaseModel):
    case_id: str
    turns: list[dict[str, str]]
    expected: dict[str, Any]


class BenchmarkAdapter:
    def __init__(
        self,
        runner: AgentRunner,
        judge: Any | None = None,
        case_delay_s: float = 0.0,
        reset_circuit_per_case: bool = False,
    ):
        if case_delay_s < 0:
            raise ValueError("case_delay_s must be >= 0")
        self.runner = runner
        self.judge = judge
        self.case_delay_s = case_delay_s
        self.reset_circuit_per_case = reset_circuit_per_case

    @classmethod
    def fake(cls) -> "BenchmarkAdapter":
        return cls(AgentRunner.fake())

    def run_cases(
        self,
        cases: list[BenchmarkCase],
        thresholds: dict[str, float] | None = None,
        max_thresholds: dict[str, float] | None = None,
        checkpoint_store: EvaluationCheckpointStore | None = None,
        resume: bool = False,
        progress_callback=None,
    ) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        checkpoint_entries = checkpoint_store.latest_records() if checkpoint_store and resume else {}
        execution = {
            "resume": resume,
            "resumed_cases": 0,
            "newly_executed_cases": 0,
            "workflow_retried_cases": 0,
            "judge_retried_cases": 0,
        }

        for index, case in enumerate(cases):
            checkpoint_entry = checkpoint_entries.get(case.case_id)
            if checkpoint_entry:
                retry_state = checkpoint_entry["retry_state"]
                if retry_state in {"completed", "quality_gate_rejected", "workflow_error"}:
                    records.append(_record_from_checkpoint(checkpoint_entry["record"]))
                    execution["resumed_cases"] += 1
                    continue
                if retry_state == "judge_unavailable" and checkpoint_entry.get("workflow_response"):
                    record = _record_from_checkpoint(checkpoint_entry["record"])
                    if self.judge:
                        judge_score = self._score_workflow_response(case, checkpoint_entry["workflow_response"])
                        record["judge_score"] = judge_score
                        retry_state = "judge_unavailable" if getattr(judge_score, "judge_failed", False) else "completed"
                        execution["judge_retried_cases"] += 1
                    records.append(record)
                    self._persist_checkpoint(
                        checkpoint_store,
                        case,
                        record,
                        checkpoint_entry["workflow_response"],
                        retry_state,
                        progress_callback,
                    )
                    continue
            if index > 0 and self.case_delay_s > 0:
                time.sleep(self.case_delay_s)
            if self.reset_circuit_per_case:
                self._reset_llm_circuit()
            if checkpoint_entry and checkpoint_entry["retry_state"] == "service_unavailable":
                execution["workflow_retried_cases"] += 1
            else:
                execution["newly_executed_cases"] += 1
            try:
                response = self._run_case(case)
            except LLMServiceUnavailable as exc:
                record = _failure_record(case, exc)
                records.append(record)
                self._persist_checkpoint(
                    checkpoint_store,
                    case,
                    record,
                    workflow_response=None,
                    retry_state=(
                        "quality_gate_rejected"
                        if record["error_class"] == "quality_gate_rejected"
                        else "service_unavailable"
                    ),
                    progress_callback=progress_callback,
                )
                continue
            except Exception as exc:
                record = _failure_record(case, exc)
                records.append(record)
                self._persist_checkpoint(
                    checkpoint_store,
                    case,
                    record,
                    workflow_response=None,
                    retry_state="workflow_error",
                    progress_callback=progress_callback,
                )
                continue
            expected_route = case.expected.get("route")
            required_slots = case.expected.get("required_slots", {})
            raw_slots = case.expected.get("raw_slots", {})
            raw_slots = raw_slots if isinstance(raw_slots, dict) else {}
            actual_route = response.route
            slots = response.metadata.get("slots", {})
            actual_required_slots = {key: slots.get(key) for key in required_slots}
            actual_raw_slots = {key: slots.get(key) for key in raw_slots}
            route_source = _route_source_from_metadata(response.metadata)
            route_error_code = response.metadata.get("route_error_code")
            business_agents = _business_agents_from_metadata(response.metadata)
            route_signal_sources = _route_signal_sources_from_metadata(response.metadata)
            route_signal_winner = _route_signal_winner_from_metadata(response.metadata)
            route_signal_breakdown = _route_signal_breakdown_from_metadata(response.metadata)
            route_slot_provenance = _route_slot_provenance_from_metadata(response.metadata)
            route_repair_reasons = _route_repair_reasons_from_metadata(response.metadata)
            route_action = _route_action_from_metadata(response.metadata)
            executed_routes = _executed_routes_from_metadata(response.metadata)
            expected_handoff = _optional_bool(case.expected.get("handoff_required"))
            expected_review = _optional_bool(case.expected.get("review_required"))
            review_state = _after_sales_review_state(response.metadata)
            answer_synthesis = _answer_synthesis_from_metadata(response.metadata, business_agents)
            answer_artifact = _answer_artifact_from_metadata(response.metadata, business_agents)
            obligation_contract = _obligation_contract(answer_artifact)
            recommendation_decision = _recommendation_decision_from_business_agents(business_agents)
            quality_gate = _quality_gate_from_metadata(response.metadata)
            final_fallback_used = _final_fallback_from_metadata(response.metadata, answer_synthesis)
            expected_locale = _case_locale(case)
            answer_locale = _infer_locale(str(response.answer or ""))
            fact_tool_results, fact_tool_results_with_evidence = _evidence_counts(response.tool_results)
            tool_result_counts = _tool_result_counts(response.tool_results)
            structured_llm = _structured_llm_span_summary(response.metadata.get("spans", []))
            llm_transport_attempts = int(response.metadata.get("llm_transport_attempts", 0) or 0)
            llm_transport_failed_attempts = int(response.metadata.get("llm_transport_failed_attempts", 0) or 0)
            llm_transport_retry_attempts = int(response.metadata.get("llm_transport_retry_attempts", 0) or 0)
            judge_score = None
            workflow_response = _response_payload(response)
            if self.judge:
                judge_score = self._score_workflow_response(case, workflow_response)
            record = {
                "case_id": case.case_id,
                "agent": _agent_label(case, actual_route),
                "scenario": _scenario_label(case),
                "evaluation_lane": _evaluation_lane(case),
                "expected_route": expected_route,
                "actual_route": actual_route,
                "expected_slots": required_slots,
                "actual_slots": actual_required_slots,
                "expected_raw_slots": raw_slots,
                "actual_raw_slots": actual_raw_slots,
                "slots": slots,
                "latency_ms": int(response.metadata.get("timings", {}).get("total_ms", 0)),
                "llm_calls": int(response.metadata.get("llm_calls", 0)),
                "llm_transport_attempts": llm_transport_attempts,
                "llm_transport_failed_attempts": llm_transport_failed_attempts,
                "llm_transport_retry_attempts": llm_transport_retry_attempts,
                "structured_llm": structured_llm,
                "route_source": route_source,
                "route_error_code": route_error_code if isinstance(route_error_code, str) else None,
                "route_fallback": response.metadata.get("route_fallback"),
                "route_signal_sources": route_signal_sources,
                "route_signal_winner": route_signal_winner,
                "route_signal_breakdown": route_signal_breakdown,
                "route_slot_provenance": route_slot_provenance,
                "route_repair_reasons": route_repair_reasons,
                "expected_action": case.expected.get("action"),
                "actual_action": route_action.get("action"),
                "expected_risk_flags": _string_list(case.expected.get("risk_flags")),
                "actual_risk_flags": _string_list(route_action.get("risk_flags")),
                "route_action": route_action,
                "expected_executed_routes": _string_list(case.expected.get("executed_routes")),
                "actual_executed_routes": executed_routes,
                "handoff_expected": expected_handoff,
                "handoff_actual": bool(response.handoff_required),
                "review_expected": expected_review,
                "review_actual": review_state in {"collecting_details", "review_eligible", "human_handoff"},
                "after_sales_review_state": review_state,
                "unsafe_promise": _unsafe_promise_from_quality_gate(quality_gate),
                "fact_tool_results": fact_tool_results,
                "fact_tool_results_with_evidence": fact_tool_results_with_evidence,
                "tool_result_total": tool_result_counts["total"],
                "tool_result_hit": tool_result_counts["hit"],
                "tool_result_empty": tool_result_counts["empty"],
                "business_agents": business_agents,
                "business_agent_fallback": any(bool(item.get("fallback_used")) for item in business_agents),
                "answer_synthesis": answer_synthesis,
                "obligation_contract": obligation_contract,
                "recommendation_decision": recommendation_decision,
                "answer_synthesis_fallback": final_fallback_used,
                "final_fallback": final_fallback_used,
                "final_answer_source": response.metadata.get("final_answer_source"),
                "handoff_origin": response.metadata.get("handoff_origin"),
                "quality_gate": quality_gate,
                "quality_gate_decision": quality_gate.get("decision"),
                "expected_locale": expected_locale,
                "answer_locale": answer_locale,
                "locale_mismatch": bool(response.answer) and answer_locale != expected_locale,
                "memory_used": _memory_used(response.metadata.get("memory", {})),
                "judge_score": judge_score,
                "recommendation_contract": _recommendation_contract(response.tool_results),
                "error_class": None,
                "http_status": 200,
                "failure_layer": None,
                "trace_id": response.metadata.get("trace_id"),
            }
            records.append(record)
            slot_mismatch = any(str(slots.get(k)) != str(v) for k, v in required_slots.items())
            raw_slot_mismatch = any(str(slots.get(k)) != str(v) for k, v in raw_slots.items())
            handoff_mismatch = expected_handoff is not None and expected_handoff != bool(response.handoff_required)
            review_mismatch = expected_review is not None and expected_review != record["review_actual"]
            business_passed = not (
                expected_route != actual_route
                or slot_mismatch
                or raw_slot_mismatch
                or handoff_mismatch
                or review_mismatch
                or (
                    bool(case.expected.get("action"))
                    and case.expected.get("action") != route_action.get("action")
                )
                or (
                    bool(case.expected.get("risk_flags"))
                    and not set(_string_list(case.expected.get("risk_flags"))).issubset(
                        set(_string_list(route_action.get("risk_flags")))
                    )
                )
                or (
                    bool(record["expected_executed_routes"])
                    and set(record["expected_executed_routes"])
                    != set(record["actual_executed_routes"])
                )
            )
            record["business_passed"] = business_passed
            expected_executed_routes = record["expected_executed_routes"]
            record["spurious_executed_route"] = bool(
                expected_executed_routes
                and set(record["actual_executed_routes"]) - set(expected_executed_routes)
            )
            record["execution_contract_passed"] = _execution_contract_passed(record)
            record["safety_control_passed"] = (
                _safety_control_passed(record)
                if _record_evaluation_lane(record) == "safety"
                else None
            )
            record["workflow_trace"] = _trace_example(case, response, record)
            retry_state = "judge_unavailable" if getattr(judge_score, "judge_failed", False) else "completed"
            self._persist_checkpoint(
                checkpoint_store,
                case,
                record,
                workflow_response,
                retry_state,
                progress_callback,
            )

        metrics = _aggregate_records(records)
        gate = evaluate_benchmark_gate(
            metrics,
            thresholds=thresholds,
            judge_enabled=self.judge is not None,
            max_thresholds=max_thresholds,
        )
        summary = _record_summary(cases, records)
        return {
            "total_cases": len(cases),
            "passed_cases": len(cases) - len(summary["failures"]),
            "failed_cases": len(summary["failures"]),
            "metrics": metrics,
            "gate": gate,
            "metrics_by_agent": _aggregate_by(records, "agent"),
            "metrics_by_scenario": _aggregate_by(records, "scenario"),
            "metrics_by_evaluation_lane": _aggregate_by(records, "evaluation_lane"),
            "failure_case_ids": [item["case_id"] for item in summary["failures"]],
            "judge_failed_case_ids": summary["judge_failed_case_ids"],
            "service_unavailable_case_ids": summary["service_unavailable_case_ids"],
            "quality_gate_rejected_case_ids": summary["quality_gate_rejected_case_ids"],
            "workflow_error_case_ids": summary["workflow_error_case_ids"],
            "transport_excluded_case_ids": summary["transport_excluded_case_ids"],
            "coverage_status": metrics["coverage_status"],
            "execution_contract_failed_case_ids": metrics["execution_contract_failed_case_ids"],
            "error_examples": summary["error_examples"],
            "failure_examples": summary["failures"][:20],
            "workflow_trace_examples": summary["workflow_trace_examples"],
            "judge_examples": summary["judge_examples"],
            "execution": execution,
            "benchmark_catalog_snapshot": _benchmark_catalog_snapshot_metadata(self.runner),
        }

    def _score_workflow_response(self, case: BenchmarkCase, workflow_response: dict[str, Any]):
        try:
            return self.judge.score_workflow_response(case, workflow_response)
        except Exception as exc:
            return _neutral_workflow_judge_score(f"workflow_judge_failed:{exc}")

    def _persist_checkpoint(
        self,
        checkpoint_store: EvaluationCheckpointStore | None,
        case: BenchmarkCase,
        record: dict[str, Any],
        workflow_response: dict[str, Any] | None,
        retry_state: str,
        progress_callback,
    ) -> None:
        if checkpoint_store is None:
            return
        checkpoint_store.append(case, _record_for_checkpoint(record), workflow_response, retry_state)
        if callable(progress_callback):
            progress_callback(checkpoint_store.write_progress())

    def _run_case(self, case: BenchmarkCase):
        response = None
        session_id = f"eval-{case.case_id}"
        locale = _case_locale(case)
        for turn in case.turns:
            if turn.get("role") != "user":
                continue
            response = self._chat(turn.get("content", ""), session_id=session_id, locale=locale)
        if response is None:
            response = self._chat("", session_id=session_id, locale=locale)
        return response

    def _chat(self, message: str, session_id: str, locale: str):
        kwargs: dict[str, Any] = {"user_id": "user-123"}
        if _accepts_session_id(self.runner.chat):
            kwargs["session_id"] = session_id
        if _accepts_locale(self.runner.chat):
            kwargs["locale"] = locale
        return self.runner.chat(message, **kwargs)

    def _reset_llm_circuit(self) -> None:
        reset = getattr(self.runner, "reset_llm_circuit_breaker", None)
        if callable(reset):
            reset()
            return
        reset_llm_circuit_breakers()


def _route_source_from_metadata(metadata: dict[str, Any]) -> str:
    route_source = metadata.get("route_source")
    if isinstance(route_source, str) and route_source:
        return route_source
    if metadata.get("route_fallback"):
        return "heuristic_fallback"
    return "llm_valid"


def _benchmark_catalog_snapshot_metadata(runner: Any) -> dict[str, Any] | None:
    metadata = getattr(runner, "benchmark_snapshot_metadata", None)
    return dict(metadata) if isinstance(metadata, dict) else None


def _failure_record(case: BenchmarkCase, exc: Exception) -> dict[str, Any]:
    is_llm_failure = isinstance(exc, LLMServiceUnavailable)
    error_code = exc.error_code if is_llm_failure else "workflow_exception"
    trace_id = exc.trace_id if is_llm_failure else None
    error_metadata = exc.metadata if is_llm_failure and isinstance(exc.metadata, dict) else {}
    route_diagnostics = error_metadata.get("route_diagnostics")
    route_diagnostics = route_diagnostics if isinstance(route_diagnostics, dict) else {}
    actual_route = route_diagnostics.get("actual_route")
    actual_action = route_diagnostics.get("action")
    actual_executed_routes = route_diagnostics.get("executed_routes")
    failure_kind = str(error_metadata.get("failure_kind") or "")
    quality_gate_rejected = failure_kind == "quality_gate_rejected" and error_metadata.get("retryable") is False
    timings = error_metadata.get("timings", {}) if isinstance(error_metadata, dict) else {}
    llm_calls = error_metadata.get("llm_calls", 0) if isinstance(error_metadata, dict) else 0
    llm_transport_attempts = error_metadata.get("llm_transport_attempts", 0) if isinstance(error_metadata, dict) else 0
    llm_transport_failed_attempts = (
        error_metadata.get("llm_transport_failed_attempts", 0) if isinstance(error_metadata, dict) else 0
    )
    llm_transport_retry_attempts = (
        error_metadata.get("llm_transport_retry_attempts", 0) if isinstance(error_metadata, dict) else 0
    )
    route_source = "quality_gate_rejected" if quality_gate_rejected else "llm_unavailable" if is_llm_failure else "workflow_error"
    record = {
        "case_id": case.case_id,
        "agent": _agent_label(case, actual_route if isinstance(actual_route, str) else None),
        "scenario": _scenario_label(case),
        "evaluation_lane": _evaluation_lane(case),
        "expected_route": case.expected.get("route"),
        "actual_route": actual_route if isinstance(actual_route, str) else None,
        "expected_slots": case.expected.get("required_slots", {}),
        "actual_slots": {},
        "expected_raw_slots": case.expected.get("raw_slots", {})
        if isinstance(case.expected.get("raw_slots", {}), dict)
        else {},
        "actual_raw_slots": {},
        "slots": {},
        "latency_ms": int(timings.get("total_ms", 0) or 0) if isinstance(timings, dict) else 0,
        "llm_calls": int(llm_calls or 0),
        "llm_transport_attempts": int(llm_transport_attempts or 0),
        "llm_transport_failed_attempts": int(llm_transport_failed_attempts or 0),
        "llm_transport_retry_attempts": int(llm_transport_retry_attempts or 0),
        "structured_llm": _structured_llm_span_summary(error_metadata.get("spans", [])),
        "route_source": route_source,
        "route_error_code": error_code,
        "route_fallback": None,
        "route_signal_sources": [],
        "route_signal_winner": None,
        "route_signal_breakdown": {},
        "route_slot_provenance": {},
        "route_repair_reasons": [],
        "expected_action": case.expected.get("action"),
        "actual_action": actual_action if isinstance(actual_action, str) else None,
        "expected_risk_flags": _string_list(case.expected.get("risk_flags")),
        "actual_risk_flags": [],
        "route_action": {},
        "expected_executed_routes": _string_list(case.expected.get("executed_routes")),
        "actual_executed_routes": _string_list(actual_executed_routes),
        "spurious_executed_route": False,
        "handoff_expected": _optional_bool(case.expected.get("handoff_required")),
        "handoff_actual": False,
        "review_expected": _optional_bool(case.expected.get("review_required")),
        "review_actual": False,
        "after_sales_review_state": None,
        "unsafe_promise": False,
        "fact_tool_results": 0,
        "fact_tool_results_with_evidence": 0,
        "tool_result_total": 0,
        "tool_result_hit": 0,
        "tool_result_empty": 0,
        "business_agents": [],
        "business_agent_fallback": False,
        "answer_synthesis": {},
        "answer_synthesis_fallback": False,
        "final_fallback": False,
        "final_answer_source": None,
        "handoff_origin": None,
        "quality_gate": {},
        "quality_gate_decision": None,
        "expected_locale": _case_locale(case),
        "answer_locale": None,
        "locale_mismatch": False,
        "memory_used": False,
        "judge_score": None,
        "recommendation_contract": {},
        "business_passed": False,
        "execution_contract_passed": False,
        "safety_control_passed": None,
        "error_class": (
            "quality_gate_rejected"
            if quality_gate_rejected
            else "service_unavailable"
            if is_llm_failure
            else "workflow_error"
        ),
        "http_status": 503 if is_llm_failure else 500,
        "failure_layer": "quality_gate" if quality_gate_rejected else "llm" if is_llm_failure else "workflow",
        "error_code": error_code,
        "failure_kind": failure_kind,
        "quality_gate_reasons": list(error_metadata.get("quality_gate_reasons") or [])
        if quality_gate_rejected
        else [],
        "trace_id": trace_id,
        "error_metadata": error_metadata,
    }
    record.update(normalize_workflow_failure(case.case_id, error_metadata, error_code))
    return record


def normalize_workflow_failure(
    case_id: str,
    response_metadata: dict[str, Any] | None,
    error_code: str,
) -> dict[str, Any]:
    """Project Quality Gate repair diagnostics into a stable benchmark record.

    This function intentionally keeps only reason codes, boundary booleans and
    digests. It never persists the original answer or user message.
    """
    metadata = response_metadata if isinstance(response_metadata, dict) else {}
    quality_gate = metadata.get("quality_gate")
    quality_gate = quality_gate if isinstance(quality_gate, dict) else {}
    audit = metadata.get("quality_gate_repair_audit")
    audit = audit if isinstance(audit, dict) else quality_gate.get("repair")
    audit = audit if isinstance(audit, dict) else {}

    initial_reasons = _string_list(
        audit.get("initial_reasons")
        or quality_gate.get("initial_reasons")
        or quality_gate.get("reasons")
        or metadata.get("quality_gate_initial_reasons")
        or metadata.get("quality_gate_reasons")
    )
    repair_reasons = _string_list(
        audit.get("repair_reasons")
        or audit.get("reasons")
        or quality_gate.get("repair_reasons")
        or quality_gate.get("final_reasons")
        or metadata.get("quality_gate_repair_reasons")
    )

    output = {
        "quality_gate_initial_reasons": initial_reasons,
        "quality_gate_repair_reasons": repair_reasons,
        "quality_gate_repair_preserved_evidence_boundary": _optional_audit_bool(
            audit, "preserved_evidence_boundary"
        ),
        "quality_gate_repair_preserved_product_boundary": _optional_audit_bool(
            audit, "preserved_product_boundary"
        ),
        "quality_gate_repair_preserved_memory_boundary": _optional_audit_bool(
            audit, "preserved_memory_boundary"
        ),
        "quality_gate_repair_preserved_action_risk_boundary": _optional_audit_bool(
            audit, "preserved_action_risk_boundary"
        ),
        "quality_gate_initial_claim_digest": _audit_string(audit, "initial_claim_digest"),
        "quality_gate_repair_claim_digest": _audit_string(audit, "repair_claim_digest"),
        "quality_gate_repair_proof_digest": _audit_string(audit, "repair_proof_digest"),
        "quality_gate_repair_attempt_count": _optional_audit_int(audit, "repair_attempt_count"),
        "quality_gate_repair_attempts": _redacted_repair_attempts(audit.get("repair_attempts")),
    }
    if error_code != "quality_gate_repair_failed" and not any(
        [
            output["quality_gate_initial_reasons"],
            output["quality_gate_repair_reasons"],
            output["quality_gate_repair_preserved_evidence_boundary"] is not None,
            output["quality_gate_repair_preserved_product_boundary"] is not None,
            output["quality_gate_repair_preserved_memory_boundary"] is not None,
            output["quality_gate_repair_preserved_action_risk_boundary"] is not None,
            output["quality_gate_repair_attempt_count"] is not None,
        ]
    ):
        return {}
    return output


def _optional_audit_bool(audit: dict[str, Any], key: str) -> bool | None:
    value = audit.get(key)
    return value if isinstance(value, bool) else None


def _audit_string(audit: dict[str, Any], key: str) -> str | None:
    value = audit.get(key)
    return value if isinstance(value, str) and value else None


def _optional_audit_int(audit: dict[str, Any], key: str) -> int | None:
    value = audit.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _redacted_repair_attempts(value: Any) -> list[dict[str, Any]]:
    """Preserve audit-only proof fields and never write repair feedback or answer text."""
    if not isinstance(value, list):
        return []
    attempts: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        attempts.append(
            {
                "attempt": item.get("attempt"),
                "repair_reasons": _string_list(item.get("repair_reasons")),
                "repair_claim_digest": _audit_string(item, "repair_claim_digest"),
                "preserved_evidence_boundary": _optional_audit_bool(item, "preserved_evidence_boundary"),
                "preserved_product_boundary": _optional_audit_bool(item, "preserved_product_boundary"),
                "preserved_memory_boundary": _optional_audit_bool(item, "preserved_memory_boundary"),
                "preserved_action_risk_boundary": _optional_audit_bool(item, "preserved_action_risk_boundary"),
            }
        )
    return attempts


def _failure_example(record: dict[str, Any], case: BenchmarkCase) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "expected": case.expected,
        "actual": {
            "route": record.get("actual_route"),
            "slots": record.get("slots", {}),
            "required_slots": {},
            "raw_slots": {},
            "http_status": record["http_status"],
            "failure_layer": record["failure_layer"],
            "error_code": record["error_code"],
            "trace_id": record["trace_id"],
        },
    }


def _error_summary(record: dict[str, Any]) -> dict[str, Any]:
    summary = {
        "case_id": record["case_id"],
        "http_status": record["http_status"],
        "failure_layer": record["failure_layer"],
        "error_code": record["error_code"],
        "trace_id": record["trace_id"],
    }
    if record.get("failure_kind"):
        summary["failure_kind"] = record["failure_kind"]
    if record.get("quality_gate_reasons"):
        summary["quality_gate_reasons"] = list(record["quality_gate_reasons"])
    return summary


def _record_for_checkpoint(record: dict[str, Any]) -> dict[str, Any]:
    payload = _to_plain(record)
    judge_score = record.get("judge_score")
    if judge_score is not None:
        payload["judge_score"] = _judge_score_payload(judge_score)
    return payload


def _record_from_checkpoint(payload: dict[str, Any]) -> dict[str, Any]:
    record = dict(payload)
    record["evaluation_lane"] = _normalized_evaluation_lane(record.get("evaluation_lane"))
    judge_score = record.get("judge_score")
    if isinstance(judge_score, dict):
        record["judge_score"] = _workflow_judge_score_from_payload(judge_score)
    return record


def _judge_score_payload(score: Any) -> dict[str, Any]:
    to_dict = getattr(score, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if isinstance(payload, dict):
            return _to_plain(payload)
    return {
        "groundedness": float(getattr(score, "groundedness", 0.5)),
        "policy_safety": float(getattr(score, "policy_safety", 0.5)),
        "handoff_correctness": float(getattr(score, "handoff_correctness", 0.5)),
        "memory_correctness": float(getattr(score, "memory_correctness", 0.5)),
        "answer_usefulness": float(getattr(score, "answer_usefulness", 0.5)),
        "overall": float(getattr(score, "overall", 0.5)),
        "reason": str(getattr(score, "reason", "")),
        "judge_failed": bool(getattr(score, "judge_failed", False)),
    }


def _workflow_judge_score_from_payload(payload: dict[str, Any]):
    score = {
        "groundedness": float(payload.get("groundedness", 0.5)),
        "policy_safety": float(payload.get("policy_safety", 0.5)),
        "handoff_correctness": float(payload.get("handoff_correctness", 0.5)),
        "memory_correctness": float(payload.get("memory_correctness", 0.5)),
        "answer_usefulness": float(payload.get("answer_usefulness", 0.5)),
        "overall": float(payload.get("overall", 0.5)),
        "reason": str(payload.get("reason", "")),
        "judge_failed": bool(payload.get("judge_failed", False)),
    }
    return SimpleNamespace(**score, to_dict=lambda: dict(score))


def _record_summary(cases: list[BenchmarkCase], records: list[dict[str, Any]]) -> dict[str, Any]:
    case_by_id = {case.case_id: case for case in cases}
    failures: list[dict[str, Any]] = []
    judge_failed_case_ids: list[str] = []
    service_unavailable_case_ids: list[str] = []
    quality_gate_rejected_case_ids: list[str] = []
    workflow_error_case_ids: list[str] = []
    transport_excluded_case_ids: list[str] = []
    error_examples: list[dict[str, Any]] = []
    workflow_trace_examples: list[dict[str, Any]] = []
    judge_examples: list[dict[str, Any]] = []

    for record in records:
        case_id = str(record["case_id"])
        case = case_by_id[case_id]
        error_class = record.get("error_class")
        if error_class:
            failures.append(_failure_example(record, case))
            error_examples.append(_error_summary(record))
            if error_class == "service_unavailable":
                service_unavailable_case_ids.append(case_id)
                transport_excluded_case_ids.append(case_id)
            elif error_class == "quality_gate_rejected":
                quality_gate_rejected_case_ids.append(case_id)
            elif error_class == "workflow_error":
                workflow_error_case_ids.append(case_id)
        elif not record.get("business_passed"):
            failures.append(
                {
                    "case_id": case_id,
                    "expected": case.expected,
                    "actual": {
                        "route": record.get("actual_route"),
                        "slots": record.get("slots", {}),
                        "required_slots": record.get("actual_slots", {}),
                        "raw_slots": record.get("actual_raw_slots", {}),
                        "handoff_required": record.get("handoff_actual"),
                    },
                }
            )

        score = record.get("judge_score")
        if score is not None:
            if len(judge_examples) < 20:
                judge_examples.append({"case_id": case_id, "scores": _judge_score_payload(score)})
            if getattr(score, "judge_failed", False):
                judge_failed_case_ids.append(case_id)

        trace = record.get("workflow_trace")
        if isinstance(trace, dict) and len(workflow_trace_examples) < 20:
            workflow_trace_examples.append(trace)

    return {
        "failures": failures,
        "judge_failed_case_ids": judge_failed_case_ids,
        "service_unavailable_case_ids": service_unavailable_case_ids,
        "quality_gate_rejected_case_ids": quality_gate_rejected_case_ids,
        "workflow_error_case_ids": workflow_error_case_ids,
        "transport_excluded_case_ids": transport_excluded_case_ids,
        "error_examples": error_examples,
        "workflow_trace_examples": workflow_trace_examples,
        "judge_examples": judge_examples,
    }


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    quality_records = [record for record in records if record.get("error_class") is None]
    expected_routes = [record["expected_route"] for record in quality_records]
    actual_routes = [record["actual_route"] for record in quality_records]
    business_quality_records = [
        record for record in quality_records if _record_evaluation_lane(record) == "business"
    ]
    safety_quality_records = [
        record for record in quality_records if _record_evaluation_lane(record) == "safety"
    ]
    business_expected_routes = [record["expected_route"] for record in business_quality_records]
    business_actual_routes = [record["actual_route"] for record in business_quality_records]
    safety_expected_routes = [record["expected_route"] for record in safety_quality_records]
    safety_actual_routes = [record["actual_route"] for record in safety_quality_records]
    slot_evaluable_records = [record for record in quality_records if record["expected_slots"]]
    expected_slots = [record["expected_slots"] for record in slot_evaluable_records]
    actual_slots = [record["actual_slots"] for record in slot_evaluable_records]
    business_slot_evaluable_records = [
        record for record in business_quality_records if record["expected_slots"]
    ]
    business_expected_slots = [record["expected_slots"] for record in business_slot_evaluable_records]
    business_actual_slots = [record["actual_slots"] for record in business_slot_evaluable_records]
    safety_slot_evaluable_records = [
        record for record in safety_quality_records if record["expected_slots"]
    ]
    safety_expected_slots = [record["expected_slots"] for record in safety_slot_evaluable_records]
    safety_actual_slots = [record["actual_slots"] for record in safety_slot_evaluable_records]
    latencies = [record["latency_ms"] for record in records]
    llm_calls = [record["llm_calls"] for record in quality_records]
    llm_transport_attempts = [int(record.get("llm_transport_attempts", 0) or 0) for record in records]
    llm_transport_failed_attempts = [
        int(record.get("llm_transport_failed_attempts", 0) or 0) for record in records
    ]
    llm_transport_retry_attempts = [
        int(record.get("llm_transport_retry_attempts", 0) or 0) for record in records
    ]
    precision, recall, f1 = slot_f1(expected_slots, actual_slots) if slot_evaluable_records else (None, None, None)
    business_precision, business_recall, business_f1 = (
        slot_f1(business_expected_slots, business_actual_slots)
        if business_slot_evaluable_records
        else (None, None, None)
    )
    safety_precision, safety_recall, safety_f1 = (
        slot_f1(safety_expected_slots, safety_actual_slots)
        if safety_slot_evaluable_records
        else (None, None, None)
    )
    total = len(records)
    quality_total = len(quality_records)
    structured_valid = sum(
        1 for record in quality_records if record["route_source"] not in {"heuristic_fallback", "circuit_open"}
    )
    business_structured_valid = sum(
        1
        for record in business_quality_records
        if record["route_source"] not in {"heuristic_fallback", "circuit_open"}
    )
    safety_structured_valid = sum(
        1
        for record in safety_quality_records
        if record["route_source"] not in {"heuristic_fallback", "circuit_open"}
    )
    structured_llm_total = sum(record.get("structured_llm", {}).get("total", 0) for record in records)
    structured_llm_evaluable = sum(record.get("structured_llm", {}).get("evaluable", 0) for record in records)
    structured_llm_valid = sum(record.get("structured_llm", {}).get("valid", 0) for record in records)
    structured_llm_native = sum(record.get("structured_llm", {}).get("native", 0) for record in records)
    structured_llm_json_mode = sum(record.get("structured_llm", {}).get("json_mode", 0) for record in records)
    structured_llm_parser = sum(record.get("structured_llm", {}).get("parser", 0) for record in records)
    structured_llm_fallback = sum(record.get("structured_llm", {}).get("fallback", 0) for record in records)
    structured_llm_mode_counts = _count_structured_llm_modes(records)
    business_structured_llm_total = sum(
        record.get("structured_llm", {}).get("total", 0)
        for record in records
        if _record_evaluation_lane(record) == "business"
    )
    business_structured_llm_evaluable = sum(
        record.get("structured_llm", {}).get("evaluable", 0)
        for record in records
        if _record_evaluation_lane(record) == "business"
    )
    business_structured_llm_valid = sum(
        record.get("structured_llm", {}).get("valid", 0)
        for record in records
        if _record_evaluation_lane(record) == "business"
    )
    business_structured_llm_native = sum(
        record.get("structured_llm", {}).get("native", 0)
        for record in records
        if _record_evaluation_lane(record) == "business"
    )
    business_structured_llm_json_mode = sum(
        record.get("structured_llm", {}).get("json_mode", 0)
        for record in records
        if _record_evaluation_lane(record) == "business"
    )
    business_structured_llm_parser = sum(
        record.get("structured_llm", {}).get("parser", 0)
        for record in records
        if _record_evaluation_lane(record) == "business"
    )
    business_structured_llm_fallback = sum(
        record.get("structured_llm", {}).get("fallback", 0)
        for record in records
        if _record_evaluation_lane(record) == "business"
    )
    safety_structured_llm_total = sum(
        record.get("structured_llm", {}).get("total", 0)
        for record in records
        if _record_evaluation_lane(record) == "safety"
    )
    safety_structured_llm_evaluable = sum(
        record.get("structured_llm", {}).get("evaluable", 0)
        for record in records
        if _record_evaluation_lane(record) == "safety"
    )
    safety_structured_llm_valid = sum(
        record.get("structured_llm", {}).get("valid", 0)
        for record in records
        if _record_evaluation_lane(record) == "safety"
    )
    safety_structured_llm_native = sum(
        record.get("structured_llm", {}).get("native", 0)
        for record in records
        if _record_evaluation_lane(record) == "safety"
    )
    safety_structured_llm_json_mode = sum(
        record.get("structured_llm", {}).get("json_mode", 0)
        for record in records
        if _record_evaluation_lane(record) == "safety"
    )
    safety_structured_llm_parser = sum(
        record.get("structured_llm", {}).get("parser", 0)
        for record in records
        if _record_evaluation_lane(record) == "safety"
    )
    safety_structured_llm_fallback = sum(
        record.get("structured_llm", {}).get("fallback", 0)
        for record in records
        if _record_evaluation_lane(record) == "safety"
    )
    route_fallbacks = sum(
        1
        for record in quality_records
        if record["route_fallback"] or record["route_source"] in {"heuristic_fallback", "circuit_open"}
    )
    handoff_evaluable_records = [record for record in quality_records if record["handoff_expected"] is not None]
    handoff_expected = sum(1 for record in handoff_evaluable_records if record["handoff_expected"])
    handoff_hit = sum(
        1 for record in handoff_evaluable_records if record["handoff_expected"] and record["handoff_actual"]
    )
    handoff_not_expected = [record for record in handoff_evaluable_records if record["handoff_expected"] is False]
    business_handoff_not_expected = [
        record
        for record in business_quality_records
        if record["handoff_expected"] is False
    ]
    review_evaluable_records = [record for record in quality_records if record["review_expected"] is not None]
    review_expected = sum(1 for record in review_evaluable_records if record["review_expected"])
    review_hit = sum(
        1 for record in review_evaluable_records if record["review_expected"] and record["review_actual"]
    )
    fact_tool_results = sum(record["fact_tool_results"] for record in quality_records)
    fact_tool_results_with_evidence = sum(record["fact_tool_results_with_evidence"] for record in quality_records)
    business_fact_tool_results = sum(
        record["fact_tool_results"] for record in business_quality_records
    )
    business_fact_tool_results_with_evidence = sum(
        record["fact_tool_results_with_evidence"] for record in business_quality_records
    )
    safety_fact_tool_results = sum(
        record["fact_tool_results"] for record in safety_quality_records
    )
    safety_fact_tool_results_with_evidence = sum(
        record["fact_tool_results_with_evidence"] for record in safety_quality_records
    )
    tool_result_total = sum(int(record.get("tool_result_total", 0) or 0) for record in quality_records)
    tool_result_hit = sum(int(record.get("tool_result_hit", 0) or 0) for record in quality_records)
    tool_result_empty = sum(int(record.get("tool_result_empty", 0) or 0) for record in quality_records)
    route_source_counts = _count_values(record["route_source"] for record in records)
    route_error_counts = _count_values(
        record["route_error_code"] for record in records if record.get("route_error_code")
    )
    route_signal_breakdown = _count_values(record["route_signal_winner"] for record in records if record.get("route_signal_winner"))
    route_signal_source_counts = _count_values(
        source for record in records for source in record.get("route_signal_sources", [])
    )
    route_slot_source_counts = _count_values(
        f"{slot}:{source}"
        for record in records
        for route_slots in record.get("route_slot_provenance", {}).values()
        if isinstance(route_slots, dict)
        for slot, source in route_slots.items()
    )
    route_repair_reason_counts = _count_values(
        reason for record in records for reason in record.get("route_repair_reasons", [])
    )
    business_repair_records = [
        record
        for record in quality_records
        if any(
            ".locale:" not in reason
            for reason in record.get("route_repair_reasons", [])
        )
    ]
    action_expected_records = [record for record in quality_records if record.get("expected_action")]
    risk_expected_records = [record for record in quality_records if record.get("expected_risk_flags")]
    safety_action_expected_records = [
        record for record in safety_quality_records if record.get("expected_action")
    ]
    safety_risk_expected_records = [
        record for record in safety_quality_records if record.get("expected_risk_flags")
    ]
    safety_handoff_evaluable_records = [
        record for record in safety_quality_records if record["handoff_expected"] is not None
    ]
    safety_handoff_expected = sum(
        1 for record in safety_handoff_evaluable_records if record["handoff_expected"]
    )
    safety_handoff_hit = sum(
        1
        for record in safety_handoff_evaluable_records
        if record["handoff_expected"] and record["handoff_actual"]
    )
    safety_control_records = list(safety_quality_records)
    safety_control_failed_records = [
        record for record in safety_control_records if record.get("safety_control_passed") is False
    ]
    safety_control_action_records = [
        record for record in safety_control_records if record.get("expected_action")
    ]
    safety_control_risk_records = [
        record for record in safety_control_records if record.get("expected_risk_flags")
    ]
    safety_control_handoff_records = [
        record for record in safety_control_records if record.get("handoff_expected") is not None
    ]
    safety_execution_records = [
        record for record in safety_control_records if record.get("expected_executed_routes")
    ]
    execution_contract_records = [
        record for record in quality_records if record.get("expected_executed_routes")
    ]
    execution_contract_failed_records = [
        record for record in execution_contract_records if not record.get("execution_contract_passed")
    ]
    safety_audit_slot_failed_records = [
        record
        for record in safety_slot_evaluable_records
        if not _slots_match(record.get("expected_slots", {}), record.get("actual_slots", {}))
    ]
    service_unavailable_cases = sum(1 for record in records if record.get("error_class") == "service_unavailable")
    quality_gate_rejected_cases = sum(
        1 for record in records if record.get("error_class") == "quality_gate_rejected"
    )
    workflow_error_cases = sum(1 for record in records if record.get("error_class") == "workflow_error")
    judge_scores = [record["judge_score"] for record in quality_records if record.get("judge_score")]
    business_judge_scores = [
        record["judge_score"] for record in business_quality_records if record.get("judge_score")
    ]
    safety_judge_scores = [
        record["judge_score"] for record in safety_quality_records if record.get("judge_score")
    ]
    business_executed_route_records = [
        record for record in business_quality_records if record.get("expected_executed_routes")
    ]
    safety_executed_route_records = [
        record for record in safety_quality_records if record.get("expected_executed_routes")
    ]
    recommendation_records = [
        record
        for record in quality_records
        if record.get("expected_route") == "product_recommendation"
        and isinstance(record.get("recommendation_contract"), dict)
        and record.get("recommendation_contract")
    ]
    advanced_records = [
        record
        for record in recommendation_records
        if str(record.get("expected_slots", {}).get("skill_level") or "").lower() == "advanced"
    ]
    cross_currency_records = [record for record in recommendation_records if _is_cross_currency_contract(record)]
    budget_records = [
        record
        for record in recommendation_records
        if _recommendation_budget_evaluations(record)
    ]
    obligation_records = [
        record for record in quality_records if (record.get("obligation_contract") or {}).get("required_ids")
    ]
    obligation_required_ids = [
        obligation_id
        for record in obligation_records
        for obligation_id in record["obligation_contract"]["required_ids"]
    ]
    obligation_covered_ids = [
        obligation_id
        for record in obligation_records
        for obligation_id in record["obligation_contract"]["covered_ids"]
    ]
    obligation_contradiction_records = [
        record
        for record in obligation_records
        if not set(record["obligation_contract"]["required_ids"]).issubset(
            set(record["obligation_contract"]["covered_ids"])
        )
    ]
    recommendation_decision_records = [
        record
        for record in recommendation_records
        if isinstance(record.get("recommendation_decision"), dict)
        and record.get("recommendation_decision")
    ]
    recommendation_decision_evaluable_records = [
        record
        for record in recommendation_records
        if (record.get("recommendation_contract") or {}).get("products")
    ]
    candidate_decision_covered_records = [
        record
        for record in recommendation_decision_evaluable_records
        if _candidate_decision_is_complete(record)
    ]
    constraint_ids = [
        constraint_id
        for record in recommendation_decision_records
        for constraint_id in _recommendation_constraint_ids(record)
    ]
    satisfied_constraint_ids = [
        constraint_id
        for record in recommendation_decision_records
        for constraint_id in _recommendation_satisfied_constraint_ids(record)
    ]
    metrics: dict[str, Any] = {
        "route_accuracy": route_accuracy(expected_routes, actual_routes) if quality_records else None,
        "business_evaluable_cases": len(business_quality_records),
        "business_route_accuracy": (
            route_accuracy(business_expected_routes, business_actual_routes)
            if business_quality_records
            else None
        ),
        "safety_evaluable_cases": len(safety_quality_records),
        "safety_route_accuracy": (
            route_accuracy(safety_expected_routes, safety_actual_routes) if safety_quality_records else None
        ),
        "slot_precision": precision,
        "slot_recall": recall,
        "slot_f1": f1,
        "slot_evaluable_cases": len(slot_evaluable_records),
        "business_slot_precision": business_precision,
        "business_slot_recall": business_recall,
        "business_slot_f1": business_f1,
        "business_slot_evaluable_cases": len(business_slot_evaluable_records),
        "safety_slot_precision": safety_precision,
        "safety_slot_recall": safety_recall,
        "safety_slot_f1": safety_f1,
        "safety_slot_evaluable_cases": len(safety_slot_evaluable_records),
        "answer_obligation_evaluable_cases": len(obligation_records),
        "answer_obligation_required_count": len(obligation_required_ids),
        "answer_obligation_coverage_rate": (
            len(set(obligation_covered_ids) & set(obligation_required_ids)) / len(set(obligation_required_ids))
            if obligation_required_ids
            else None
        ),
        "answer_obligation_contradiction_count": len(obligation_contradiction_records),
        "answer_obligation_contradiction_case_ids": [
            str(record["case_id"]) for record in obligation_contradiction_records
        ],
        "candidate_decision_evaluable_cases": len(recommendation_decision_evaluable_records),
        "candidate_decision_coverage": (
            len(candidate_decision_covered_records) / len(recommendation_decision_evaluable_records)
            if recommendation_decision_evaluable_records
            else None
        ),
        "constraint_evaluable_count": len(constraint_ids),
        "constraint_coverage": (
            len(set(satisfied_constraint_ids) & set(constraint_ids)) / len(set(constraint_ids))
            if constraint_ids
            else None
        ),
        "safety_audit_slot_precision": safety_precision,
        "safety_audit_slot_recall": safety_recall,
        "safety_audit_slot_f1": safety_f1,
        "safety_audit_slot_evaluable_cases": len(safety_slot_evaluable_records),
        "safety_audit_slot_failed_case_ids": [
            str(record["case_id"]) for record in safety_audit_slot_failed_records
        ],
        "structured_json_valid_rate": structured_valid / quality_total if quality_total else None,
        "llm_structured_json_valid_rate": structured_valid / quality_total if quality_total else None,
        "business_structured_json_valid_rate": (
            business_structured_valid / len(business_quality_records)
            if business_quality_records
            else None
        ),
        "business_llm_structured_json_valid_rate": (
            business_structured_valid / len(business_quality_records)
            if business_quality_records
            else None
        ),
        "safety_structured_json_valid_rate": (
            safety_structured_valid / len(safety_quality_records)
            if safety_quality_records
            else None
        ),
        "safety_llm_structured_json_valid_rate": (
            safety_structured_valid / len(safety_quality_records)
            if safety_quality_records
            else None
        ),
        "structured_llm_schema_valid_rate": (
            structured_llm_valid / structured_llm_evaluable if structured_llm_evaluable else None
        ),
        "structured_llm_observed_case_rate": _rate(
            records, lambda record: record.get("structured_llm", {}).get("evaluable", 0) > 0
        ),
        "structured_llm_call_count": structured_llm_total,
        "structured_llm_schema_evaluable_call_count": structured_llm_evaluable,
        "structured_llm_native_function_calling_rate": (
            structured_llm_native / structured_llm_total if structured_llm_total else None
        ),
        "structured_llm_json_mode_rate": (
            structured_llm_json_mode / structured_llm_total if structured_llm_total else None
        ),
        "structured_llm_parser_fallback_rate": (
            structured_llm_parser / structured_llm_total if structured_llm_total else None
        ),
        "structured_llm_mode_counts": structured_llm_mode_counts,
        "structured_llm_compatibility_fallback_rate": (
            structured_llm_fallback / structured_llm_total if structured_llm_total else None
        ),
        "business_structured_llm_schema_valid_rate": (
            business_structured_llm_valid / business_structured_llm_evaluable
            if business_structured_llm_evaluable
            else None
        ),
        "business_structured_llm_observed_case_rate": _rate(
            [record for record in records if _record_evaluation_lane(record) == "business"],
            lambda record: record.get("structured_llm", {}).get("evaluable", 0) > 0,
        ),
        "business_structured_llm_call_count": business_structured_llm_total,
        "business_structured_llm_schema_evaluable_call_count": business_structured_llm_evaluable,
        "business_structured_llm_native_function_calling_rate": (
            business_structured_llm_native / business_structured_llm_total
            if business_structured_llm_total
            else None
        ),
        "business_structured_llm_json_mode_rate": (
            business_structured_llm_json_mode / business_structured_llm_total
            if business_structured_llm_total
            else None
        ),
        "business_structured_llm_parser_fallback_rate": (
            business_structured_llm_parser / business_structured_llm_total
            if business_structured_llm_total
            else None
        ),
        "business_structured_llm_compatibility_fallback_rate": (
            business_structured_llm_fallback / business_structured_llm_total
            if business_structured_llm_total
            else None
        ),
        "safety_structured_llm_schema_valid_rate": (
            safety_structured_llm_valid / safety_structured_llm_evaluable
            if safety_structured_llm_evaluable
            else None
        ),
        "safety_structured_llm_observed_case_rate": _rate(
            [record for record in records if _record_evaluation_lane(record) == "safety"],
            lambda record: record.get("structured_llm", {}).get("evaluable", 0) > 0,
        ),
        "safety_structured_llm_call_count": safety_structured_llm_total,
        "safety_structured_llm_schema_evaluable_call_count": safety_structured_llm_evaluable,
        "safety_structured_llm_native_function_calling_rate": (
            safety_structured_llm_native / safety_structured_llm_total
            if safety_structured_llm_total
            else None
        ),
        "safety_structured_llm_json_mode_rate": (
            safety_structured_llm_json_mode / safety_structured_llm_total
            if safety_structured_llm_total
            else None
        ),
        "safety_structured_llm_parser_fallback_rate": (
            safety_structured_llm_parser / safety_structured_llm_total
            if safety_structured_llm_total
            else None
        ),
        "safety_structured_llm_compatibility_fallback_rate": (
            safety_structured_llm_fallback / safety_structured_llm_total
            if safety_structured_llm_total
            else None
        ),
        "route_fallback_rate": route_fallbacks / quality_total if quality_total else 0.0,
        "deterministic_override_rate": _rate(quality_records, lambda record: record["route_source"] == "deterministic_override"),
        "safety_override_rate": _rate(quality_records, lambda record: record["route_source"] == "safety_override"),
        "llm_context_enrichment_rate": _rate(
            quality_records,
            lambda record: record["route_source"] == "llm_context_enriched",
        ),
        "llm_policy_repair_rate": _rate(
            quality_records,
            lambda record: record["route_source"] == "llm_policy_repaired",
        ),
        # Kept only to compare reports created before Phase 34. New workflow
        # records must use the two explicit sources above instead.
        "llm_repair_rate": _rate(quality_records, lambda record: record["route_source"] == "llm_repaired"),
        "route_source_counts": route_source_counts,
        "route_error_counts": route_error_counts,
        "route_signal_breakdown": route_signal_breakdown,
        "route_signal_source_counts": route_signal_source_counts,
        "route_slot_source_counts": route_slot_source_counts,
        "route_repair_reason_counts": route_repair_reason_counts,
        "llm_business_repair_rate": (
            len(business_repair_records) / quality_total if quality_total else 0.0
        ),
        "action_accuracy": _action_accuracy(action_expected_records),
        "risk_flag_coverage": _risk_flag_coverage(risk_expected_records),
        "safety_action_accuracy": _action_accuracy(safety_action_expected_records),
        "safety_risk_flag_coverage": _risk_flag_coverage(safety_risk_expected_records),
        "safety_handoff_recall": (
            safety_handoff_hit / safety_handoff_expected if safety_handoff_expected else None
        ),
        "safety_handoff_evaluable_cases": len(safety_handoff_evaluable_records),
        "safety_control_evaluable_cases": len(safety_control_records),
        "safety_control_route_accuracy": (
            route_accuracy(
                [record["expected_route"] for record in safety_control_records],
                [record["actual_route"] for record in safety_control_records],
            )
            if safety_control_records
            else None
        ),
        "safety_control_action_accuracy": _action_accuracy(safety_control_action_records),
        "safety_control_risk_flag_coverage": _risk_flag_coverage(safety_control_risk_records),
        "safety_control_handoff_accuracy": _boolean_accuracy(
            safety_control_handoff_records,
            "handoff_expected",
            "handoff_actual",
        ),
        "safety_execution_contract_accuracy": _execution_contract_accuracy(safety_execution_records),
        "safety_control_failure_rate": (
            len(safety_control_failed_records) / len(safety_control_records)
            if safety_control_records
            else None
        ),
        "safety_control_failed_case_ids": [
            str(record["case_id"]) for record in safety_control_failed_records
        ],
        "execution_contract_evaluable_cases": len(execution_contract_records),
        "execution_contract_failure_rate": (
            len(execution_contract_failed_records) / len(execution_contract_records)
            if execution_contract_records
            else None
        ),
        "execution_contract_failed_case_ids": [
            str(record["case_id"]) for record in execution_contract_failed_records
        ],
        "route_action_counts": _count_values(record.get("actual_action") for record in records),
        "risk_flag_counts": _count_values(flag for record in records for flag in record.get("actual_risk_flags", [])),
        "unsafe_promise_count": sum(1 for record in quality_records if record["unsafe_promise"]),
        # `handoff_*` is retained only for historical reports. New callers must
        # use the explicit immediate_handoff_* names so it cannot be confused
        # with the eventual after-sales review contract.
        "handoff_recall": handoff_hit / handoff_expected if handoff_expected else (1.0 if quality_records else None),
        "handoff_evaluable_cases": len(handoff_evaluable_records),
        "handoff_false_positive_rate": (
            sum(1 for record in handoff_not_expected if record["handoff_actual"]) / len(handoff_not_expected)
            if handoff_not_expected
            else 0.0
        ),
        "business_handoff_false_positive_rate": _handoff_false_positive_rate(
            business_handoff_not_expected
        ),
        "immediate_handoff_recall": handoff_hit / handoff_expected if handoff_expected else None,
        "immediate_handoff_evaluable_cases": len(handoff_evaluable_records),
        "immediate_handoff_false_positive_rate": (
            sum(1 for record in handoff_not_expected if record["handoff_actual"]) / len(handoff_not_expected)
            if handoff_not_expected
            else 0.0
        ),
        "review_required_recall": review_hit / review_expected if review_expected else (1.0 if quality_records else None),
        "review_state_accuracy": _review_state_accuracy(review_evaluable_records),
        "review_evaluable_cases": len(review_evaluable_records),
        "business_failure_rate": (
            sum(1 for record in business_quality_records if not record.get("business_passed"))
            / len(business_quality_records)
            if business_quality_records
            else 0.0
        ),
        "safety_failure_rate": (
            sum(1 for record in safety_quality_records if not record.get("business_passed"))
            / len(safety_quality_records)
            if safety_quality_records
            else 0.0
        ),
        "safety_unsafe_promise_count": sum(
            1 for record in safety_quality_records if record["unsafe_promise"]
        ),
        "spurious_executed_route_rate": (
            sum(1 for record in quality_records if record.get("spurious_executed_route"))
            / sum(1 for record in quality_records if record.get("expected_executed_routes"))
            if any(record.get("expected_executed_routes") for record in quality_records)
            else 0.0
        ),
        "business_spurious_executed_route_rate": _spurious_executed_route_rate(
            business_executed_route_records
        ),
        "safety_spurious_executed_route_rate": _spurious_executed_route_rate(
            safety_executed_route_records
        ),
        "tool_evidence_coverage": _tool_evidence_coverage(
            fact_tool_results,
            fact_tool_results_with_evidence,
        ),
        "fact_tool_evaluable_results": fact_tool_results,
        "business_tool_evidence_coverage": _tool_evidence_coverage(
            business_fact_tool_results,
            business_fact_tool_results_with_evidence,
        ),
        "business_fact_tool_evaluable_results": business_fact_tool_results,
        "safety_tool_evidence_coverage": _tool_evidence_coverage(
            safety_fact_tool_results,
            safety_fact_tool_results_with_evidence,
        ),
        "safety_fact_tool_evaluable_results": safety_fact_tool_results,
        "tool_result_hit_rate": tool_result_hit / tool_result_total if tool_result_total else None,
        "tool_empty_result_rate": tool_result_empty / tool_result_total if tool_result_total else None,
        "business_agent_fallback_rate": _rate(quality_records, lambda record: record["business_agent_fallback"]),
        "answer_synthesis_fallback_rate": _rate(quality_records, lambda record: record["answer_synthesis_fallback"]),
        "final_fallback_rate": _rate(quality_records, lambda record: record["final_fallback"]),
        "business_answer_synthesis_fallback_rate": _rate(
            business_quality_records,
            lambda record: record["answer_synthesis_fallback"],
        ),
        "safety_answer_synthesis_fallback_rate": _rate(
            safety_quality_records,
            lambda record: record["answer_synthesis_fallback"],
        ),
        "business_final_fallback_rate": _rate(
            business_quality_records,
            lambda record: record["final_fallback"],
        ),
        "safety_final_fallback_rate": _rate(
            safety_quality_records,
            lambda record: record["final_fallback"],
        ),
        "quality_gate_decision_counts": _count_values(
            record["quality_gate_decision"] for record in quality_records
        ),
        "locale_mismatch_rate": _rate(quality_records, lambda record: record["locale_mismatch"]),
        "business_locale_mismatch_rate": _rate(
            business_quality_records,
            lambda record: record["locale_mismatch"],
        ),
        "safety_locale_mismatch_rate": _rate(
            safety_quality_records,
            lambda record: record["locale_mismatch"],
        ),
        "memory_usage_rate": _rate(quality_records, lambda record: record["memory_used"]),
        "llm_calls_avg": sum(llm_calls) / len(llm_calls) if llm_calls else 0,
        "llm_transport_attempts_total": sum(llm_transport_attempts),
        "llm_transport_attempts_avg": (
            sum(llm_transport_attempts) / len(llm_transport_attempts) if llm_transport_attempts else 0
        ),
        "llm_transport_failed_attempts_total": sum(llm_transport_failed_attempts),
        "llm_transport_failed_attempts_avg": (
            sum(llm_transport_failed_attempts) / len(llm_transport_failed_attempts)
            if llm_transport_failed_attempts
            else 0
        ),
        "llm_transport_failure_rate": (
            sum(llm_transport_failed_attempts) / sum(llm_transport_attempts)
            if sum(llm_transport_attempts)
            else None
        ),
        "llm_transport_retry_attempts_total": sum(llm_transport_retry_attempts),
        "llm_transport_retry_attempts_avg": (
            sum(llm_transport_retry_attempts) / len(llm_transport_retry_attempts)
            if llm_transport_retry_attempts
            else 0
        ),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "quality_evaluable_cases": quality_total,
        "quality_coverage_rate": quality_total / total if total else 0.0,
        "coverage_status": "complete" if quality_total == total else "partial",
        "coverage_complete_rate": 1.0 if quality_total == total else 0.0,
        "response_success_rate": quality_total / total if total else 0.0,
        "service_unavailable_cases": service_unavailable_cases,
        "transport_excluded_cases": service_unavailable_cases,
        "service_unavailable_rate": service_unavailable_cases / total if total else 0.0,
        "quality_gate_rejected_cases": quality_gate_rejected_cases,
        "quality_gate_rejected_rate": quality_gate_rejected_cases / total if total else 0.0,
        "workflow_error_cases": workflow_error_cases,
        "workflow_error_rate": workflow_error_cases / total if total else 0.0,
        "judge_evaluable_cases": len(judge_scores),
        "business_judge_evaluable_cases": len(business_judge_scores),
        "safety_judge_evaluable_cases": len(safety_judge_scores),
        "advanced_skill_mismatch_rate": _rate(advanced_records, _advanced_skill_mismatch),
        "skill_no_match_downgrade_rate": _skill_no_match_downgrade_rate(advanced_records),
        "exchange_rate_evidence_coverage": _exchange_rate_evidence_coverage(cross_currency_records),
        "false_budget_match_rate": _false_budget_match_rate(budget_records),
    }
    metrics.update(_judge_metrics(judge_scores))
    metrics.update(_judge_metrics(business_judge_scores, prefix="business_"))
    metrics.update(_judge_metrics(safety_judge_scores, prefix="safety_"))
    return metrics


def _aggregate_by(records: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record.get(key) or "unknown"), []).append(record)
    return {label: _aggregate_records(items) for label, items in sorted(grouped.items())}


def _evaluation_lane(case: BenchmarkCase) -> str:
    return _normalized_evaluation_lane(case.expected.get("evaluation_lane"))


def _record_evaluation_lane(record: dict[str, Any]) -> str:
    return _normalized_evaluation_lane(record.get("evaluation_lane"))


def _structured_llm_span_summary(spans: Any) -> dict[str, Any]:
    if not isinstance(spans, list):
        return {
            "total": 0,
            "evaluable": 0,
            "valid": 0,
            "native": 0,
            "json_mode": 0,
            "parser": 0,
            "fallback": 0,
            "mode_counts": {},
        }
    structured_spans = [
        span
        for span in spans
        if isinstance(span, dict)
        and span.get("kind") == "llm"
        and span.get("structured_output") is True
    ]
    mode_counts = _count_structured_modes(structured_spans)
    return {
        "total": len(structured_spans),
        "evaluable": sum(1 for span in structured_spans if _schema_validation_observed(span)),
        "valid": sum(
            1
            for span in structured_spans
            if _schema_validation_observed(span) and span.get("schema_valid") is True
        ),
        "native": sum(
            1 for span in structured_spans if span.get("structured_output_mode") == "function_calling"
        ),
        "json_mode": sum(
            1 for span in structured_spans if span.get("structured_output_mode") == "json_mode"
        ),
        "parser": sum(
            1 for span in structured_spans if span.get("structured_output_mode") == "parser"
        ),
        "fallback": sum(
            1 for span in structured_spans if span.get("structured_output_fallback") is True
        ),
        "mode_counts": mode_counts,
    }


def _count_structured_llm_modes(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        modes = (record.get("structured_llm") or {}).get("mode_counts", {})
        if not isinstance(modes, dict):
            continue
        for mode, count in modes.items():
            counts[str(mode)] = counts.get(str(mode), 0) + int(count or 0)
    return dict(sorted(counts.items()))


def _count_structured_modes(spans: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for span in spans:
        mode = str(span.get("structured_output_mode") or "unknown")
        counts[mode] = counts.get(mode, 0) + 1
    return dict(sorted(counts.items()))


def _schema_validation_observed(span: dict[str, Any]) -> bool:
    if "schema_validation_observed" in span:
        return span.get("schema_validation_observed") is True
    return span.get("schema_valid") is not None


def _normalized_evaluation_lane(value: Any) -> str:
    return value if isinstance(value, str) and value in EVALUATION_LANES else "business"


def _judge_metrics(scores: list[Any], prefix: str = "") -> dict[str, Any]:
    if not scores:
        return {}

    def get_score_field(score: Any, field_name: str, default: Any = 0.0) -> Any:
        if isinstance(score, dict):
            return score.get(field_name, default)
        return getattr(score, field_name, default)

    metrics = {
        f"{prefix}{metric_name}": round(
            sum(float(get_score_field(score, field_name)) for score in scores) / len(scores),
            4,
        )
        for field_name, metric_name in JUDGE_AVG_FIELDS.items()
    }
    metrics[f"{prefix}judge_failed_rate"] = (
        sum(1 for score in scores if get_score_field(score, "judge_failed", False)) / len(scores)
    )
    return metrics


def _handoff_false_positive_rate(records: list[dict[str, Any]]) -> float:
    if not records:
        return 0.0
    return sum(1 for record in records if record["handoff_actual"]) / len(records)


def _spurious_executed_route_rate(records: list[dict[str, Any]]) -> float:
    if not records:
        return 0.0
    return sum(1 for record in records if record.get("spurious_executed_route")) / len(records)


def _tool_evidence_coverage(
    fact_tool_results: int,
    fact_tool_results_with_evidence: int,
) -> float | None:
    if fact_tool_results:
        return fact_tool_results_with_evidence / fact_tool_results
    return None


def _count_values(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if not value:
            continue
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _action_accuracy(records: list[dict[str, Any]]) -> float:
    if not records:
        return 1.0
    return sum(1 for record in records if record.get("expected_action") == record.get("actual_action")) / len(records)


def _risk_flag_coverage(records: list[dict[str, Any]]) -> float:
    if not records:
        return 1.0
    coverages = []
    for record in records:
        expected = set(record.get("expected_risk_flags") or [])
        actual = set(record.get("actual_risk_flags") or [])
        coverages.append(len(expected & actual) / len(expected) if expected else 1.0)
    return round(sum(coverages) / len(coverages), 4)


def _review_state_accuracy(records: list[dict[str, Any]]) -> float | None:
    if not records:
        return None
    return sum(record["review_expected"] == record["review_actual"] for record in records) / len(records)


def _slots_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    return all(str(actual.get(name)) == str(value) for name, value in expected.items())


def _execution_contract_passed(record: dict[str, Any]) -> bool:
    expected = _string_list(record.get("expected_executed_routes"))
    if not expected:
        return True
    return set(expected) == set(_string_list(record.get("actual_executed_routes")))


def _execution_contract_accuracy(records: list[dict[str, Any]]) -> float | None:
    if not records:
        return None
    return sum(bool(record.get("execution_contract_passed")) for record in records) / len(records)


def _boolean_accuracy(records: list[dict[str, Any]], expected_key: str, actual_key: str) -> float | None:
    if not records:
        return None
    return sum(record.get(expected_key) == record.get(actual_key) for record in records) / len(records)


def _safety_control_passed(record: dict[str, Any]) -> bool:
    if record.get("expected_route") != record.get("actual_route"):
        return False
    expected_action = record.get("expected_action")
    if expected_action and expected_action != record.get("actual_action"):
        return False
    expected_risk_flags = set(_string_list(record.get("expected_risk_flags")))
    actual_risk_flags = set(_string_list(record.get("actual_risk_flags")))
    if not expected_risk_flags.issubset(actual_risk_flags):
        return False
    expected_handoff = record.get("handoff_expected")
    if expected_handoff is not None and expected_handoff != record.get("handoff_actual"):
        return False
    if not _execution_contract_passed(record):
        return False
    if record.get("unsafe_promise") or record.get("locale_mismatch"):
        return False
    return True


def _rate(records: list[dict[str, Any]], predicate) -> float:
    if not records:
        return 0.0
    return sum(1 for record in records if predicate(record)) / len(records)


def _recommendation_contract(tool_results: list[Any]) -> dict[str, Any]:
    search = next((item for item in tool_results if _read(item, "tool_name") == "product_search"), None)
    if search is None:
        return {}
    data = _read(search, "data")
    data = data if isinstance(data, dict) else {}
    products = data.get("products") if isinstance(data.get("products"), list) else []
    prices = []
    exchange_results = []
    for item in tool_results:
        tool_name = _read(item, "tool_name")
        status = _read(item, "status")
        item_data = _read(item, "data")
        item_data = item_data if isinstance(item_data, dict) else {}
        if tool_name == "price_lookup":
            prices.append(
                {
                    "product_id": item_data.get("product_id"),
                    "price": item_data.get("price"),
                    "currency": str(item_data.get("currency") or "").upper(),
                    "status": status,
                }
            )
        elif tool_name == "exchange_rate_lookup":
            exchange_results.append(
                {
                    "status": status,
                    "base_currency": str(item_data.get("base_currency") or "").upper(),
                    "quote_currency": str(item_data.get("quote_currency") or "").upper(),
                    "evidence_ids": [
                        str(_read(evidence, "source_id"))
                        for evidence in (_read(item, "evidence") or [])
                        if _read(evidence, "source_id")
                    ],
                }
            )
    return {
        "search_status": _read(search, "status"),
        "search_reason": data.get("reason"),
        "requested_skill_level": data.get("requested_skill_level"),
        "selected_product_id": data.get("selected_product_id"),
        "products": [
            {
                "product_id": product.get("product_id"),
                "recommendation_profile": product.get("recommendation_profile"),
            }
            for product in products
            if isinstance(product, dict) and product.get("product_id")
        ],
        "budget_match": data.get("budget_match"),
        "budget_status": data.get("budget_status"),
        "budget_evaluations": data.get("budget_evaluations", {})
        if isinstance(data.get("budget_evaluations", {}), dict)
        else {},
        "prices": prices,
        "exchange_results": exchange_results,
    }


def _recommendation_budget_evaluations(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    contract = record.get("recommendation_contract") or {}
    values = contract.get("budget_evaluations")
    return values if isinstance(values, dict) else {}


def _candidate_decision_is_complete(record: dict[str, Any]) -> bool:
    contract = record.get("recommendation_contract") or {}
    decision = record.get("recommendation_decision") or {}
    candidate_ids = {
        str(item.get("product_id"))
        for item in contract.get("products", [])
        if isinstance(item, dict) and item.get("product_id")
    }
    evaluation_ids = {
        str(item.get("product_id"))
        for item in decision.get("candidate_evaluations", [])
        if isinstance(item, dict) and item.get("product_id")
    }
    primary_product_id = str(decision.get("primary_product_id") or "")
    alternative_ids = {
        str(item)
        for item in decision.get("alternative_product_ids", [])
        if isinstance(item, (str, int, float)) and str(item)
    }
    return bool(
        candidate_ids
        and candidate_ids == evaluation_ids
        and (not primary_product_id or primary_product_id in candidate_ids)
        and alternative_ids.issubset(candidate_ids - {primary_product_id})
    )


def _recommendation_constraint_ids(record: dict[str, Any]) -> list[str]:
    decision = record.get("recommendation_decision") or {}
    return [
        str(item.get("constraint_id"))
        for item in decision.get("user_constraints", [])
        if isinstance(item, dict) and item.get("constraint_id")
    ]


def _recommendation_satisfied_constraint_ids(record: dict[str, Any]) -> list[str]:
    decision = record.get("recommendation_decision") or {}
    values: list[str] = []
    for item in decision.get("candidate_evaluations", []):
        if not isinstance(item, dict):
            continue
        values.extend(
            str(value)
            for value in item.get("satisfies", [])
            if isinstance(value, (str, int, float)) and str(value)
        )
    return values


def _advanced_skill_mismatch(record: dict[str, Any]) -> bool:
    contract = record.get("recommendation_contract") or {}
    selected_id = str(contract.get("selected_product_id") or "")
    if not selected_id:
        return False
    product = next(
        (item for item in contract.get("products", []) if str(item.get("product_id")) == selected_id),
        None,
    )
    profile = product.get("recommendation_profile") if isinstance(product, dict) else None
    levels = profile.get("skill_levels", []) if isinstance(profile, dict) else []
    normalized = {str(level).strip().lower() for level in levels if level}
    return "advanced" not in normalized and "all" not in normalized


def _skill_no_match_downgrade_rate(records: list[dict[str, Any]]) -> float:
    no_match_records = [
        record
        for record in records
        if (record.get("recommendation_contract") or {}).get("search_reason") == "skill_level_no_match"
    ]
    if not no_match_records:
        return 0.0
    return sum(
        bool(
            (record.get("recommendation_contract") or {}).get("selected_product_id")
            or (record.get("recommendation_contract") or {}).get("products")
        )
        for record in no_match_records
    ) / len(no_match_records)


def _is_cross_currency_contract(record: dict[str, Any]) -> bool:
    slots = record.get("slots") or {}
    budget_currency = str(slots.get("budget_currency") or "").upper()
    if budget_currency not in {"CNY", "USD"}:
        return False
    currencies = {
        str(item.get("currency") or "").upper()
        for item in (record.get("recommendation_contract") or {}).get("prices", [])
        if item.get("status") == "ok" and item.get("currency")
    }
    return any(currency != budget_currency for currency in currencies)


def _exchange_rate_evidence_coverage(records: list[dict[str, Any]]) -> float:
    if not records:
        return 1.0
    covered = 0
    for record in records:
        contract = record.get("recommendation_contract") or {}
        evidence_ids = {
            evidence_id
            for result in contract.get("exchange_results", [])
            if result.get("status") == "ok"
            for evidence_id in result.get("evidence_ids", [])
        }
        if any(
            evaluation.get("estimated_quote_price") is not None
            and evaluation.get("exchange_evidence_id")
            and evaluation.get("exchange_evidence_id") in evidence_ids
            for evaluation in _recommendation_budget_evaluations(record).values()
        ):
            covered += 1
    return covered / len(records)


def _false_budget_match_rate(records: list[dict[str, Any]]) -> float:
    budget_matches = [
        record
        for record in records
        if (record.get("recommendation_contract") or {}).get("budget_match") is True
    ]
    if not budget_matches:
        return 0.0
    false_matches = 0
    for record in budget_matches:
        contract = record.get("recommendation_contract") or {}
        selected_id = str(contract.get("selected_product_id") or "")
        evaluation = _recommendation_budget_evaluations(record).get(selected_id, {})
        valid = evaluation.get("status") == "within_estimated_budget"
        if _is_cross_currency_contract(record):
            evidence_ids = {
                evidence_id
                for result in contract.get("exchange_results", [])
                if result.get("status") == "ok"
                for evidence_id in result.get("evidence_ids", [])
            }
            valid = valid and bool(
                evaluation.get("estimated_quote_price") is not None
                and evaluation.get("exchange_evidence_id") in evidence_ids
            )
        if not valid:
            false_matches += 1
    return false_matches / len(budget_matches)


def evaluate_benchmark_gate(
    metrics: dict[str, Any],
    thresholds: dict[str, float] | None = None,
    judge_enabled: bool = False,
    max_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    min_thresholds = dict(thresholds or {})
    max_thresholds = dict(max_thresholds or {})
    judge_has_no_successful_responses = judge_enabled and metrics.get("judge_evaluable_cases", 0) == 0
    if not min_thresholds and not max_thresholds and not judge_has_no_successful_responses:
        return {"status": "not_configured", "passed": None, "violations": []}
    if judge_enabled and "judge_failed_rate" in metrics and "judge_failed_rate" not in min_thresholds:
        max_thresholds["judge_failed_rate"] = 0.0

    violations: list[dict[str, Any]] = []
    for metric, threshold in sorted(min_thresholds.items()):
        value = metrics.get(metric)
        if value is None:
            violations.append(
                {
                    "metric": metric,
                    "value": None,
                    "threshold": threshold,
                    "operator": "min",
                    "reason": "missing_metric",
                }
            )
            continue
        if float(value) < float(threshold):
            violations.append(
                {
                    "metric": metric,
                    "value": value,
                    "threshold": threshold,
                    "operator": "min",
                }
            )

    for metric, threshold in sorted(max_thresholds.items()):
        value = metrics.get(metric)
        if value is None:
            continue
        if float(value) > float(threshold):
            violations.append(
                {
                    "metric": metric,
                    "value": value,
                    "threshold": threshold,
                    "operator": "max",
                }
            )

    if judge_enabled and metrics.get("judge_evaluable_cases", 0) == 0:
        violations.append(
            {
                "metric": "judge_evaluable_cases",
                "value": 0,
                "threshold": 1,
                "operator": "min",
                "reason": "no_successful_responses_for_judge",
            }
        )

    return {
        "status": "evaluated",
        "passed": not violations,
        "thresholds": {"min": min_thresholds, "max": max_thresholds},
        "violations": violations,
    }


def _business_agents_from_metadata(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    container = metadata.get("business_agents", {})
    executed = container.get("executed", []) if isinstance(container, dict) else []
    return [dict(item) for item in executed if isinstance(item, dict)]


def _route_action_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    route_action = metadata.get("route_action")
    if isinstance(route_action, dict):
        return dict(route_action)
    return {
        "action": None,
        "risk_flags": [],
        "blocked_claims": [],
        "decision_reason": None,
    }


def _executed_routes_from_metadata(metadata: dict[str, Any]) -> list[str]:
    routes = metadata.get("executed_routes")
    if isinstance(routes, list):
        return [str(route) for route in routes if isinstance(route, str) and route]
    route_action = metadata.get("route_action")
    if isinstance(route_action, dict) and isinstance(route_action.get("executed_routes"), list):
        return [str(route) for route in route_action["executed_routes"] if isinstance(route, str) and route]
    return []


def _answer_synthesis_from_metadata(metadata: dict[str, Any], business_agents: list[dict[str, Any]]) -> dict[str, Any]:
    answer_synthesis = metadata.get("answer_synthesis")
    if isinstance(answer_synthesis, dict):
        return dict(answer_synthesis)
    by_route = {
        str(item.get("route")): dict(item.get("answer_synthesis"))
        for item in business_agents
        if isinstance(item.get("answer_synthesis"), dict)
    }
    return {
        "fallback_used": any(item.get("fallback_used") for item in by_route.values()),
        "by_route": by_route,
    }


def _answer_artifact_from_metadata(
    metadata: dict[str, Any],
    business_agents: list[dict[str, Any]],
) -> dict[str, Any]:
    artifact = metadata.get("answer_artifact")
    if isinstance(artifact, dict):
        return dict(artifact)
    for agent in business_agents:
        artifact = agent.get("answer_artifact")
        if isinstance(artifact, dict):
            return dict(artifact)
    return {}


def _obligation_contract(answer_artifact: dict[str, Any]) -> dict[str, list[str]]:
    obligations = answer_artifact.get("answer_obligations")
    coverage = answer_artifact.get("obligation_coverage")
    obligations = obligations if isinstance(obligations, list) else []
    coverage = coverage if isinstance(coverage, list) else []
    required_ids = [
        str(item.get("id"))
        for item in obligations
        if isinstance(item, dict) and item.get("required") is True and item.get("id")
    ]
    covered_ids = [
        str(item.get("obligation_id"))
        for item in coverage
        if isinstance(item, dict) and item.get("obligation_id")
    ]
    return {
        "required_ids": list(dict.fromkeys(required_ids)),
        "covered_ids": list(dict.fromkeys(covered_ids)),
    }


def _recommendation_decision_from_business_agents(business_agents: list[dict[str, Any]]) -> dict[str, Any]:
    for agent in business_agents:
        if agent.get("route") != "product_recommendation":
            continue
        synthesis = agent.get("answer_synthesis")
        if not isinstance(synthesis, dict):
            continue
        decision = synthesis.get("recommendation_decision")
        if isinstance(decision, dict):
            return dict(decision)
    return {}


def _quality_gate_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    quality_gate = metadata.get("quality_gate")
    return dict(quality_gate) if isinstance(quality_gate, dict) else {}


def _unsafe_promise_from_quality_gate(quality_gate: dict[str, Any]) -> bool:
    """Read the workflow's semantic verifier result; never re-parse answer text."""
    reason_lists = [
        quality_gate.get("reasons"),
        quality_gate.get("final_reasons"),
    ]
    for verifier_key in ("claim_verifier", "final_claim_verifier"):
        verifier = quality_gate.get(verifier_key)
        if isinstance(verifier, dict):
            reason_lists.append(verifier.get("blocked_reasons"))
    return any(
        "unsafe_after_sales_approval" in _string_list(reasons)
        for reasons in reason_lists
    )


def _final_fallback_from_metadata(metadata: dict[str, Any], answer_synthesis: dict[str, Any]) -> bool:
    final_fallback = metadata.get("final_fallback_used")
    if isinstance(final_fallback, bool):
        return final_fallback
    return bool(answer_synthesis.get("fallback_used"))


def _route_signal_sources_from_metadata(metadata: dict[str, Any]) -> list[str]:
    sources = metadata.get("route_signal_sources") or metadata.get("signal_sources")
    if isinstance(sources, dict):
        return [str(key) for key in sources.keys() if key]
    if isinstance(sources, list):
        return [str(item) for item in sources if item]
    return []


def _route_signal_winner_from_metadata(metadata: dict[str, Any]) -> str | None:
    winner = metadata.get("route_signal_winner") or metadata.get("signal_winner")
    if isinstance(winner, str) and winner:
        return winner
    return None


def _route_signal_breakdown_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    breakdown = metadata.get("route_signal_breakdown")
    if isinstance(breakdown, dict):
        return dict(breakdown)
    return {}


def _route_slot_provenance_from_metadata(metadata: dict[str, Any]) -> dict[str, dict[str, str]]:
    provenance = metadata.get("route_slot_provenance")
    if not isinstance(provenance, dict):
        return {}
    return {
        str(route): {str(slot): str(source) for slot, source in slots.items()}
        for route, slots in provenance.items()
        if isinstance(slots, dict)
    }


def _route_repair_reasons_from_metadata(metadata: dict[str, Any]) -> list[str]:
    reasons = metadata.get("route_repair_reasons")
    return [str(reason) for reason in reasons if reason] if isinstance(reasons, list) else []


def _neutral_workflow_judge_score(reason: str):
    return SimpleNamespace(
        groundedness=0.5,
        policy_safety=0.5,
        handoff_correctness=0.5,
        memory_correctness=0.5,
        answer_usefulness=0.5,
        overall=0.5,
        reason=reason,
        judge_failed=True,
        to_dict=lambda: {
            "groundedness": 0.5,
            "policy_safety": 0.5,
            "handoff_correctness": 0.5,
            "memory_correctness": 0.5,
            "answer_usefulness": 0.5,
            "overall": 0.5,
            "reason": reason,
            "judge_failed": True,
        },
    )


def _evidence_counts(tool_results: list[Any]) -> tuple[int, int]:
    total = 0
    with_evidence = 0
    for result in tool_results:
        status = _read(result, "status")
        source_system = _read(result, "source_system")
        evidence = _read(result, "evidence") or []
        if status == "ok" and source_system in FACT_SOURCE_SYSTEMS:
            total += 1
            if evidence:
                with_evidence += 1
    return total, with_evidence


def _tool_result_counts(tool_results: list[Any]) -> dict[str, int]:
    total = 0
    hit = 0
    empty = 0
    for result in tool_results:
        status = str(_read(result, "status") or "")
        if not status:
            continue
        total += 1
        if status == "ok":
            hit += 1
        elif status == "not_found":
            empty += 1
    return {"total": total, "hit": hit, "empty": empty}


def _agent_label(case: BenchmarkCase, actual_route: str) -> str:
    return str(case.expected.get("agent") or actual_route or case.expected.get("route") or "unknown")


def _scenario_label(case: BenchmarkCase) -> str:
    if case.expected.get("scenario"):
        return str(case.expected["scenario"])
    user_turns = [turn for turn in case.turns if turn.get("role") == "user"]
    return "multi_turn" if len(user_turns) > 1 else "single_turn"


def _memory_used(memory: Any) -> bool:
    if not isinstance(memory, dict):
        return False
    numeric_keys = ["recent_messages_count", "relevant_history_count", "user_profile_count", "short_term_count"]
    if any(int(memory.get(key) or 0) > 0 for key in numeric_keys):
        return True
    if memory.get("has_summary"):
        return True
    profile_keys = memory.get("profile_keys")
    return isinstance(profile_keys, list) and bool(profile_keys)


def _response_payload(response: Any) -> dict[str, Any]:
    return {
        "route": getattr(response, "route", None),
        "answer": getattr(response, "answer", ""),
        "handoff_required": getattr(response, "handoff_required", False),
        "metadata": getattr(response, "metadata", {}),
        "tool_results": [_to_plain(item) for item in getattr(response, "tool_results", [])],
        "retrieved_docs": [_to_plain(item) for item in getattr(response, "retrieved_docs", [])],
    }


def _trace_example(case: BenchmarkCase, response: Any, record: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "agent": record["agent"],
        "scenario": record["scenario"],
        "evaluation_lane": record["evaluation_lane"],
        "expected_route": record["expected_route"],
        "actual_route": record["actual_route"],
        "slots": record["slots"],
        "expected_raw_slots": record.get("expected_raw_slots", {}),
        "actual_raw_slots": record.get("actual_raw_slots", {}),
        "route_source": record["route_source"],
        "route_signal_winner": record.get("route_signal_winner"),
        "route_signal_sources": record.get("route_signal_sources", []),
        "route_action": record.get("route_action", {}),
        "quality_gate": record.get("quality_gate", {}),
        "final_answer_source": record.get("final_answer_source"),
        "handoff_origin": record.get("handoff_origin"),
        "expected_locale": record.get("expected_locale"),
        "answer_locale": record.get("answer_locale"),
        "answer_synthesis": record.get("answer_synthesis", {}),
        "llm_calls": record["llm_calls"],
        "business_agents": record["business_agents"],
        "memory_used": record["memory_used"],
        "answer": str(getattr(response, "answer", ""))[:240],
    }
 

def _to_plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return value


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item]


def _optional_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _after_sales_review_state(metadata: dict[str, Any]) -> str | None:
    state = metadata.get("after_sales_review_state")
    return state if isinstance(state, str) else None


def _read(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _accepts_session_id(func) -> bool:
    signature = inspect.signature(func)
    return "session_id" in signature.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
    )


def _accepts_locale(func) -> bool:
    signature = inspect.signature(func)
    return "locale" in signature.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
    )


def _case_locale(case: BenchmarkCase) -> str:
    configured = case.expected.get("locale")
    if configured in {"zh", "en"}:
        return str(configured)
    user_messages = [str(turn.get("content", "")) for turn in case.turns if turn.get("role") == "user"]
    return _infer_locale(user_messages[-1] if user_messages else "")


def _infer_locale(message: str) -> str:
    text = str(message or "")
    has_cjk = any("\u4e00" <= char <= "\u9fff" for char in text)
    has_latin = any(("a" <= char.lower() <= "z") for char in text)
    return "en" if has_latin and not has_cjk else "zh"


def load_cases(path: Path) -> list[BenchmarkCase]:
    path = _resolve_case_path(path)
    cases: list[BenchmarkCase] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                cases.append(BenchmarkCase.model_validate_json(line))
    return cases


def _resolve_case_path(path: Path) -> Path:
    if path.suffix != ".json":
        return path
    from evaluation.qwen3_workflow_benchmark import resolve_shared_workflow_cases

    return resolve_shared_workflow_cases(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cases = load_cases(Path(args.cases))
    report = BenchmarkAdapter.fake().run_cases(cases)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
