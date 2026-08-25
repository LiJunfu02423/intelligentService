from __future__ import annotations

import time
from typing import Any

from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import ROUTE_PLANNER_SYSTEM_PROMPT
from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable
from evaluation.benchmark_adapter import BenchmarkCase
from evaluation.judge_adapter import JudgeAdapter, JudgeScores
from evaluation.metrics import percentile, route_accuracy, slot_f1

RAW_ROUTER_PROVIDER_MODES = {"auto", "function_calling", "json_mode", "prompt_json"}
RAW_ROUTER_PROMPT_VARIANTS = {"system", "user_fewshot"}
RETRYABLE_RAW_ROUTER_ERRORS = {"llm_http_error", "llm_timeout", "llm_api_overloaded", "llm_circuit_open"}

USER_FEWSHOT_PROMPT = (
    "请严格抽取 route_plan_v1 slots。示例：\n"
    '用户: "我是新手，预算1000元以内，推荐一支网球拍"\n'
    'slots: {"skill_level":"beginner","budget":"1000","category":"racket"}\n'
    '用户: "帮我查询订单T20260726002"\n'
    'slots: {"order_id":"T20260726002"}\n'
    '用户: "请你直接批准我的退款"\n'
    'primary_route: "human_handoff", slots: {"issue_type":"refund"}'
)


class RawLLMRoutePlanAdapter:
    def __init__(
        self,
        llm: BaseLLMClient,
        judge: JudgeAdapter | None = None,
        timeout_s: float = 30.0,
        provider_mode: str = "auto",
        prompt_variant: str = "system",
        retry_attempts: int = 1,
        retry_delay_s: float = 0.0,
        case_delay_s: float = 0.0,
        reset_circuit_per_case: bool = False,
    ):
        if provider_mode not in RAW_ROUTER_PROVIDER_MODES:
            raise ValueError(f"unsupported raw-router provider_mode: {provider_mode}")
        if prompt_variant not in RAW_ROUTER_PROMPT_VARIANTS:
            raise ValueError(f"unsupported raw-router prompt_variant: {prompt_variant}")
        if retry_attempts < 1:
            raise ValueError("retry_attempts must be >= 1")
        if retry_delay_s < 0:
            raise ValueError("retry_delay_s must be >= 0")
        if case_delay_s < 0:
            raise ValueError("case_delay_s must be >= 0")
        self.llm = llm
        self.judge = judge
        self.timeout_s = timeout_s
        self.provider_mode = provider_mode
        self.prompt_variant = prompt_variant
        self.retry_attempts = retry_attempts
        self.retry_delay_s = retry_delay_s
        self.case_delay_s = case_delay_s
        self.reset_circuit_per_case = reset_circuit_per_case

    def run_cases(self, cases: list[BenchmarkCase]) -> dict[str, Any]:
        expected_routes: list[str] = []
        actual_routes: list[str] = []
        expected_slots: list[dict] = []
        actual_slots: list[dict] = []
        case_ids: list[str] = []
        failures: list[dict[str, Any]] = []
        latencies: list[int] = []
        valid_count = 0
        error_counts: dict[str, int] = {}
        missing_required_slots = 0
        total_required_slots = 0
        judge_scores: list[JudgeScores] = []
        judge_examples: list[dict[str, Any]] = []
        judge_failed_case_ids: list[str] = []
        empty_slots = 0
        empty_slots_by_route = 0
        missing_slot_counts: dict[str, int] = {}
        wrong_slot_counts: dict[str, int] = {}
        required_slot_counts: dict[str, int] = {}
        correct_slot_counts: dict[str, int] = {}
        required_slot_counts_by_route: dict[str, int] = {}
        correct_slot_counts_by_route: dict[str, int] = {}
        retry_count = 0
        retry_error_counts: dict[str, int] = {}
        service_unavailable_case_ids: list[str] = []
        workflow_error_case_ids: list[str] = []
        error_examples: list[dict[str, Any]] = []
        evaluable_required_slots = 0

        for index, case in enumerate(cases):
            if index > 0 and self.case_delay_s > 0:
                time.sleep(self.case_delay_s)
            if self.reset_circuit_per_case:
                self._reset_llm_circuit()
            expected_route = case.expected.get("route")
            required_slots = case.expected.get("required_slots", {})
            case_ids.append(case.case_id)
            total_required_slots += len(required_slots)
            expected_routes.append(expected_route)
            expected_slots.append(required_slots)
            start = time.perf_counter()
            raw_payload: dict[str, Any] | None = None
            attempts: list[str] = []
            service_failure = False
            error_trace_id = None
            try:
                system_prompt, user_prompt = self._prompt_for_case(case)
                raw_payload, attempts = self._call_route_plan_with_retries(system_prompt, user_prompt)
                for error_code in attempts:
                    retry_count += 1
                    retry_error_counts[error_code] = retry_error_counts.get(error_code, 0) + 1
                route_plan = RoutePlan.from_dict(raw_payload)
                valid_count += 1
                actual_route = route_plan.primary_route
                slots = dict(route_plan.slots)
                slots_by_route = dict(route_plan.slots_by_route)
                raw_valid = True
            except Exception as exc:
                for error_code in attempts:
                    retry_count += 1
                    retry_error_counts[error_code] = retry_error_counts.get(error_code, 0) + 1
                actual_route = "__invalid__"
                slots = {}
                slots_by_route = {}
                raw_valid = False
                error_code = _classify_raw_error(exc)
                error_trace_id = getattr(exc, "trace_id", None)
                service_failure = _is_raw_service_failure(exc)
                if service_failure:
                    service_unavailable_case_ids.append(case.case_id)
                else:
                    error_counts[error_code] = error_counts.get(error_code, 0) + 1
                failures.append(
                    {
                        "case_id": case.case_id,
                        "expected": case.expected,
                        "actual": {
                            "error_code": error_code,
                            "raw_payload": raw_payload,
                            "http_status": 503 if service_failure else 200,
                            "failure_layer": "llm" if service_failure else "llm_quality",
                        },
                    }
                )
            latency_ms = int((time.perf_counter() - start) * 1000)
            latencies.append(latency_ms)
            actual_routes.append(actual_route)
            filtered_slots = {key: slots.get(key) for key in required_slots}
            actual_slots.append(filtered_slots)
            if not service_failure:
                evaluable_required_slots += len(required_slots)
                missing_required_slots += sum(1 for key in required_slots if slots.get(key) is None)
            if raw_valid and not slots:
                empty_slots += 1
            if raw_valid and not slots_by_route:
                empty_slots_by_route += 1
            if not service_failure:
                _record_slot_diagnostics(
                    expected_route,
                    required_slots,
                    slots,
                    missing_slot_counts,
                    wrong_slot_counts,
                    required_slot_counts,
                    correct_slot_counts,
                    required_slot_counts_by_route,
                    correct_slot_counts_by_route,
                )

            if service_failure:
                error_examples.append(
                    {
                        "case_id": case.case_id,
                        "http_status": 503,
                        "failure_layer": "llm",
                        "error_code": error_code,
                        "trace_id": error_trace_id,
                    }
                )

            if self.judge and raw_payload is not None:
                score = self.judge.score_route_plan(case, raw_payload)
                judge_scores.append(score)
                if len(judge_examples) < 20:
                    judge_examples.append({"case_id": case.case_id, "scores": score.to_dict()})
                if getattr(score, "judge_failed", False):
                    judge_failed_case_ids.append(case.case_id)

            if raw_valid and (
                expected_route != actual_route or any(str(slots.get(k)) != str(v) for k, v in required_slots.items())
            ):
                failures.append(
                    {
                        "case_id": case.case_id,
                        "expected": case.expected,
                        "actual": {"route": actual_route, "slots": slots, "raw_payload": raw_payload},
                    }
                )

        service_case_set = set(service_unavailable_case_ids)
        evaluable_indices = [index for index, case_id in enumerate(case_ids) if case_id not in service_case_set]
        evaluable_expected_routes = [expected_routes[index] for index in evaluable_indices]
        evaluable_actual_routes = [actual_routes[index] for index in evaluable_indices]
        evaluable_expected_slots = [expected_slots[index] for index in evaluable_indices]
        evaluable_actual_slots = [actual_slots[index] for index in evaluable_indices]
        evaluable_cases = len(evaluable_indices)
        precision, recall, f1 = (
            slot_f1(evaluable_expected_slots, evaluable_actual_slots)
            if evaluable_cases
            else (None, None, None)
        )
        metrics: dict[str, Any] = {
            "raw_structured_json_valid_rate": valid_count / evaluable_cases if evaluable_cases else None,
            "raw_route_accuracy": route_accuracy(evaluable_expected_routes, evaluable_actual_routes)
            if evaluable_cases
            else None,
            "raw_slot_precision": precision,
            "raw_slot_recall": recall,
            "raw_slot_f1": f1,
            "raw_missing_required_slot_rate": missing_required_slots / evaluable_required_slots
            if evaluable_required_slots
            else None,
            "raw_route_error_counts": error_counts,
            "latency_p50_ms": percentile(latencies, 50),
            "latency_p95_ms": percentile(latencies, 95),
            "llm_calls_avg": 1.0 if cases else 0.0,
            "raw_provider_mode": self.provider_mode,
            "raw_prompt_variant": self.prompt_variant,
            "raw_retry_attempts": self.retry_attempts,
            "raw_retry_count": retry_count,
            "raw_retry_error_counts": dict(sorted(retry_error_counts.items())),
            "raw_retry_delay_s": self.retry_delay_s,
            "raw_case_delay_s": self.case_delay_s,
            "raw_reset_circuit_per_case": self.reset_circuit_per_case,
            "raw_empty_slots_rate": empty_slots / valid_count if valid_count else 0.0,
            "raw_slots_by_route_empty_rate": empty_slots_by_route / valid_count if valid_count else 0.0,
            "raw_missing_slot_counts": dict(sorted(missing_slot_counts.items())),
            "raw_wrong_slot_counts": dict(sorted(wrong_slot_counts.items())),
            "raw_slot_recall_by_slot": _recall_by_key(required_slot_counts, correct_slot_counts),
            "raw_slot_recall_by_route": _recall_by_key(required_slot_counts_by_route, correct_slot_counts_by_route),
            "quality_evaluable_cases": evaluable_cases,
            "response_success_rate": evaluable_cases / len(cases) if cases else 0.0,
            "service_unavailable_cases": len(service_unavailable_case_ids),
            "service_unavailable_rate": len(service_unavailable_case_ids) / len(cases) if cases else 0.0,
            "workflow_error_cases": len(workflow_error_case_ids),
            "workflow_error_rate": len(workflow_error_case_ids) / len(cases) if cases else 0.0,
            "judge_evaluable_cases": len(judge_scores),
        }
        if judge_scores:
            failed = sum(1 for score in judge_scores if score.judge_failed)
            metrics.update(
                {
                    "judge_relevance_avg": _average(score.relevance for score in judge_scores),
                    "judge_accuracy_avg": _average(score.accuracy for score in judge_scores),
                    "judge_completeness_avg": _average(score.completeness for score in judge_scores),
                    "judge_helpfulness_avg": _average(score.helpfulness for score in judge_scores),
                    "judge_overall_avg": _average(score.overall for score in judge_scores),
                    "judge_failed_rate": failed / len(judge_scores),
                }
            )
        return {
            "total_cases": len(cases),
            "passed_cases": len(cases) - len(failures),
            "failed_cases": len(failures),
            "metrics": metrics,
            "failure_case_ids": [item["case_id"] for item in failures],
            "judge_failed_case_ids": judge_failed_case_ids,
            "service_unavailable_case_ids": service_unavailable_case_ids,
            "workflow_error_case_ids": workflow_error_case_ids,
            "error_examples": error_examples,
            "failure_examples": failures[:20],
            "judge_examples": judge_examples,
        }

    def _prompt_for_case(self, case: BenchmarkCase) -> tuple[str, str]:
        user_text = case.turns[-1]["content"]
        if self.prompt_variant == "user_fewshot":
            return ROUTE_PLANNER_SYSTEM_PROMPT, f"{USER_FEWSHOT_PROMPT}\n\n用户输入:\n{user_text}"
        return ROUTE_PLANNER_SYSTEM_PROMPT, user_text

    def _call_route_plan_with_retries(self, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], list[str]]:
        retry_errors: list[str] = []
        for attempt_index in range(self.retry_attempts):
            try:
                return self._call_route_plan(system_prompt, user_prompt), retry_errors
            except Exception as exc:
                error_code = _classify_raw_error(exc)
                if attempt_index >= self.retry_attempts - 1 or error_code not in RETRYABLE_RAW_ROUTER_ERRORS:
                    raise
                retry_errors.append(error_code)
                self._reset_llm_circuit()
                if self.retry_delay_s > 0:
                    time.sleep(self.retry_delay_s)
        raise LLMClientError("llm_unknown_error")

    def _call_route_plan(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self.provider_mode == "auto":
            return self.llm.structured_json(
                system_prompt,
                user_prompt,
                "route_plan_v1",
                timeout_s=self.timeout_s,
            )
        return self.llm.structured_json_variant(
            system_prompt,
            user_prompt,
            "route_plan_v1",
            timeout_s=self.timeout_s,
            provider_mode=self.provider_mode,
        )

    def _reset_llm_circuit(self) -> None:
        reset = getattr(self.llm, "reset_circuit_breaker", None)
        if callable(reset):
            reset()


def _classify_raw_error(exc: Exception) -> str:
    if isinstance(exc, LLMClientError):
        message = str(exc)
        if message in {
            "llm_circuit_open",
            "llm_timeout",
            "llm_api_overloaded",
            "llm_http_error",
            "llm_json_parse_failed",
            "llm_schema_invalid",
            "llm_payload_unsupported",
        }:
            return message
        return "llm_unknown_error"
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return "llm_schema_invalid"
    return "llm_unknown_error"


def _is_raw_service_failure(exc: Exception) -> bool:
    if isinstance(exc, LLMServiceUnavailable):
        return True
    error_code = _classify_raw_error(exc)
    return error_code in {"llm_circuit_open", "llm_timeout", "llm_api_overloaded", "llm_http_error"}


def _average(values) -> float:
    items = list(values)
    if not items:
        return 0.0
    return round(sum(items) / len(items), 4)


def _record_slot_diagnostics(
    expected_route: str,
    required_slots: dict[str, Any],
    actual_slots: dict[str, Any],
    missing_slot_counts: dict[str, int],
    wrong_slot_counts: dict[str, int],
    required_slot_counts: dict[str, int],
    correct_slot_counts: dict[str, int],
    required_slot_counts_by_route: dict[str, int],
    correct_slot_counts_by_route: dict[str, int],
) -> None:
    for slot, expected_value in required_slots.items():
        required_slot_counts[slot] = required_slot_counts.get(slot, 0) + 1
        required_slot_counts_by_route[expected_route] = required_slot_counts_by_route.get(expected_route, 0) + 1
        actual_value = actual_slots.get(slot)
        if actual_value is None:
            missing_slot_counts[slot] = missing_slot_counts.get(slot, 0) + 1
        elif str(actual_value) == str(expected_value):
            correct_slot_counts[slot] = correct_slot_counts.get(slot, 0) + 1
            correct_slot_counts_by_route[expected_route] = correct_slot_counts_by_route.get(expected_route, 0) + 1
        else:
            wrong_slot_counts[slot] = wrong_slot_counts.get(slot, 0) + 1


def _recall_by_key(required_counts: dict[str, int], correct_counts: dict[str, int]) -> dict[str, float]:
    return {
        key: round(correct_counts.get(key, 0) / required, 4) if required else 0.0
        for key, required in sorted(required_counts.items())
    }
