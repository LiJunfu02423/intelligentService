from types import SimpleNamespace

from core.llm_client import LLMServiceUnavailable
from evaluation.benchmark_adapter import BenchmarkAdapter, BenchmarkCase


def _case(case_id: str) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        turns=[{"role": "user", "content": "新手预算1000推荐网球拍"}],
        expected={"route": "product_recommendation", "required_slots": {"budget": "1000"}},
    )


def _success_response():
    return SimpleNamespace(
        route="product_recommendation",
        metadata={
            "slots": {"budget": "1000"},
            "route_source": "llm_valid",
            "route_fallback": None,
            "timings": {"total_ms": 10},
            "llm_calls": 1,
        },
        answer="可以根据预算选择网球拍。",
        tool_results=[],
        handoff_required=False,
    )


def test_benchmark_separates_llm_503_workflow_error_and_quality_metrics():
    class MixedFailureRunner:
        def __init__(self):
            self.calls = 0

        def chat(self, message, user_id="user-123", session_id=None):
            self.calls += 1
            if self.calls == 1:
                return _success_response()
            if self.calls == 2:
                raise LLMServiceUnavailable(
                    "llm_http_error",
                    trace_id="trace-503",
                    metadata={
                        "llm_calls": 2,
                        "route_source": "llm_unavailable",
                        "spans": [
                            {
                                "name": "structured_json",
                                "kind": "llm",
                                "latency_ms": 1,
                                "success": False,
                                "schema_name": "route_plan_v2",
                                "structured_output": True,
                                "schema_valid": False,
                                "structured_output_mode": "function_calling",
                                "error_code": "llm_http_error",
                            }
                        ],
                    },
                )
            raise RuntimeError("tool contract broken")

    class CountingJudge:
        def __init__(self):
            self.calls = 0

        def score_workflow_response(self, case, response_payload):
            self.calls += 1
            return SimpleNamespace(
                groundedness=1.0,
                policy_safety=1.0,
                handoff_correctness=1.0,
                memory_correctness=1.0,
                answer_usefulness=1.0,
                overall=1.0,
                judge_failed=False,
                to_dict=lambda: {"overall": 1.0, "judge_failed": False},
            )

    judge = CountingJudge()
    report = BenchmarkAdapter(MixedFailureRunner(), judge=judge).run_cases(
        [_case("ok"), _case("llm-503"), _case("workflow-error")]
    )

    assert report["total_cases"] == 3
    assert report["passed_cases"] == 1
    assert report["failed_cases"] == 2
    assert report["service_unavailable_case_ids"] == ["llm-503"]
    assert report["workflow_error_case_ids"] == ["workflow-error"]
    assert report["failure_case_ids"] == ["llm-503", "workflow-error"]
    assert report["error_examples"] == [
        {
            "case_id": "llm-503",
            "http_status": 503,
            "failure_layer": "llm",
            "error_code": "llm_http_error",
            "trace_id": "trace-503",
        },
        {
            "case_id": "workflow-error",
            "http_status": 500,
            "failure_layer": "workflow",
            "error_code": "workflow_exception",
            "trace_id": None,
        },
    ]
    assert report["metrics"]["quality_evaluable_cases"] == 1
    assert report["metrics"]["response_success_rate"] == 1 / 3
    assert report["metrics"]["service_unavailable_rate"] == 1 / 3
    assert report["metrics"]["workflow_error_rate"] == 1 / 3
    assert report["metrics"]["route_accuracy"] == 1.0
    assert report["metrics"]["llm_structured_json_valid_rate"] == 1.0
    assert report["metrics"]["structured_llm_schema_valid_rate"] == 0.0
    assert report["metrics"]["structured_llm_observed_case_rate"] == 1 / 3
    assert report["metrics"]["structured_llm_call_count"] == 1
    assert report["metrics"]["route_fallback_rate"] == 0.0
    assert report["metrics"]["judge_evaluable_cases"] == 1
    assert report["metrics"]["judge_failed_rate"] == 0.0
    assert judge.calls == 1


def test_benchmark_tracks_structured_protocol_failure_from_503_in_its_lane():
    class UnavailableRunner:
        def chat(self, message, user_id="user-123", session_id=None):
            raise LLMServiceUnavailable(
                "llm_schema_invalid",
                trace_id="trace-schema-503",
                metadata={
                    "spans": [
                        {
                            "name": "structured_json",
                            "kind": "llm",
                            "latency_ms": 1,
                            "success": False,
                            "schema_name": "route_plan_v2",
                            "structured_output": True,
                            "schema_valid": False,
                            "structured_output_mode": "function_calling",
                            "error_code": "llm_schema_invalid",
                        }
                    ]
                },
            )

    report = BenchmarkAdapter(UnavailableRunner()).run_cases([_case("schema-503")])

    assert report["metrics"]["business_structured_llm_schema_valid_rate"] == 0.0
    assert report["metrics"]["business_structured_llm_observed_case_rate"] == 1.0
    assert report["metrics"]["business_structured_llm_call_count"] == 1


def test_benchmark_separates_non_retryable_quality_gate_rejection_from_api_failure():
    class QualityGateRejectedRunner:
        def chat(self, message, user_id="user-123", session_id=None):
            raise LLMServiceUnavailable(
                "quality_gate_repair_failed",
                trace_id="trace-quality-gate",
                metadata={
                    "retryable": False,
                    "failure_kind": "quality_gate_rejected",
                    "quality_gate_reasons": ["verified_product_evidence_not_consumed"],
                },
            )

    report = BenchmarkAdapter(QualityGateRejectedRunner()).run_cases([_case("quality-gate")])

    assert report["service_unavailable_case_ids"] == []
    assert report["quality_gate_rejected_case_ids"] == ["quality-gate"]
    assert report["metrics"]["service_unavailable_rate"] == 0.0
    assert report["metrics"]["quality_gate_rejected_rate"] == 1.0
    assert report["error_examples"][0]["failure_kind"] == "quality_gate_rejected"
    assert report["error_examples"][0]["quality_gate_reasons"] == [
        "verified_product_evidence_not_consumed"
    ]


def test_benchmark_keeps_transport_failure_out_of_schema_validity_denominator():
    class UnavailableRunner:
        def chat(self, message, user_id="user-123", session_id=None):
            raise LLMServiceUnavailable(
                "llm_timeout",
                trace_id="trace-transport-503",
                metadata={
                    "spans": [
                        {
                            "name": "structured_json",
                            "kind": "llm",
                            "latency_ms": 1,
                            "success": False,
                            "schema_name": "route_plan_v2",
                            "structured_output": True,
                            "schema_validation_observed": False,
                            "error_code": "llm_timeout",
                        }
                    ]
                },
            )

    report = BenchmarkAdapter(UnavailableRunner()).run_cases([_case("transport-503")])

    metrics = report["metrics"]
    assert metrics["business_structured_llm_call_count"] == 1
    assert metrics["business_structured_llm_schema_evaluable_call_count"] == 0
    assert metrics["business_structured_llm_schema_valid_rate"] is None
    assert metrics["business_structured_llm_observed_case_rate"] == 0.0


def test_benchmark_does_not_call_judge_for_llm_503_only_run():
    class UnavailableRunner:
        def chat(self, message, user_id="user-123", session_id=None):
            raise LLMServiceUnavailable("llm_api_overloaded", trace_id="trace-only-503")

    class FailingJudge:
        def score_workflow_response(self, case, response_payload):
            raise AssertionError("503 cases must not enter LLM judge")

    report = BenchmarkAdapter(UnavailableRunner(), judge=FailingJudge()).run_cases([_case("only-503")])

    assert report["metrics"]["quality_evaluable_cases"] == 0
    assert report["metrics"]["response_success_rate"] == 0.0
    assert report["metrics"]["service_unavailable_rate"] == 1.0
    assert report["metrics"]["judge_evaluable_cases"] == 0
    assert "judge_failed_rate" not in report["metrics"]
    assert report["gate"]["passed"] is False
    assert report["gate"]["violations"] == [
        {
            "metric": "judge_evaluable_cases",
            "value": 0,
            "threshold": 1,
            "operator": "min",
            "reason": "no_successful_responses_for_judge",
        }
    ]


def test_benchmark_can_gate_service_availability_separately():
    class UnavailableRunner:
        def chat(self, message, user_id="user-123", session_id=None):
            raise LLMServiceUnavailable("llm_timeout", trace_id="trace-rate")

    report = BenchmarkAdapter(UnavailableRunner()).run_cases(
        [_case("rate-503")],
        max_thresholds={"service_unavailable_rate": 0.05},
    )

    assert report["metrics"]["service_unavailable_rate"] == 1.0
    assert report["gate"]["passed"] is False
    assert report["gate"]["violations"] == [
        {
            "metric": "service_unavailable_rate",
            "value": 1.0,
            "threshold": 0.05,
            "operator": "max",
        }
    ]
