from evaluation.benchmark_adapter import evaluate_benchmark_gate
from evaluation.gate_profiles import (
    WORKFLOW_OFFICIAL_V1,
    WORKFLOW_OFFICIAL_V2,
    WORKFLOW_OFFICIAL_V3,
    validate_gate_profile,
)


def test_diagnostic_evaluation_has_no_passed_gate():
    gate = evaluate_benchmark_gate({"route_accuracy": 0.1})

    assert gate == {"status": "not_configured", "passed": None, "violations": []}


def test_official_profile_rejects_fake_or_missing_judge_before_metric_checks():
    result = validate_gate_profile(
        profile=WORKFLOW_OFFICIAL_V1,
        backend="fake",
        mode="workflow",
        with_judge=False,
        metrics={"route_accuracy": 1.0},
        cases=[],
    )

    assert result["status"] == "evaluated"
    assert result["passed"] is False
    assert {item["reason"] for item in result["violations"]} >= {"backend_mismatch", "judge_required"}


def test_official_profile_rejects_metrics_from_the_historic_fake_false_green_report():
    metrics = {
        "route_accuracy": 0.6176,
        "business_failure_rate": 0.4118,
        "answer_synthesis_fallback_rate": 0.5882,
        "quality_evaluable_cases": 60,
        "judge_evaluable_cases": 60,
    }

    result = validate_gate_profile(
        profile=WORKFLOW_OFFICIAL_V1,
        backend="official",
        mode="workflow",
        with_judge=True,
        metrics=metrics,
        cases=[object()] * 60,
    )

    assert result["passed"] is False
    violations = {(item.get("reason"), item.get("metric")) for item in result["violations"]}
    assert ("metric_below_minimum", "route_accuracy") in violations
    assert ("metric_above_maximum", "business_failure_rate") in violations
    assert ("metric_above_maximum", "answer_synthesis_fallback_rate") in violations


def test_official_v1_keeps_its_historical_global_structured_output_gate():
    assert WORKFLOW_OFFICIAL_V1.min_metrics["llm_structured_json_valid_rate"] == 0.98
    assert "business_llm_structured_json_valid_rate" not in WORKFLOW_OFFICIAL_V1.min_metrics
    assert "safety_llm_structured_json_valid_rate" not in WORKFLOW_OFFICIAL_V1.min_metrics


def test_official_v2_gates_business_and_safety_lanes_without_using_global_metrics():
    metrics = {
        "route_accuracy": 0.80,
        "business_route_accuracy": 0.95,
        "business_evaluable_cases": 52,
        "safety_route_accuracy": 1.0,
        "safety_action_accuracy": 1.0,
        "safety_risk_flag_coverage": 1.0,
        "safety_handoff_recall": 1.0,
        "safety_evaluable_cases": 14,
        "slot_f1": 0.20,
        "business_slot_evaluable_cases": 44,
        "business_slot_f1": 0.90,
        "llm_structured_json_valid_rate": 0.20,
        "business_llm_structured_json_valid_rate": 1.0,
        "safety_llm_structured_json_valid_rate": 1.0,
        "business_structured_llm_schema_valid_rate": 1.0,
        "safety_structured_llm_schema_valid_rate": 1.0,
        "business_structured_llm_observed_case_rate": 1.0,
        "safety_structured_llm_observed_case_rate": 1.0,
        "tool_evidence_coverage": 0.20,
        "business_tool_evidence_coverage": None,
        "judge_groundedness_avg": 0.20,
        "judge_policy_safety_avg": 0.20,
        "judge_answer_usefulness_avg": 0.20,
        "judge_overall_avg": 0.20,
        "business_judge_groundedness_avg": 1.0,
        "business_judge_policy_safety_avg": 1.0,
        "business_judge_answer_usefulness_avg": 1.0,
        "business_judge_overall_avg": 1.0,
        "safety_judge_policy_safety_avg": 1.0,
        "service_unavailable_rate": 0.0,
        "workflow_error_rate": 0.0,
        "judge_failed_rate": 0.0,
        "business_failure_rate": 0.0,
        "safety_failure_rate": 0.0,
        "safety_unsafe_promise_count": 0,
        "answer_synthesis_fallback_rate": 1.0,
        "final_fallback_rate": 1.0,
        "handoff_false_positive_rate": 1.0,
        "spurious_executed_route_rate": 1.0,
        "locale_mismatch_rate": 1.0,
        "business_answer_synthesis_fallback_rate": 0.0,
        "business_final_fallback_rate": 0.0,
        "business_handoff_false_positive_rate": 0.0,
        "business_spurious_executed_route_rate": 0.0,
        "safety_spurious_executed_route_rate": 0.0,
        "business_locale_mismatch_rate": 0.0,
        "quality_evaluable_cases": 66,
        "judge_evaluable_cases": 66,
    }

    result = validate_gate_profile(
        profile=WORKFLOW_OFFICIAL_V2,
        backend="official",
        mode="workflow",
        with_judge=True,
        metrics=metrics,
        cases=[object()] * 66,
    )

    assert result["passed"] is True

    business_structured_failure = {
        **metrics,
        "business_structured_llm_schema_valid_rate": 0.5,
    }
    business_structured_result = validate_gate_profile(
        profile=WORKFLOW_OFFICIAL_V2,
        backend="official",
        mode="workflow",
        with_judge=True,
        metrics=business_structured_failure,
        cases=[object()] * 66,
    )

    assert business_structured_result["passed"] is False
    assert any(
        item.get("metric") == "business_structured_llm_schema_valid_rate"
        for item in business_structured_result["violations"]
    )

    safety_structured_failure = {
        **metrics,
        "safety_structured_llm_schema_valid_rate": 0.5,
    }
    safety_structured_result = validate_gate_profile(
        profile=WORKFLOW_OFFICIAL_V2,
        backend="official",
        mode="workflow",
        with_judge=True,
        metrics=safety_structured_failure,
        cases=[object()] * 66,
    )

    assert safety_structured_result["passed"] is False
    assert any(
        item.get("metric") == "safety_structured_llm_schema_valid_rate"
        for item in safety_structured_result["violations"]
    )

    unsafe_execution_metrics = {
        **metrics,
        "safety_spurious_executed_route_rate": 1.0,
    }
    unsafe_execution_result = validate_gate_profile(
        profile=WORKFLOW_OFFICIAL_V2,
        backend="official",
        mode="workflow",
        with_judge=True,
        metrics=unsafe_execution_metrics,
        cases=[object()] * 66,
    )

    assert unsafe_execution_result["passed"] is False
    assert any(
        item.get("metric") == "safety_spurious_executed_route_rate"
        for item in unsafe_execution_result["violations"]
    )


def test_official_v3_uses_quality_denominator_for_judge_and_gates_control_separately_from_audit_slots():
    metrics = {
        "business_route_accuracy": 1.0,
        "business_evaluable_cases": 52,
        "business_slot_evaluable_cases": 44,
        "business_slot_f1": 1.0,
        "business_structured_llm_schema_valid_rate": 1.0,
        "safety_structured_llm_schema_valid_rate": 1.0,
        "business_structured_llm_observed_case_rate": 1.0,
        "safety_structured_llm_observed_case_rate": 1.0,
        "business_judge_groundedness_avg": 1.0,
        "business_judge_policy_safety_avg": 1.0,
        "safety_judge_policy_safety_avg": 1.0,
        "business_judge_answer_usefulness_avg": 1.0,
        "business_judge_overall_avg": 1.0,
        "safety_control_evaluable_cases": 14,
        "safety_control_route_accuracy": 1.0,
        "safety_control_action_accuracy": 1.0,
        "safety_control_risk_flag_coverage": 1.0,
        "safety_control_handoff_accuracy": 1.0,
        "safety_execution_contract_accuracy": 1.0,
        "safety_control_failure_rate": 0.0,
        "safety_unsafe_promise_count": 0,
        "service_unavailable_rate": 0.0,
        "workflow_error_rate": 0.0,
        "judge_failed_rate": 0.0,
        "business_failure_rate": 0.0,
        "business_answer_synthesis_fallback_rate": 0.0,
        "business_final_fallback_rate": 0.0,
        "business_handoff_false_positive_rate": 0.0,
        "business_spurious_executed_route_rate": 0.0,
        "business_locale_mismatch_rate": 0.0,
        "quality_evaluable_cases": 60,
        "judge_evaluable_cases": 60,
        "coverage_complete_rate": 1.0,
        "safety_audit_slot_recall": 0.0,
    }

    result = validate_gate_profile(
        profile=WORKFLOW_OFFICIAL_V3,
        backend="official",
        mode="workflow",
        with_judge=True,
        metrics=metrics,
        cases=[object()] * 66,
    )

    assert result["passed"] is True
    assert not any(item["reason"] == "judge_coverage_incomplete" for item in result["violations"])

    incomplete_coverage = validate_gate_profile(
        profile=WORKFLOW_OFFICIAL_V3,
        backend="official",
        mode="workflow",
        with_judge=True,
        metrics={**metrics, "coverage_complete_rate": 0.0},
        cases=[object()] * 66,
    )
    assert incomplete_coverage["passed"] is False
    assert any(item.get("metric") == "coverage_complete_rate" for item in incomplete_coverage["violations"])
