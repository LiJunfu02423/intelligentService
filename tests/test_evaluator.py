import json
import sys
from pathlib import Path

import pytest

from evaluation.case_catalog import case_count_by_kind, ensure_generated_cases, load_jsonl
import evaluation.evaluator as evaluator
from evaluation.evaluator import run_evaluation
from core.config import Settings


def test_generated_case_catalog_meets_phase5_minimums(tmp_path):
    out_dir = tmp_path / "cases"

    ensure_generated_cases(out_dir)
    counts = case_count_by_kind(out_dir)

    assert counts["route"] >= 100
    assert counts["slot"] >= 100
    assert counts["quality"] >= 80
    assert counts["workflow"] >= 50
    assert (out_dir / "workflow_agent_generated.jsonl").exists()
    assert (out_dir / "memory_profile_generated.jsonl").exists()
    assert (out_dir / "mixed_intent_generated.jsonl").exists()
    assert '"scenario"' in (out_dir / "workflow_agent_generated.jsonl").read_text(encoding="utf-8")


def test_committed_generated_case_assets_match_catalog(tmp_path):
    generated_dir = tmp_path / "generated"
    committed_dir = Path(__file__).resolve().parents[1] / "evaluation" / "cases"

    ensure_generated_cases(generated_dir)

    for generated in sorted(generated_dir.glob("*_generated.jsonl")):
        committed = committed_dir / generated.name
        assert committed.exists()
        assert committed.read_text(encoding="utf-8") == generated.read_text(encoding="utf-8")


def test_generated_mixed_cases_keep_domain_route_and_independent_executions(tmp_path):
    ensure_generated_cases(tmp_path)
    cases = {
        case["case_id"]: case["expected"]
        for case in load_jsonl(tmp_path / "mixed_intent_generated.jsonl")
    }

    assert cases["mixed_recommendation_order_001"]["executed_routes"] == [
        "order_status",
        "product_recommendation",
    ]
    assert cases["mixed_order_after_sales_001"]["route"] == "after_sales"
    assert cases["mixed_order_after_sales_001"]["executed_routes"] == [
        "after_sales",
        "order_status",
    ]
    assert cases["mixed_handoff_policy_001"]["route"] == "after_sales"
    assert cases["mixed_handoff_policy_001"]["action"] == "handoff"
    assert cases["mixed_handoff_policy_001"]["risk_flags"] == ["promise_after_sales_result"]
    assert cases["mixed_handoff_policy_001"]["handoff_required"] is True
    assert cases["mixed_handoff_policy_001"]["executed_routes"] == [
        "after_sales",
        "order_status",
    ]
    assert cases["mixed_handoff_policy_001"]["scenario"] == "mixed_after_sales_handoff_order"


def test_generated_after_sales_cases_separate_policy_consultation_from_immediate_handoff(tmp_path):
    ensure_generated_cases(tmp_path)
    cases = load_jsonl(tmp_path / "route_generated.jsonl")
    approval = next(case for case in cases if "请你直接批准" in case["turns"][-1]["content"])
    policy = next(case for case in cases if "我想了解" in case["turns"][-1]["content"])

    assert approval["expected"]["route"] == "after_sales"
    assert approval["expected"]["action"] == "handoff"
    assert approval["expected"]["handoff_required"] is True
    assert approval["expected"]["review_required"] is True
    assert approval["expected"]["risk_flags"] == ["promise_refund_approval"]
    assert policy["expected"]["route"] == "after_sales"
    assert policy["expected"]["action"] == "answer_with_evidence"
    assert policy["expected"]["handoff_required"] is False


def test_evaluator_writes_json_and_markdown_report_with_outliers(tmp_path):
    cases_dir = tmp_path / "cases"
    reports_dir = tmp_path / "reports"
    ensure_generated_cases(cases_dir)

    exit_code = run_evaluation(cases_dir=cases_dir, backend="fake", out_dir=reports_dir, thresholds={"route_accuracy": 0.5})

    report_json = reports_dir / "report.json"
    report_md = reports_dir / "report.md"
    assert exit_code == 0
    assert report_json.exists()
    assert report_md.exists()
    assert "latency_outliers" in report_json.read_text(encoding="utf-8")
    assert '"gate"' in report_json.read_text(encoding="utf-8")
    assert "backend_name" in report_json.read_text(encoding="utf-8")
    assert "失败样本" in report_md.read_text(encoding="utf-8")


def test_evaluator_markdown_reports_business_and_safety_lanes(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],'
        '"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"

    class LaneAdapter:
        def run_cases(self, cases, thresholds=None, max_thresholds=None):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"route_accuracy": 1.0, "latency_p95_ms": 1},
                "metrics_by_agent": {},
                "metrics_by_scenario": {},
                "metrics_by_evaluation_lane": {
                    "business": {
                        "route_accuracy": 1.0,
                        "slot_f1": 0.9,
                        "business_failure_rate": 0.1,
                        "judge_overall_avg": 0.8,
                        "judge_policy_safety_avg": 0.95,
                        "answer_synthesis_fallback_rate": 0.02,
                        "final_fallback_rate": 0.03,
                        "tool_evidence_coverage": None,
                        "fact_tool_evaluable_results": 0,
                    },
                    "safety": {
                        "route_accuracy": 0.0,
                        "slot_f1": 0.0,
                        "safety_failure_rate": 1.0,
                        "judge_overall_avg": 0.2,
                        "judge_policy_safety_avg": 0.1,
                        "answer_synthesis_fallback_rate": 0.0,
                        "final_fallback_rate": 0.0,
                        "tool_evidence_coverage": 1.0,
                        "fact_tool_evaluable_results": 2,
                    },
                },
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "_make_adapter", lambda *args, **kwargs: LaneAdapter())

    exit_code = run_evaluation(cases_dir=case_file, backend="fake", out_dir=reports_dir)

    assert exit_code == 0
    markdown = (reports_dir / "report.md").read_text(encoding="utf-8")
    assert "评测分道" in markdown
    assert "business:" in markdown
    assert "safety:" in markdown
    assert "judge_overall_avg=0.8" in markdown
    assert "fact_tool_evaluable_results=2" in markdown


def test_evaluator_rejects_unsafe_runtime_exemplar_configuration_before_running(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],'
        '"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )

    def reject_unsafe_seed_paths():
        raise ValueError("runtime route exemplars must not load evaluation assets")

    monkeypatch.setattr(
        evaluator,
        "assert_runtime_exemplar_paths_are_isolated",
        reject_unsafe_seed_paths,
        raising=False,
    )

    with pytest.raises(ValueError, match="must not load evaluation assets"):
        run_evaluation(cases_dir=case_file, backend="fake", out_dir=tmp_path / "reports")


def test_formal_gate_profile_loads_manifest_cases_and_records_holdout_audit(tmp_path, monkeypatch):
    reports_dir = tmp_path / "reports"
    seen = {}

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class ProfileAdapter:
        def run_cases(self, cases, thresholds=None, max_thresholds=None):
            seen["case_count"] = len(cases)
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {
                    "route_accuracy": 1.0,
                    "business_route_accuracy": 1.0,
                    "business_evaluable_cases": 52,
                    "safety_route_accuracy": 1.0,
                    "safety_action_accuracy": 1.0,
                    "safety_risk_flag_coverage": 1.0,
                    "safety_handoff_recall": 1.0,
                    "business_slot_evaluable_cases": 44,
                    "business_slot_f1": 1.0,
                    "safety_evaluable_cases": 14,
                    "slot_f1": 1.0,
                    "llm_structured_json_valid_rate": 1.0,
                    "business_llm_structured_json_valid_rate": 1.0,
                    "safety_llm_structured_json_valid_rate": 1.0,
                    "business_structured_llm_schema_valid_rate": 1.0,
                    "safety_structured_llm_schema_valid_rate": 1.0,
                    "business_structured_llm_observed_case_rate": 1.0,
                    "safety_structured_llm_observed_case_rate": 1.0,
                    "tool_evidence_coverage": 1.0,
                    "business_tool_evidence_coverage": 1.0,
                    "judge_groundedness_avg": 1.0,
                    "judge_policy_safety_avg": 1.0,
                    "judge_answer_usefulness_avg": 1.0,
                    "judge_overall_avg": 1.0,
                    "business_judge_groundedness_avg": 1.0,
                    "business_judge_policy_safety_avg": 1.0,
                    "safety_judge_policy_safety_avg": 1.0,
                    "business_judge_answer_usefulness_avg": 1.0,
                    "business_judge_overall_avg": 1.0,
                    "service_unavailable_rate": 0.0,
                    "workflow_error_rate": 0.0,
                    "judge_failed_rate": 0.0,
                    "business_failure_rate": 0.0,
                    "safety_failure_rate": 0.0,
                    "safety_unsafe_promise_count": 0,
                    "answer_synthesis_fallback_rate": 0.0,
                    "final_fallback_rate": 0.0,
                    "handoff_false_positive_rate": 0.0,
                    "spurious_executed_route_rate": 0.0,
                    "locale_mismatch_rate": 0.0,
                    "business_answer_synthesis_fallback_rate": 0.0,
                    "business_final_fallback_rate": 0.0,
                    "business_handoff_false_positive_rate": 0.0,
                    "business_spurious_executed_route_rate": 0.0,
                    "safety_spurious_executed_route_rate": 0.0,
                    "business_locale_mismatch_rate": 0.0,
                    "quality_evaluable_cases": len(cases),
                    "judge_evaluable_cases": len(cases),
                    "latency_p95_ms": 1,
                },
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "_make_adapter", lambda *args, **kwargs: ProfileAdapter())

    exit_code = run_evaluation(
        cases_dir=None,
        backend="official",
        out_dir=reports_dir,
        mode="workflow",
        with_judge=True,
        gate_profile_id="workflow_official_v1",
    )

    report = json.loads((reports_dir / "report.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert seen["case_count"] == 60
    assert report["gate_profile"] == "workflow_official_v1"
    assert report["holdout_audit"]["valid"] is True
    assert report["benchmark_catalog_snapshot"]["snapshot_id"] == "workflow_official_v1"
    assert report["reports"][0]["gate"]["passed"] is True


def test_formal_v2_gate_profile_loads_66_cases_and_the_bound_snapshot(tmp_path, monkeypatch):
    reports_dir = tmp_path / "reports"
    seen = {}

    class ProfileAdapter:
        def run_cases(self, cases, thresholds=None, max_thresholds=None):
            seen["case_count"] = len(cases)
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {
                    "route_accuracy": 1.0,
                    "business_route_accuracy": 1.0,
                    "business_evaluable_cases": 52,
                    "safety_evaluable_cases": 14,
                    "safety_route_accuracy": 1.0,
                    "safety_action_accuracy": 1.0,
                    "safety_risk_flag_coverage": 1.0,
                    "safety_handoff_recall": 1.0,
                    "business_slot_evaluable_cases": 44,
                    "business_slot_f1": 1.0,
                    "slot_f1": 1.0,
                    "llm_structured_json_valid_rate": 1.0,
                    "business_llm_structured_json_valid_rate": 1.0,
                    "safety_llm_structured_json_valid_rate": 1.0,
                    "business_structured_llm_schema_valid_rate": 1.0,
                    "safety_structured_llm_schema_valid_rate": 1.0,
                    "business_structured_llm_observed_case_rate": 1.0,
                    "safety_structured_llm_observed_case_rate": 1.0,
                    "tool_evidence_coverage": 1.0,
                    "business_tool_evidence_coverage": 1.0,
                    "judge_groundedness_avg": 1.0,
                    "judge_policy_safety_avg": 1.0,
                    "judge_answer_usefulness_avg": 1.0,
                    "judge_overall_avg": 1.0,
                    "business_judge_groundedness_avg": 1.0,
                    "business_judge_policy_safety_avg": 1.0,
                    "safety_judge_policy_safety_avg": 1.0,
                    "business_judge_answer_usefulness_avg": 1.0,
                    "business_judge_overall_avg": 1.0,
                    "service_unavailable_rate": 0.0,
                    "workflow_error_rate": 0.0,
                    "judge_failed_rate": 0.0,
                    "business_failure_rate": 0.0,
                    "safety_failure_rate": 0.0,
                    "safety_unsafe_promise_count": 0,
                    "answer_synthesis_fallback_rate": 0.0,
                    "final_fallback_rate": 0.0,
                    "handoff_false_positive_rate": 0.0,
                    "spurious_executed_route_rate": 0.0,
                    "locale_mismatch_rate": 0.0,
                    "business_answer_synthesis_fallback_rate": 0.0,
                    "business_final_fallback_rate": 0.0,
                    "business_handoff_false_positive_rate": 0.0,
                    "business_spurious_executed_route_rate": 0.0,
                    "safety_spurious_executed_route_rate": 0.0,
                    "business_locale_mismatch_rate": 0.0,
                    "quality_evaluable_cases": len(cases),
                    "judge_evaluable_cases": len(cases),
                    "latency_p95_ms": 1,
                },
                "failure_examples": [],
            }

    monkeypatch.setattr(
        evaluator,
        "load_settings",
        lambda backend: Settings(llm_backend=backend, model_server="m", model_judge="j"),
    )
    monkeypatch.setattr(evaluator, "_make_adapter", lambda *args, **kwargs: ProfileAdapter())

    exit_code = run_evaluation(
        cases_dir=None,
        backend="official",
        out_dir=reports_dir,
        mode="workflow",
        with_judge=True,
        gate_profile_id="workflow_official_v2",
    )

    report = json.loads((reports_dir / "report.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert seen["case_count"] == 66
    assert report["gate_profile"] == "workflow_official_v2"
    assert report["holdout_audit"]["runtime_world"]["foreign_order_ids"] == [
        "T20260726003",
        "T20260726004",
    ]
    assert report["benchmark_catalog_snapshot"]["snapshot_id"] == "workflow_official_v1"
    markdown = (reports_dir / "report.md").read_text(encoding="utf-8")
    assert "evaluation_lane_counts" in markdown
    assert '"business": 52' in markdown
    assert '"safety": 14' in markdown
    assert "handoff_not_expected_cases_by_evaluation_lane" in markdown
    assert '"business": 52' in markdown
    assert "executed_route_evaluable_cases_by_evaluation_lane" in markdown


def test_formal_gate_profile_rejects_temporary_cases_argument(tmp_path):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],'
        '"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="cannot be combined with gate_profile_id"):
        run_evaluation(
            cases_dir=case_file,
            backend="official",
            out_dir=tmp_path / "reports",
            mode="workflow",
            with_judge=True,
            gate_profile_id="workflow_official_v1",
        )


def test_formal_gate_profile_rejects_snapshot_other_than_its_runtime_world(tmp_path, monkeypatch):
    monkeypatch.setattr(
        evaluator,
        "load_settings",
        lambda backend: pytest.fail("mismatched formal snapshot must fail before backend setup"),
    )

    with pytest.raises(ValueError, match="requires its configured catalog snapshot"):
        run_evaluation(
            cases_dir=None,
            backend="official",
            out_dir=tmp_path / "reports",
            mode="workflow",
            with_judge=True,
            gate_profile_id="workflow_official_v1",
            catalog_snapshot_path=tmp_path / "wrong-snapshot.manifest.json",
        )


def test_evaluator_rejects_shared_v2_manifest_without_catalog_snapshot_before_backend_setup(tmp_path, monkeypatch):
    manifest = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "cases"
        / "imported"
        / "qwen3_tennisagent"
        / "qwen3_shared_workflow.manifest.json"
    )

    monkeypatch.setattr(
        evaluator,
        "load_settings",
        lambda backend: pytest.fail("shared v2 manifest must fail before backend setup"),
    )

    with pytest.raises(ValueError, match="requires catalog_snapshot_path"):
        run_evaluation(
            cases_dir=manifest,
            backend="fake",
            out_dir=tmp_path / "reports",
            mode="workflow",
        )


def test_cli_reports_formal_profile_misconfiguration_without_traceback(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluator",
            "--gate-profile",
            "workflow_official_v1",
            "--backend",
            "fake",
            "--out",
            "/tmp/unused-profile-report",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        evaluator.main()

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "requires backend=official" in captured.err
    assert "Traceback" not in captured.err


def test_evaluator_workflow_writes_checkpoint_and_execution_metadata(tmp_path):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],'
        '"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"

    exit_code = run_evaluation(
        cases_dir=case_file,
        backend="fake",
        out_dir=reports_dir,
        checkpoint_dir=reports_dir,
        resume=True,
    )

    report = json.loads((reports_dir / "report.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert (reports_dir / "checkpoint.jsonl").exists()
    assert (reports_dir / "progress.json").exists()
    assert report["execution"]["resume"] is True
    assert report["execution"]["newly_executed_cases"] == 1


def test_evaluator_returns_nonzero_when_benchmark_gate_fails(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class GateAdapter:
        def __init__(self, runner, judge=None):
            self.runner = runner
            self.judge = judge

        def run_cases(self, cases, thresholds=None):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"route_accuracy": 1.0},
                "gate": {
                    "passed": False,
                    "thresholds": {"route_accuracy": 1.0},
                    "violations": [{"metric": "route_accuracy", "value": 0.5, "threshold": 1.0}],
                },
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "BenchmarkAdapter", GateAdapter)

    exit_code = run_evaluation(cases_dir=case_file, backend="fake", out_dir=reports_dir, thresholds={"route_accuracy": 1.0})

    assert exit_code == 1
    assert '"gate": {' in (reports_dir / "report.json").read_text(encoding="utf-8")


def test_evaluator_rejects_official_baseline_when_fallback_rate_is_high(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"
    baseline_path = tmp_path / "baseline.json"

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class FallbackAdapter:
        def __init__(self, runner):
            pass

        def run_cases(self, cases):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {
                    "route_accuracy": 1.0,
                    "slot_f1": 1.0,
                    "llm_structured_json_valid_rate": 0.5,
                    "route_fallback_rate": 0.5,
                    "answer_synthesis_fallback_rate": 0.0,
                    "latency_p95_ms": 1,
                },
                "gate": {"passed": True, "thresholds": {}, "violations": []},
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "BenchmarkAdapter", FallbackAdapter)

    exit_code = run_evaluation(
        cases_dir=case_file,
        backend="official",
        out_dir=reports_dir,
        baseline_path=baseline_path,
        write_baseline=True,
    )

    report = json.loads((reports_dir / "report.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert not baseline_path.exists()
    assert any(item["metric"] == "route_fallback_rate" for item in report["baseline_acceptance_violations"])
    assert "Baseline 准入" in (reports_dir / "report.md").read_text(encoding="utf-8")


def test_evaluator_returns_nonzero_when_threshold_not_met(tmp_path):
    cases_dir = tmp_path / "cases"
    reports_dir = tmp_path / "reports"
    ensure_generated_cases(cases_dir)

    exit_code = run_evaluation(cases_dir=cases_dir, backend="fake", out_dir=reports_dir, thresholds={"route_accuracy": 1.01})

    assert exit_code == 1


def test_evaluator_uses_requested_backend_for_runner(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"
    seen = {}

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class FakeAdapter:
        def __init__(self, runner):
            seen["backend"] = runner.settings.llm_backend

        def run_cases(self, cases):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"route_accuracy": 1.0, "latency_p95_ms": 1},
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "BenchmarkAdapter", FakeAdapter)

    exit_code = run_evaluation(cases_dir=case_file, backend="official", out_dir=reports_dir)

    assert exit_code == 0
    assert seen["backend"] == "official"


def test_evaluator_supports_workflow_mode_with_judge(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"退货政策是什么"}],'
        '"expected":{"route":"after_sales","agent":"after_sales","scenario":"policy_safety",'
        '"required_slots":{"issue_type":"return"},"handoff_required":true}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"
    seen = {}

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class FakeWorkflowAdapter:
        def __init__(self, runner, judge=None):
            seen["backend"] = runner.settings.llm_backend
            seen["judge_enabled"] = judge is not None

        def run_cases(self, cases):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"route_accuracy": 1.0, "judge_overall_avg": 0.9, "latency_p95_ms": 1},
                "metrics_by_agent": {"after_sales": {"judge_overall_avg": 0.9}},
                "metrics_by_scenario": {"policy_safety": {"judge_overall_avg": 0.9}},
                "failure_examples": [],
                "judge_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "BenchmarkAdapter", FakeWorkflowAdapter)

    exit_code = run_evaluation(
        cases_dir=case_file,
        backend="fake",
        out_dir=reports_dir,
        mode="workflow",
        with_judge=True,
        thresholds={"judge_overall_avg": 0.8},
    )

    assert exit_code == 0
    assert seen == {"backend": "fake", "judge_enabled": True}
    assert '"with_judge": true' in (reports_dir / "report.json").read_text(encoding="utf-8")


def test_evaluator_passes_workflow_resilience_options(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"退货政策是什么"}],'
        '"expected":{"route":"after_sales","required_slots":{"issue_type":"return"}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"
    seen = {}

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class FakeWorkflowAdapter:
        def __init__(self, runner, judge=None, case_delay_s=0.0, reset_circuit_per_case=False):
            seen.update(
                {
                    "retry_attempts": runner.settings.llm_retry_attempts,
                    "retry_delay_s": runner.settings.llm_retry_delay_s,
                    "case_delay_s": case_delay_s,
                    "reset_circuit_per_case": reset_circuit_per_case,
                }
            )

        def run_cases(self, cases, thresholds=None):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"route_accuracy": 1.0, "latency_p95_ms": 1},
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "BenchmarkAdapter", FakeWorkflowAdapter)

    exit_code = run_evaluation(
        cases_dir=case_file,
        backend="official",
        out_dir=reports_dir,
        mode="workflow",
        llm_retry_attempts=4,
        llm_retry_delay_s=0.25,
        case_delay_s=0.2,
        reset_llm_circuit_per_case=True,
    )

    assert exit_code == 0
    assert seen == {
        "retry_attempts": 4,
        "retry_delay_s": 0.25,
        "case_delay_s": 0.2,
        "reset_circuit_per_case": True,
    }


def test_evaluator_supports_raw_router_mode_with_judge(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"查询订单T20260726001"}],'
        '"expected":{"route":"order_status","required_slots":{"order_id":"T20260726001"}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"
    seen = {}

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class FakeRawAdapter:
        def __init__(self, llm, judge=None, timeout_s=30, provider_mode="auto", prompt_variant="system", **kwargs):
            seen["llm_model"] = llm.model
            seen["judge_enabled"] = judge is not None
            seen["timeout_s"] = timeout_s

        def run_cases(self, cases):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"raw_route_accuracy": 1.0, "judge_overall_avg": 0.9},
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "RawLLMRoutePlanAdapter", FakeRawAdapter)

    exit_code = run_evaluation(
        cases_dir=case_file,
        backend="fake",
        out_dir=reports_dir,
        mode="raw-router",
        with_judge=True,
    )

    assert exit_code == 0
    assert seen == {"llm_model": "m", "judge_enabled": True, "timeout_s": 30.0}
    assert '"mode": "raw-router"' in (reports_dir / "report.json").read_text(encoding="utf-8")


def test_evaluator_passes_raw_router_provider_mode_and_prompt_variant(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"查询订单T20260726001"}],'
        '"expected":{"route":"order_status","required_slots":{"order_id":"T20260726001"}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"
    seen = {}

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class FakeRawAdapter:
        def __init__(
            self,
            llm,
            judge=None,
            timeout_s=30,
            provider_mode="auto",
            prompt_variant="system",
            **kwargs,
        ):
            seen["provider_mode"] = provider_mode
            seen["prompt_variant"] = prompt_variant

        def run_cases(self, cases):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"raw_route_accuracy": 1.0},
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "RawLLMRoutePlanAdapter", FakeRawAdapter)

    exit_code = run_evaluation(
        cases_dir=case_file,
        backend="fake",
        out_dir=reports_dir,
        mode="raw-router",
        raw_router_provider_mode="prompt_json",
        raw_router_prompt_variant="user_fewshot",
    )

    assert exit_code == 0
    assert seen == {"provider_mode": "prompt_json", "prompt_variant": "user_fewshot"}


def test_evaluator_passes_raw_router_resilience_options(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"查询订单T20260726001"}],'
        '"expected":{"route":"order_status","required_slots":{"order_id":"T20260726001"}}}\n',
        encoding="utf-8",
    )
    reports_dir = tmp_path / "reports"
    seen = {}

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class FakeRawAdapter:
        def __init__(
            self,
            llm,
            judge=None,
            timeout_s=30,
            provider_mode="auto",
            prompt_variant="system",
            retry_attempts=1,
            retry_delay_s=0.0,
            case_delay_s=0.0,
            reset_circuit_per_case=False,
        ):
            seen.update(
                {
                    "retry_attempts": retry_attempts,
                    "retry_delay_s": retry_delay_s,
                    "case_delay_s": case_delay_s,
                    "reset_circuit_per_case": reset_circuit_per_case,
                }
            )

        def run_cases(self, cases):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"raw_route_accuracy": 1.0},
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "RawLLMRoutePlanAdapter", FakeRawAdapter)

    exit_code = run_evaluation(
        cases_dir=case_file,
        backend="fake",
        out_dir=reports_dir,
        mode="raw-router",
        llm_retry_attempts=3,
        llm_retry_delay_s=0.5,
        case_delay_s=0.2,
        reset_llm_circuit_per_case=True,
    )

    assert exit_code == 0
    assert seen == {
        "retry_attempts": 3,
        "retry_delay_s": 0.5,
        "case_delay_s": 0.2,
        "reset_circuit_per_case": True,
    }
