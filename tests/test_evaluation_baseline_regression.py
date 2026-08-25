import json

from core.config import Settings
import evaluation.evaluator as evaluator
from evaluation.baseline import detect_regressions


def test_detect_regressions_flags_metric_drop_over_threshold():
    baseline = {
        "reports": [
            {
                "case_file": "route.jsonl",
                "metrics": {
                    "raw_route_accuracy": 0.96,
                    "raw_slot_f1": 0.91,
                    "judge_overall_avg": 0.82,
                },
            }
        ]
    }
    current = {
        "reports": [
            {
                "case_file": "route.jsonl",
                "metrics": {
                    "raw_route_accuracy": 0.90,
                    "raw_slot_f1": 0.89,
                    "judge_overall_avg": 0.82,
                },
            }
        ]
    }

    regressions = detect_regressions(current, baseline, relative_tolerance=0.05)

    assert regressions == [
        {
            "case_file": "route.jsonl",
            "metric": "raw_route_accuracy",
            "baseline": 0.96,
            "current": 0.90,
            "relative_drop": 0.0625,
        }
    ]


def test_detect_regressions_ignores_missing_baseline_metrics():
    current = {"reports": [{"case_file": "route.jsonl", "metrics": {"raw_route_accuracy": 0.9}}]}

    assert detect_regressions(current, {"reports": []}, relative_tolerance=0.05) == []


def test_detect_regressions_matches_case_file_by_basename():
    baseline = {
        "reports": [
            {
                "case_file": "/old/run/cases/route.jsonl",
                "metrics": {"route_accuracy": 1.0},
            }
        ]
    }
    current = {
        "reports": [
            {
                "case_file": "/new/run/cases/route.jsonl",
                "metrics": {"route_accuracy": 0.9},
            }
        ]
    }

    regressions = detect_regressions(current, baseline, relative_tolerance=0.05)

    assert regressions == [
        {
            "case_file": "/new/run/cases/route.jsonl",
            "metric": "route_accuracy",
            "baseline": 1.0,
            "current": 0.9,
            "relative_drop": 0.1,
        }
    ]


def test_detect_regressions_flags_lower_is_better_metric_increase():
    baseline = {"reports": [{"case_file": "workflow.jsonl", "metrics": {"latency_p95_ms": 1000}}]}
    current = {"reports": [{"case_file": "workflow.jsonl", "metrics": {"latency_p95_ms": 1200}}]}

    regressions = detect_regressions(current, baseline, relative_tolerance=0.05)

    assert regressions == [
        {
            "case_file": "workflow.jsonl",
            "metric": "latency_p95_ms",
            "baseline": 1000,
            "current": 1200,
            "relative_increase": 0.2,
        }
    ]


def test_detect_regressions_understands_structured_protocol_metric_directions():
    baseline = {
        "reports": [
            {
                "case_file": "workflow.jsonl",
                "metrics": {
                    "structured_llm_schema_valid_rate": 1.0,
                    "structured_llm_compatibility_fallback_rate": 0.02,
                },
            }
        ]
    }
    current = {
        "reports": [
            {
                "case_file": "workflow.jsonl",
                "metrics": {
                    "structured_llm_schema_valid_rate": 0.9,
                    "structured_llm_compatibility_fallback_rate": 0.03,
                },
            }
        ]
    }

    regressions = detect_regressions(current, baseline, relative_tolerance=0.05)

    assert regressions == [
        {
            "case_file": "workflow.jsonl",
            "metric": "structured_llm_schema_valid_rate",
            "baseline": 1.0,
            "current": 0.9,
            "relative_drop": 0.1,
        },
        {
            "case_file": "workflow.jsonl",
            "metric": "structured_llm_compatibility_fallback_rate",
            "baseline": 0.02,
            "current": 0.03,
            "relative_increase": 0.5,
        },
    ]


def test_evaluator_returns_nonzero_and_reports_when_baseline_regresses(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "case_file": str(case_file),
                        "metrics": {"route_accuracy": 1.0, "latency_p95_ms": 10},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class RegressedAdapter:
        def __init__(self, runner):
            pass

        def run_cases(self, cases):
            return {
                "total_cases": len(cases),
                "passed_cases": 0,
                "failed_cases": len(cases),
                "metrics": {"route_accuracy": 0.90, "latency_p95_ms": 10},
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "BenchmarkAdapter", RegressedAdapter)

    exit_code = evaluator.run_evaluation(
        cases_dir=case_file,
        backend="fake",
        out_dir=tmp_path / "reports",
        baseline_path=baseline_path,
        regression_tolerance=0.05,
    )

    assert exit_code == 1
    report = json.loads((tmp_path / "reports" / "report.json").read_text(encoding="utf-8"))
    assert report["regressions"][0]["metric"] == "route_accuracy"
    assert "回归检测" in (tmp_path / "reports" / "report.md").read_text(encoding="utf-8")


def test_write_baseline_rejects_diagnostic_fake_evaluation(tmp_path, monkeypatch):
    case_file = tmp_path / "cases.jsonl"
    case_file.write_text(
        '{"case_id":"c1","turns":[{"role":"user","content":"你好"}],'
        '"expected":{"route":"general_chat","required_slots":{}}}\n',
        encoding="utf-8",
    )
    baseline_path = tmp_path / "baseline.json"

    def fake_load_settings(backend):
        return Settings(llm_backend=backend, model_server="m", model_judge="j")

    class DiagnosticAdapter:
        def __init__(self, runner):
            pass

        def run_cases(self, cases, thresholds=None, max_thresholds=None):
            return {
                "total_cases": len(cases),
                "passed_cases": len(cases),
                "failed_cases": 0,
                "metrics": {"route_accuracy": 1.0, "latency_p95_ms": 1},
                "failure_examples": [],
            }

    monkeypatch.setattr(evaluator, "load_settings", fake_load_settings)
    monkeypatch.setattr(evaluator, "BenchmarkAdapter", DiagnosticAdapter)

    exit_code = evaluator.run_evaluation(
        cases_dir=case_file,
        backend="fake",
        out_dir=tmp_path / "reports",
        baseline_path=baseline_path,
        write_baseline=True,
    )

    report = json.loads((tmp_path / "reports" / "report.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert not baseline_path.exists()
    assert any(item["reason"] == "formal_gate_profile_required" for item in report["baseline_acceptance_violations"])
