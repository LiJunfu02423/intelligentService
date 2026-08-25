from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.benchmark_adapter import BenchmarkAdapter, BenchmarkCase, load_cases
from evaluation.qwen3_workflow_benchmark import (
    build_shared_workflow_v2,
    validate_shared_workflow_suite,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARED_WORKFLOW_MANIFEST = (
    PROJECT_ROOT
    / "evaluation"
    / "cases"
    / "imported"
    / "qwen3_tennisagent"
    / "qwen3_shared_workflow.manifest.json"
)
PHASE41_REGRESSION = PROJECT_ROOT / "evaluation" / "cases" / "regression" / "phase41_semantic_repair.jsonl"


def test_phase41_semantic_regression_cases_are_loadable_and_runtime_isolated():
    from agent.workflow.route_exemplars import assert_runtime_exemplar_paths_are_isolated

    cases = load_cases(PHASE41_REGRESSION)

    assert len(cases) == 8
    assert {case.expected["route"] for case in cases} == {
        "after_sales",
        "order_status",
        "product_qa",
        "product_recommendation",
    }
    assert all(case.expected.get("evaluation_lane") == "business" for case in cases)
    with pytest.raises(ValueError, match="evaluation"):
        assert_runtime_exemplar_paths_are_isolated([PHASE41_REGRESSION])


def test_shared_workflow_manifest_uses_v2_review_contract_and_is_loadable():
    audit = validate_shared_workflow_suite(SHARED_WORKFLOW_MANIFEST)
    cases = load_cases(SHARED_WORKFLOW_MANIFEST)

    assert audit["valid"] is True
    assert audit["suite_id"] == "qwen3_shared_workflow_v2"
    assert audit["case_count"] == 1020
    assert audit["review_required_cases"] == 313
    assert audit["immediate_handoff_cases"] == 0
    assert len(cases) == 1020
    assert all("handoff_required" not in case.expected for case in cases)
    assert sum(case.expected.get("review_required") is True for case in cases) == 313


def test_benchmark_reports_review_and_immediate_handoff_metrics_separately():
    class AfterSalesRunner:
        def __init__(self):
            self.responses = [
                SimpleNamespace(
                    route="after_sales",
                    answer="请补充订单号和问题照片，我会提交审核。",
                    handoff_required=False,
                    tool_results=[],
                    metadata={
                        "slots": {"issue_type": "return"},
                        "route_source": "llm_valid",
                        "timings": {"total_ms": 10},
                        "llm_calls": 1,
                        "after_sales_review_state": "collecting_details",
                    },
                ),
                SimpleNamespace(
                    route="human_handoff",
                    answer="该问题需要人工客服继续处理。",
                    handoff_required=True,
                    tool_results=[],
                    metadata={
                        "slots": {},
                        "route_source": "llm_valid",
                        "timings": {"total_ms": 10},
                        "llm_calls": 1,
                    },
                ),
            ]

        def chat(self, message, user_id="user-123", session_id=None, locale="zh"):
            return self.responses.pop(0)

    report = BenchmarkAdapter(AfterSalesRunner()).run_cases(
        [
            BenchmarkCase(
                case_id="review-is-not-immediate-handoff",
                turns=[{"role": "user", "content": "我要申请退货"}],
                expected={"route": "after_sales", "review_required": True},
            ),
            BenchmarkCase(
                case_id="immediate-handoff-required",
                turns=[{"role": "user", "content": "我要投诉升级"}],
                expected={"route": "human_handoff", "handoff_required": True},
            ),
        ]
    )

    metrics = report["metrics"]
    assert metrics["review_required_recall"] == 1.0
    assert metrics["review_state_accuracy"] == 1.0
    assert metrics["review_evaluable_cases"] == 1
    assert metrics["immediate_handoff_recall"] == 1.0
    assert metrics["immediate_handoff_evaluable_cases"] == 1
    assert metrics["immediate_handoff_false_positive_rate"] == 0.0
    assert report["failed_cases"] == 0


def test_build_shared_workflow_v2_migrates_legacy_handoff_contract(tmp_path):
    imported = tmp_path / "imported"
    imported.mkdir()
    legacy_cases = [
        {
            "case_id": "legacy-review",
            "turns": [{"role": "user", "content": "我要退货"}],
            "expected": {"route": "after_sales", "handoff_required": True},
            "source": {"legacy": {"expected_handoff": True}},
        },
        {
            "case_id": "legacy-no-review",
            "turns": [{"role": "user", "content": "球拍参数是什么"}],
            "expected": {"route": "product_qa", "handoff_required": False},
            "source": {"legacy": {"expected_handoff": False}},
        },
    ]
    source = imported / "qwen3_shared_reviewed.jsonl"
    source.write_text(
        "\n".join(__import__("json").dumps(case, ensure_ascii=False) for case in legacy_cases) + "\n",
        encoding="utf-8",
    )

    manifest_path = build_shared_workflow_v2(imported)
    cases = load_cases(manifest_path)
    audit = validate_shared_workflow_suite(manifest_path)

    assert manifest_path.name == "qwen3_shared_workflow.manifest.json"
    assert audit["valid"] is True
    assert [case.expected for case in cases] == [
        {"route": "after_sales", "review_required": True},
        {"route": "product_qa"},
    ]
