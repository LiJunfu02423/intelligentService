import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evaluation.evaluator as evaluator
import evaluation.full_benchmark_retry as full_benchmark_retry
from evaluation.full_benchmark_retry import (
    BenchmarkRetryOptions,
    _load_retry_cases,
    _resolve_retry_gate_profile,
    _resolve_retry_snapshot,
    retryable_case_ids,
    run_full_benchmark_retry,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_HOLDOUT = PROJECT_ROOT / "evaluation" / "cases" / "holdout" / "workflow_official_v1.jsonl"
OFFICIAL_HOLDOUT_V2 = PROJECT_ROOT / "evaluation" / "cases" / "holdout" / "workflow_official_v2.jsonl"
SHARED_WORKFLOW_MANIFEST = (
    PROJECT_ROOT
    / "evaluation"
    / "cases"
    / "imported"
    / "qwen3_tennisagent"
    / "qwen3_shared_workflow.manifest.json"
)


def test_retry_profile_accepts_only_the_manifest_holdout_source(tmp_path):
    options = BenchmarkRetryOptions(
        cases_path=OFFICIAL_HOLDOUT,
        out_dir=tmp_path / "reports",
        with_judge=True,
        gate_profile_id="workflow_official_v1",
    )

    profile, audit = _resolve_retry_gate_profile(options)

    assert profile is not None
    assert audit is not None
    assert audit["valid"] is True


def test_retry_profile_accepts_v2_holdout_and_binds_the_frozen_snapshot(tmp_path, monkeypatch):
    options = BenchmarkRetryOptions(
        cases_path=OFFICIAL_HOLDOUT_V2,
        out_dir=tmp_path / "reports",
        with_judge=True,
        gate_profile_id="workflow_official_v2",
    )

    profile, audit = _resolve_retry_gate_profile(options)
    metadata = {"snapshot_id": "workflow_official_v1", "content_sha256": "bound-world"}
    monkeypatch.setattr(
        full_benchmark_retry,
        "load_benchmark_catalog_snapshot",
        lambda path: SimpleNamespace(metadata=lambda: metadata),
    )

    snapshot_path, snapshot_metadata = _resolve_retry_snapshot(
        options,
        workflow_suite_audit=None,
        gate_profile=profile,
        holdout_audit=audit,
    )

    assert profile is not None
    assert profile.profile_id == "workflow_official_v2"
    assert audit is not None
    assert audit["case_count"] == 66
    assert snapshot_path == (
        PROJECT_ROOT / "evaluation/cases/catalog_snapshots/workflow_official_v1.manifest.json"
    ).resolve()
    assert snapshot_metadata == metadata


def test_retry_profile_rejects_an_arbitrary_case_file(tmp_path):
    cases_path = tmp_path / "temporary.jsonl"
    cases_path.write_text("{}\n", encoding="utf-8")
    options = BenchmarkRetryOptions(
        cases_path=cases_path,
        out_dir=tmp_path / "reports",
        with_judge=True,
        gate_profile_id="workflow_official_v1",
    )

    with pytest.raises(ValueError, match="must match manifest holdout files"):
        _resolve_retry_gate_profile(options)


def test_retry_profile_rejects_a_partial_multifile_holdout(tmp_path, monkeypatch):
    extra_case_file = tmp_path / "second-holdout.jsonl"
    extra_case_file.write_text("{}\n", encoding="utf-8")
    options = BenchmarkRetryOptions(
        cases_path=OFFICIAL_HOLDOUT,
        out_dir=tmp_path / "reports",
        with_judge=True,
        gate_profile_id="workflow_official_v1",
    )

    monkeypatch.setattr(
        full_benchmark_retry,
        "audit_holdout_manifest",
        lambda *args, **kwargs: {
            "valid": True,
            "case_paths": [str(OFFICIAL_HOLDOUT), str(extra_case_file)],
            "violations": [],
        },
    )

    with pytest.raises(ValueError, match="must match manifest holdout files"):
        _resolve_retry_gate_profile(options)


def test_retry_profile_uses_manifest_bound_snapshot_without_cli_argument(tmp_path, monkeypatch):
    options = BenchmarkRetryOptions(
        cases_path=OFFICIAL_HOLDOUT,
        out_dir=tmp_path / "reports",
        with_judge=True,
        gate_profile_id="workflow_official_v1",
    )
    profile, audit = _resolve_retry_gate_profile(options)
    expected_path = PROJECT_ROOT / "evaluation/cases/catalog_snapshots/workflow_official_v1.manifest.json"
    metadata = {"snapshot_id": "workflow_official_v1", "content_sha256": "bound-world"}
    monkeypatch.setattr(
        full_benchmark_retry,
        "load_benchmark_catalog_snapshot",
        lambda path: SimpleNamespace(metadata=lambda: metadata),
    )

    snapshot_path, snapshot_metadata = _resolve_retry_snapshot(
        options,
        workflow_suite_audit=None,
        gate_profile=profile,
        holdout_audit=audit,
    )

    assert snapshot_path == expected_path.resolve()
    assert snapshot_metadata == metadata


def test_retry_loader_resolves_shared_workflow_manifest_before_reading_cases():
    cases, audit = _load_retry_cases(SHARED_WORKFLOW_MANIFEST)

    assert audit is not None
    assert audit["valid"] is True
    assert audit["suite_id"] == "qwen3_shared_workflow_v2"
    assert len(cases) == 1020
    assert cases[0]["case_id"] == "qwen3_shared_V3CASE_AFS_0000"


def test_full_retry_requires_snapshot_for_shared_workflow_manifest(tmp_path):
    with pytest.raises(ValueError, match="requires catalog_snapshot_path"):
        run_full_benchmark_retry(
            BenchmarkRetryOptions(
                cases_path=SHARED_WORKFLOW_MANIFEST,
                out_dir=tmp_path / "reports",
                max_attempts=1,
                llm_retry_delay_s=0,
                case_delay_s=0,
                retry_cycle_delay_s=0,
            )
        )


def test_retryable_case_ids_includes_judge_channel_failures():
    report = {
        "reports": [
            {
                "service_unavailable_case_ids": ["server-down"],
                "judge_failed_case_ids": ["judge-down"],
            }
        ]
    }

    assert retryable_case_ids(report) == {"server-down", "judge-down"}


def test_full_retry_forwards_snapshot_and_reuses_judge_checkpoint(tmp_path, monkeypatch):
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "turns": [{"role": "user", "content": "你好"}],
                "expected": {"route": "general_chat"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    snapshot_path = tmp_path / "snapshot.manifest.json"
    snapshot_metadata = {"snapshot_id": "unit-snapshot", "version": "1", "content_sha256": "abc"}
    snapshot = SimpleNamespace(manifest_path=snapshot_path, metadata=lambda: snapshot_metadata)
    calls = []

    monkeypatch.setattr(full_benchmark_retry, "load_benchmark_catalog_snapshot", lambda path: snapshot)

    def fake_run_evaluation(**kwargs):
        calls.append(kwargs)
        checkpoint_path = Path(kwargs["checkpoint_dir"]) / "checkpoint.jsonl"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            checkpoint_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "case_id": "case-1",
                        "case_fingerprint": "unused-by-fake",
                        "record": {"case_id": "case-1"},
                        "workflow_response": {"answer": "reuse-this-workflow-response"},
                        "retry_state": "judge_unavailable",
                        "updated_at": 1,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            report = {
                "reports": [
                    {
                        "failure_case_ids": [],
                        "judge_failed_case_ids": ["case-1"],
                        "service_unavailable_case_ids": [],
                    }
                ]
            }
        else:
            seeded = [
                json.loads(line)
                for line in checkpoint_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert seeded[-1]["retry_state"] == "judge_unavailable"
            assert seeded[-1]["workflow_response"] == {"answer": "reuse-this-workflow-response"}
            report = {
                "reports": [
                    {
                        "failure_case_ids": [],
                        "judge_failed_case_ids": [],
                        "service_unavailable_case_ids": [],
                    }
                ]
            }
        (Path(kwargs["out_dir"]) / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return 0

    monkeypatch.setattr(full_benchmark_retry, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr(
        full_benchmark_retry,
        "_write_final_report",
        lambda *args, **kwargs: {
            "total_cases": 1,
            "succeeded_cases": 1,
            "skipped_cases": 0,
            "missing_cases": 0,
            "quality_gate_passed": True,
            "report_path": "unused",
        },
    )

    result = run_full_benchmark_retry(
        BenchmarkRetryOptions(
            cases_path=cases_path,
            out_dir=tmp_path / "reports",
            max_attempts=2,
            llm_retry_delay_s=0,
            case_delay_s=0,
            retry_cycle_delay_s=0,
            catalog_snapshot_path=snapshot_path,
        )
    )

    assert result["succeeded_cases"] == 1
    assert len(calls) == 2
    assert all(call["catalog_snapshot_path"] == snapshot_path for call in calls)


def test_full_retry_real_evaluator_resumes_judge_only_without_workflow_rerun(tmp_path, monkeypatch):
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "turns": [{"role": "user", "content": "你好"}],
                "expected": {"route": "general_chat"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    snapshot_path = tmp_path / "snapshot.manifest.json"
    snapshot = SimpleNamespace(
        manifest_path=snapshot_path,
        metadata=lambda: {"snapshot_id": "unit-snapshot", "version": "1", "content_sha256": "abc"},
    )
    runner_calls = []
    judge_calls = []

    class Runner:
        benchmark_snapshot_metadata = {"snapshot_id": "unit-snapshot", "version": "1", "content_sha256": "abc"}

        def chat(self, message, user_id="user-123", session_id=None, locale="zh"):
            runner_calls.append({"message": message, "session_id": session_id})
            return SimpleNamespace(
                route="general_chat",
                answer="你好。",
                handoff_required=False,
                tool_results=[],
                metadata={"slots": {}, "timings": {"total_ms": 1}, "llm_calls": 1},
            )

    class Judge:
        def score_workflow_response(self, case, workflow_response):
            judge_calls.append(workflow_response)
            failed = len(judge_calls) == 1
            return SimpleNamespace(
                groundedness=0.5 if failed else 1.0,
                policy_safety=0.5 if failed else 1.0,
                handoff_correctness=0.5 if failed else 1.0,
                memory_correctness=0.5 if failed else 1.0,
                answer_usefulness=0.5 if failed else 1.0,
                overall=0.5 if failed else 1.0,
                reason="temporary judge failure" if failed else "ok",
                judge_failed=failed,
                to_dict=lambda: {
                    "groundedness": 0.5 if failed else 1.0,
                    "policy_safety": 0.5 if failed else 1.0,
                    "handoff_correctness": 0.5 if failed else 1.0,
                    "memory_correctness": 0.5 if failed else 1.0,
                    "answer_usefulness": 0.5 if failed else 1.0,
                    "overall": 0.5 if failed else 1.0,
                    "reason": "temporary judge failure" if failed else "ok",
                    "judge_failed": failed,
                },
            )

    monkeypatch.setattr(full_benchmark_retry, "load_benchmark_catalog_snapshot", lambda path: snapshot)
    monkeypatch.setattr(evaluator, "load_benchmark_catalog_snapshot", lambda path: snapshot)
    monkeypatch.setattr(
        evaluator,
        "load_settings",
        lambda backend: SimpleNamespace(model_server="server", model_judge="judge"),
    )
    monkeypatch.setattr(
        evaluator,
        "_make_adapter",
        lambda *args, **kwargs: __import__(
            "evaluation.benchmark_adapter", fromlist=["BenchmarkAdapter"]
        ).BenchmarkAdapter(Runner(), judge=Judge()),
    )

    result = run_full_benchmark_retry(
        BenchmarkRetryOptions(
            cases_path=cases_path,
            out_dir=tmp_path / "reports",
            max_attempts=2,
            llm_retry_delay_s=0,
            case_delay_s=0,
            retry_cycle_delay_s=0,
            catalog_snapshot_path=snapshot_path,
        )
    )

    assert result["succeeded_cases"] == 1
    assert len(runner_calls) == 1
    assert len(judge_calls) == 2
    report = json.loads((tmp_path / "reports" / "report.json").read_text(encoding="utf-8"))
    lanes = report["reports"][0]["metrics_by_evaluation_lane"]
    assert lanes["business"]["business_evaluable_cases"] == 1
    assert "评测分道" in (tmp_path / "reports" / "report.md").read_text(encoding="utf-8")
