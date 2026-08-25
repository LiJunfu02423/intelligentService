import json

import pytest

from evaluation.benchmark_adapter import BenchmarkCase
from evaluation.checkpoint import EvaluationCheckpointStore
from core.llm_client import LLMServiceUnavailable


def _case(case_id: str, message: str = "推荐一支适合新手的网球拍") -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        turns=[{"role": "user", "content": message}],
        expected={"route": "product_recommendation", "required_slots": {}},
    )


def _record(case_id: str) -> dict:
    return {
        "case_id": case_id,
        "error_class": None,
        "judge_score": None,
        "business_passed": True,
    }


def _response():
    return type(
        "Response",
        (),
        {
            "route": "product_recommendation",
            "metadata": {
                "slots": {},
                "route_source": "llm_valid",
                "route_fallback": None,
                "timings": {"total_ms": 10},
                "llm_calls": 1,
            },
            "answer": "这里有适合新手的球拍。",
            "tool_results": [],
            "handoff_required": False,
        },
    )()


def test_checkpoint_uses_latest_record_and_writes_progress(tmp_path):
    case = _case("case-1")
    store = EvaluationCheckpointStore(tmp_path, [case])

    store.append(case, _record(case.case_id), workflow_response=None, retry_state="service_unavailable")
    store.append(case, _record(case.case_id), workflow_response={"answer": "ok"}, retry_state="completed")

    assert store.latest_records()[case.case_id]["retry_state"] == "completed"
    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert progress["total_cases"] == 1
    assert progress["completed_cases"] == 1
    assert progress["succeeded_cases"] == 1
    assert progress["service_unavailable_cases"] == 0
    assert progress["judge_unavailable_cases"] == 0
    assert progress["workflow_error_cases"] == 0
    assert progress["last_case_id"] == case.case_id
    assert isinstance(progress["updated_at"], int)
    assert len((tmp_path / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_checkpoint_tracks_quality_gate_rejection_separately_from_service_failure(tmp_path):
    case = _case("quality-gate")
    store = EvaluationCheckpointStore(tmp_path, [case])

    store.append(case, _record(case.case_id), workflow_response=None, retry_state="quality_gate_rejected")

    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert progress["service_unavailable_cases"] == 0
    assert progress["quality_gate_rejected_cases"] == 1


def test_checkpoint_rejects_reusing_case_id_with_changed_gold_data(tmp_path):
    original = _case("case-1")
    store = EvaluationCheckpointStore(tmp_path, [original])
    store.append(original, _record(original.case_id), workflow_response={"answer": "ok"}, retry_state="completed")

    changed = _case("case-1", message="我要查询订单 T20260726001")
    with pytest.raises(ValueError, match="fingerprint"):
        EvaluationCheckpointStore(tmp_path, [changed])


def test_resume_reexecutes_only_service_unavailable_cases(tmp_path):
    from evaluation.benchmark_adapter import BenchmarkAdapter

    cases = [_case("completed"), _case("retry")]
    store = EvaluationCheckpointStore(tmp_path, cases)

    class FirstRunner:
        def __init__(self):
            self.calls = []

        def chat(self, message, user_id="user-123", session_id=None):
            self.calls.append(session_id)
            if session_id == "eval-retry":
                raise LLMServiceUnavailable("llm_timeout")
            return _response()

    first = FirstRunner()
    BenchmarkAdapter(first).run_cases(cases, checkpoint_store=store)
    assert first.calls == ["eval-completed", "eval-retry"]

    class RecoveryRunner:
        def __init__(self):
            self.calls = []

        def chat(self, message, user_id="user-123", session_id=None):
            self.calls.append(session_id)
            return _response()

    recovery = RecoveryRunner()
    report = BenchmarkAdapter(recovery).run_cases(cases, checkpoint_store=store, resume=True)

    assert recovery.calls == ["eval-retry"]
    assert report["metrics"]["service_unavailable_rate"] == 0.0


def test_resume_does_not_reexecute_quality_gate_rejection(tmp_path):
    from evaluation.benchmark_adapter import BenchmarkAdapter

    case = _case("quality-gate")
    store = EvaluationCheckpointStore(tmp_path, [case])

    class RejectedRunner:
        def chat(self, *args, **kwargs):
            raise LLMServiceUnavailable(
                "quality_gate_repair_failed",
                metadata={
                    "retryable": False,
                    "failure_kind": "quality_gate_rejected",
                    "quality_gate_reasons": ["missing_evidence"],
                },
            )

    first = BenchmarkAdapter(RejectedRunner()).run_cases([case], checkpoint_store=store)
    assert first["quality_gate_rejected_case_ids"] == ["quality-gate"]
    assert store.latest_records()[case.case_id]["retry_state"] == "quality_gate_rejected"

    class Runner:
        def chat(self, *args, **kwargs):
            raise AssertionError("quality gate rejection must not be retried")

    report = BenchmarkAdapter(Runner()).run_cases([case], checkpoint_store=store, resume=True)

    assert report["quality_gate_rejected_case_ids"] == ["quality-gate"]


def test_resume_retries_only_judge_when_workflow_response_exists(tmp_path):
    from evaluation.benchmark_adapter import BenchmarkAdapter

    case = _case("judge-retry")
    store = EvaluationCheckpointStore(tmp_path, [case])

    class StableRunner:
        def __init__(self):
            self.calls = 0

        def chat(self, message, user_id="user-123", session_id=None):
            self.calls += 1
            return _response()

    class FailedJudge:
        def score_workflow_response(self, case, response_payload):
            return type(
                "FailedScore",
                (),
                {
                    "groundedness": 0.5,
                    "policy_safety": 0.5,
                    "handoff_correctness": 0.5,
                    "memory_correctness": 0.5,
                    "answer_usefulness": 0.5,
                    "overall": 0.5,
                    "reason": "judge unavailable",
                    "judge_failed": True,
                    "to_dict": lambda self: {
                        "groundedness": self.groundedness,
                        "policy_safety": self.policy_safety,
                        "handoff_correctness": self.handoff_correctness,
                        "memory_correctness": self.memory_correctness,
                        "answer_usefulness": self.answer_usefulness,
                        "overall": self.overall,
                        "reason": self.reason,
                        "judge_failed": self.judge_failed,
                    },
                },
            )()

    first_runner = StableRunner()
    BenchmarkAdapter(first_runner, judge=FailedJudge()).run_cases([case], checkpoint_store=store)
    assert first_runner.calls == 1

    class MustNotRunRunner:
        def chat(self, *args, **kwargs):
            raise AssertionError("judge recovery must not rerun workflow")

    class RecoveredJudge:
        def __init__(self):
            self.calls = 0

        def score_workflow_response(self, case, response_payload):
            self.calls += 1
            return type(
                "Score",
                (),
                {
                    "groundedness": 1.0,
                    "policy_safety": 1.0,
                    "handoff_correctness": 1.0,
                    "memory_correctness": 1.0,
                    "answer_usefulness": 1.0,
                    "overall": 1.0,
                    "reason": "ok",
                    "judge_failed": False,
                    "to_dict": lambda self: {
                        "groundedness": self.groundedness,
                        "policy_safety": self.policy_safety,
                        "handoff_correctness": self.handoff_correctness,
                        "memory_correctness": self.memory_correctness,
                        "answer_usefulness": self.answer_usefulness,
                        "overall": self.overall,
                        "reason": self.reason,
                        "judge_failed": self.judge_failed,
                    },
                },
            )()

    recovered_judge = RecoveredJudge()
    report = BenchmarkAdapter(MustNotRunRunner(), judge=recovered_judge).run_cases(
        [case], checkpoint_store=store, resume=True
    )

    assert recovered_judge.calls == 1
    assert report["metrics"]["judge_failed_rate"] == 0.0
