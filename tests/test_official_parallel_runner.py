import inspect
import json

from scripts.run_official_parallel import (
    _bounded_worker_count,
    _load_resume_results,
    _should_retry_record,
    run_parallel,
)


def test_parallel_runner_caps_workers_at_fifty_and_case_count():
    assert _bounded_worker_count(1, 17) == 1
    assert _bounded_worker_count(50, 60) == 50
    assert _bounded_worker_count(80, 60) == 50
    assert _bounded_worker_count(10, 0) == 0


def test_parallel_runner_defaults_to_ten_attempts():
    assert inspect.signature(run_parallel).parameters["max_attempts"].default == 10


def test_parallel_runner_reuses_only_terminal_results_from_resume_directory(tmp_path):
    result_path = tmp_path / "workers" / "done" / "result.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps(
            {
                "case_id": "done",
                "attempt_count": 1,
                "final_record": {
                    "case_id": "done",
                    "error_class": None,
                    "judge_score": {
                        "groundedness": 0.9,
                        "policy_safety": 0.9,
                        "handoff_correctness": 0.9,
                        "memory_correctness": 0.9,
                        "answer_usefulness": 0.9,
                        "overall": 0.9,
                        "reason": "ok",
                        "judge_failed": False,
                    },
                },
                "attempts": [],
            }
        )
    )

    resumed = _load_resume_results(tmp_path, {"done", "pending"})

    assert list(resumed) == ["done"]
    assert resumed["done"]["final_record"]["case_id"] == "done"
    assert resumed["done"]["final_record"]["judge_score"].overall == 0.9


def test_parallel_runner_retries_only_channel_or_judge_failures():
    assert _should_retry_record({"error_class": "service_unavailable"}) is True
    assert _should_retry_record({"judge_score": {"judge_failed": True}}) is True
    assert _should_retry_record({"error_class": "quality_gate_rejected"}) is False
    assert _should_retry_record({"business_passed": False, "error_class": None}) is False
