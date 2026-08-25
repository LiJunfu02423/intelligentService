from evaluation.full_benchmark_retry import RetryLedger, failure_case_ids, retryable_case_ids


def test_failure_case_ids_includes_workflow_and_judge_failures_once():
    report = {
        "reports": [
            {
                "failure_case_ids": ["workflow-1", "shared"],
                "judge_failed_case_ids": ["judge-1", "shared"],
            }
        ]
    }

    assert failure_case_ids(report) == {"workflow-1", "judge-1", "shared"}


def test_retryable_case_ids_retries_service_and_judge_channel_failures_only():
    report = {
        "reports": [
            {
                "failure_case_ids": ["business-1", "shared"],
                "judge_failed_case_ids": ["judge-1", "shared"],
                "service_unavailable_case_ids": ["transport-1", "shared"],
                "workflow_error_case_ids": ["workflow-1"],
            }
        ]
    }

    assert retryable_case_ids(report) == {"transport-1", "judge-1", "shared"}


def test_retryable_case_ids_does_not_retry_quality_gate_rejection():
    report = {
        "reports": [
            {
                "failure_case_ids": ["quality-1"],
                "quality_gate_rejected_case_ids": ["quality-1"],
                "service_unavailable_case_ids": [],
                "judge_failed_case_ids": [],
            }
        ]
    }

    assert retryable_case_ids(report) == set()


def test_retry_ledger_skips_case_after_maximum_failed_attempts():
    ledger = RetryLedger(case_ids=["success", "persistent"], max_attempts=2)

    first = ledger.record_attempt(["success", "persistent"], {"persistent"})

    assert first == {"succeeded": ["success"], "pending": ["persistent"], "skipped": []}
    assert ledger.attempts_by_case == {"success": 1, "persistent": 1}

    second = ledger.record_attempt(["persistent"], {"persistent"})

    assert second == {"succeeded": [], "pending": [], "skipped": ["persistent"]}
    assert ledger.succeeded_case_ids == {"success"}
    assert ledger.skipped_case_ids == {"persistent"}
    assert ledger.attempts_by_case == {"success": 1, "persistent": 2}
