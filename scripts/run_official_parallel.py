from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.benchmark_adapter import (  # noqa: E402
    _aggregate_records,
    _record_from_checkpoint,
    evaluate_benchmark_gate,
    load_cases,
)
from evaluation.evaluator import (  # noqa: E402
    OFFICIAL_BASELINE_MAX_THRESHOLDS,
    OFFICIAL_BASELINE_MIN_THRESHOLDS,
    run_evaluation,
)
from evaluation.phase45_quality_gate_gate import (  # noqa: E402
    evaluate_phase45_quality_gate,
    load_latest_checkpoint_records,
)
from scripts.run_official_v20_smoke import _configure_official_backend  # noqa: E402


_RETRYABLE_ERROR_CLASSES = {"service_unavailable", "judge_unavailable"}
_MAX_WORKERS = 50


def _bounded_worker_count(requested: int, case_count: int) -> int:
    if requested < 1:
        raise ValueError("max_workers must be >= 1")
    if case_count < 0:
        raise ValueError("case_count must be >= 0")
    return min(requested, _MAX_WORKERS, case_count)


def _should_retry_record(record: dict[str, Any]) -> bool:
    if record.get("error_class") in _RETRYABLE_ERROR_CLASSES:
        return True
    judge_score = record.get("judge_score")
    return isinstance(judge_score, dict) and judge_score.get("judge_failed") is True


def _safe_case_name(case_id: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_id).strip("._")
    return value or "case"


def _read_case_records(checkpoint_path: Path) -> list[dict[str, Any]]:
    if not checkpoint_path.exists():
        return []
    return [_record_from_checkpoint(record) for record in load_latest_checkpoint_records(checkpoint_path)]


def _load_resume_results(
    resume_from: Path | None,
    expected_case_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if resume_from is None:
        return {}
    workers_dir = Path(resume_from) / "workers"
    if not workers_dir.is_dir():
        return {}
    resumed: dict[str, dict[str, Any]] = {}
    for result_path in sorted(workers_dir.glob("*/result.json")):
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        case_id = payload.get("case_id")
        final_record = payload.get("final_record")
        if (
            not isinstance(case_id, str)
            or case_id not in expected_case_ids
            or not isinstance(final_record, dict)
            or final_record.get("case_id") != case_id
        ):
            continue
        payload["final_record"] = _record_from_checkpoint(final_record)
        resumed[case_id] = payload
    return resumed


def _run_case(
    *,
    case: dict[str, Any],
    worker_dir: Path,
    max_attempts: int,
    with_judge: bool,
    llm_retry_attempts: int,
    llm_retry_delay_s: float,
    case_delay_s: float,
    max_service_unavailable_rate: float,
    catalog_snapshot_path: Path | None,
) -> dict[str, Any]:
    case_id = str(case["case_id"])
    attempts: list[dict[str, Any]] = []
    worker_dir.mkdir(parents=True, exist_ok=True)
    case_path = worker_dir / "case.jsonl"
    case_path.write_text(json.dumps(case, ensure_ascii=False) + "\n", encoding="utf-8")

    for attempt in range(1, max_attempts + 1):
        attempt_dir = worker_dir / f"attempt-{attempt:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        started_at = time.time()
        run_error: str | None = None
        exit_code: int | None = None
        record: dict[str, Any] | None = None
        try:
            exit_code = run_evaluation(
                cases_dir=case_path,
                out_dir=attempt_dir,
                backend="official",
                mode="workflow",
                with_judge=with_judge,
                thresholds=dict(OFFICIAL_BASELINE_MIN_THRESHOLDS),
                max_thresholds={
                    **OFFICIAL_BASELINE_MAX_THRESHOLDS,
                    "service_unavailable_rate": max_service_unavailable_rate,
                },
                llm_retry_attempts=llm_retry_attempts,
                llm_retry_delay_s=llm_retry_delay_s,
                case_delay_s=case_delay_s,
                reset_llm_circuit_per_case=True,
                checkpoint_dir=attempt_dir,
                resume=True,
                progress_every=1,
                catalog_snapshot_path=catalog_snapshot_path,
            )
            records = _read_case_records(attempt_dir / "checkpoint.jsonl")
            record = records[0] if records else None
        except Exception as exc:  # Persist process-level failures and let the caller classify them.
            run_error = f"{type(exc).__name__}: {exc}"

        if record is None:
            record = {
                "case_id": case_id,
                "error_class": "runner_error",
                "error_code": "parallel_worker_failed",
                "error_message": run_error or "parallel worker produced no record",
                "http_status": 503,
            }
        retry = _should_retry_record(record)
        attempt_result = {
            "attempt": attempt,
            "started_at": int(started_at),
            "finished_at": int(time.time()),
            "exit_code": exit_code,
            "retryable": retry,
            "record": record,
            "run_error": run_error,
        }
        attempts.append(attempt_result)
        if not retry or attempt == max_attempts:
            break

    result = {
        "case_id": case_id,
        "attempt_count": len(attempts),
        "final_record": attempts[-1]["record"],
        "attempts": attempts,
    }
    (worker_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return result


def run_parallel(
    *,
    cases_path: Path,
    out_dir: Path,
    max_workers: int = 10,
    max_attempts: int = 10,
    with_judge: bool = True,
    llm_retry_attempts: int = 5,
    llm_retry_delay_s: float = 30.0,
    case_delay_s: float = 0.0,
    max_service_unavailable_rate: float = 0.0,
    catalog_snapshot_path: Path | None = None,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    cases = [case.model_dump() for case in load_cases(cases_path)]
    expected_case_ids = {str(case["case_id"]) for case in cases}
    results = _load_resume_results(resume_from, expected_case_ids)
    pending_cases = [case for case in cases if str(case["case_id"]) not in results]
    worker_count = _bounded_worker_count(max_workers, len(pending_cases))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "cases": str(cases_path),
                "max_workers": worker_count,
                "max_attempts": max_attempts,
                "with_judge": with_judge,
                "llm_retry_attempts": llm_retry_attempts,
                "llm_retry_delay_s": llm_retry_delay_s,
                "case_delay_s": case_delay_s,
                "max_service_unavailable_rate": max_service_unavailable_rate,
                "catalog_snapshot": str(catalog_snapshot_path) if catalog_snapshot_path else None,
                "resume_from": str(resume_from) if resume_from else None,
                "resumed_cases": len(results),
                "pending_cases": len(pending_cases),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if pending_cases:
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="official-case") as executor:
            futures = {
                executor.submit(
                    _run_case,
                    case=case,
                    worker_dir=out_dir / "workers" / _safe_case_name(str(case["case_id"])),
                    max_attempts=max_attempts,
                    with_judge=with_judge,
                    llm_retry_attempts=llm_retry_attempts,
                    llm_retry_delay_s=llm_retry_delay_s,
                    case_delay_s=case_delay_s,
                    max_service_unavailable_rate=max_service_unavailable_rate,
                    catalog_snapshot_path=catalog_snapshot_path,
                ): str(case["case_id"])
                for case in pending_cases
            }
            for future in as_completed(futures):
                case_id = futures[future]
                results[case_id] = future.result()
                print(
                    json.dumps(
                        {
                            "event": "parallel_case_complete",
                            "case_id": case_id,
                            "attempt_count": results[case_id]["attempt_count"],
                            "error_class": results[case_id]["final_record"].get("error_class"),
                            "business_passed": results[case_id]["final_record"].get("business_passed"),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    ordered_results = [results[str(case["case_id"])] for case in cases]
    records = [item["final_record"] for item in ordered_results]
    metrics = _aggregate_records(records)
    gate = evaluate_benchmark_gate(
        metrics,
        thresholds=dict(OFFICIAL_BASELINE_MIN_THRESHOLDS),
        max_thresholds={
            **OFFICIAL_BASELINE_MAX_THRESHOLDS,
            "service_unavailable_rate": max_service_unavailable_rate,
        },
        judge_enabled=with_judge,
    )
    phase45_gate = evaluate_phase45_quality_gate(
        records=records,
        expected_case_ids=[str(case["case_id"]) for case in cases],
    )
    summary = {
        "cases": str(cases_path),
        "out": str(out_dir),
        "total_cases": len(cases),
        "completed_cases": len(records),
        "metrics": metrics,
        "benchmark_gate": gate,
        "phase45_quality_gate": phase45_gate,
        "records": records,
        "case_attempts": {
            item["case_id"]: item["attempt_count"] for item in ordered_results
        },
        "retry_exhausted_case_ids": [
            item["case_id"]
            for item in ordered_results
            if item["attempt_count"] >= max_attempts and _should_retry_record(item["final_record"])
        ],
    }
    (out_dir / "final_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return summary


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "model_dump"):
        return value.model_dump()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run official workflow benchmark cases in bounded parallel workers.")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--catalog-snapshot")
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--llm-retry-attempts", type=int, default=5)
    parser.add_argument("--llm-retry-delay-s", type=float, default=30.0)
    parser.add_argument("--case-delay-s", type=float, default=0.0)
    parser.add_argument("--max-service-unavailable-rate", type=float, default=0.0)
    parser.add_argument("--resume-from")
    parser.add_argument("--without-judge", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("LLM_TIMEOUT_S", "30")
    _configure_official_backend()
    summary = run_parallel(
        cases_path=(ROOT / args.cases).resolve(),
        out_dir=(ROOT / args.out).resolve(),
        max_workers=args.max_workers,
        max_attempts=args.max_attempts,
        with_judge=not args.without_judge,
        llm_retry_attempts=args.llm_retry_attempts,
        llm_retry_delay_s=args.llm_retry_delay_s,
        case_delay_s=args.case_delay_s,
        max_service_unavailable_rate=args.max_service_unavailable_rate,
        catalog_snapshot_path=(ROOT / args.catalog_snapshot).resolve() if args.catalog_snapshot else None,
        resume_from=(ROOT / args.resume_from).resolve() if args.resume_from else None,
    )
    print(
        json.dumps(
            {
                "event": "parallel_benchmark_complete",
                "out": summary["out"],
                "total_cases": summary["total_cases"],
                "benchmark_gate_passed": summary["benchmark_gate"].get("passed"),
                "phase45_quality_gate_passed": summary["phase45_quality_gate"].get("passed"),
            },
            ensure_ascii=False,
        )
    )
    return 0 if summary["benchmark_gate"].get("passed") and summary["phase45_quality_gate"].get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
