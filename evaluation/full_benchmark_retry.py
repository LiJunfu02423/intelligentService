from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from evaluation.benchmark_adapter import (
    BenchmarkCase,
    _aggregate_by,
    _aggregate_records,
    _record_from_checkpoint,
    _record_summary,
    evaluate_benchmark_gate,
)
from evaluation.evaluator import (
    OFFICIAL_BASELINE_MAX_THRESHOLDS,
    OFFICIAL_BASELINE_MIN_THRESHOLDS,
    run_evaluation,
)
from evaluation.benchmark_catalog_snapshot import load_benchmark_catalog_snapshot
from evaluation.gate_profiles import GateProfile, get_gate_profile, validate_gate_profile
from evaluation.holdout import audit_holdout_manifest, resolve_formal_catalog_snapshot_path
from evaluation.qwen3_workflow_benchmark import validate_shared_workflow_suite
from evaluation.report_writer import write_reports


STATE_SCHEMA_VERSION = 1


def failure_case_ids(report: dict[str, Any]) -> set[str]:
    failed: set[str] = set()
    for item in report.get("reports") or []:
        if not isinstance(item, dict):
            continue
        for key in ("failure_case_ids", "judge_failed_case_ids"):
            values = item.get(key)
            if isinstance(values, list):
                failed.update(str(value) for value in values if isinstance(value, str) and value)
    return failed


def retryable_case_ids(report: dict[str, Any]) -> set[str]:
    retryable: set[str] = set()
    for item in report.get("reports") or []:
        if not isinstance(item, dict):
            continue
        for key in ("service_unavailable_case_ids", "judge_failed_case_ids"):
            values = item.get(key)
            if isinstance(values, list):
                retryable.update(str(value) for value in values if isinstance(value, str) and value)
    return retryable


@dataclass
class RetryLedger:
    case_ids: list[str]
    max_attempts: int
    attempts_by_case: dict[str, int] = field(default_factory=dict)
    succeeded_case_ids: set[str] = field(default_factory=set)
    skipped_case_ids: set[str] = field(default_factory=set)
    pending_case_ids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("benchmark cases must have unique case_id values")
        known = set(self.case_ids)
        if not self.attempts_by_case:
            self.attempts_by_case = {case_id: 0 for case_id in self.case_ids}
        if set(self.attempts_by_case) != known:
            raise ValueError("attempt ledger case ids do not match benchmark cases")
        if not self.pending_case_ids and not self.succeeded_case_ids and not self.skipped_case_ids:
            self.pending_case_ids = set(self.case_ids)
        terminal = self.succeeded_case_ids | self.skipped_case_ids
        if terminal & self.pending_case_ids:
            raise ValueError("a benchmark case cannot be both terminal and pending")
        if not terminal | self.pending_case_ids <= known:
            raise ValueError("retry ledger contains an unknown case_id")

    def record_attempt(self, attempted_case_ids: Iterable[str], failed_case_ids: set[str]) -> dict[str, list[str]]:
        attempted = _ordered_unique(attempted_case_ids)
        unknown = set(attempted) - set(self.case_ids)
        if unknown:
            raise ValueError(f"attempt contains unknown case ids: {sorted(unknown)}")
        not_pending = set(attempted) - self.pending_case_ids
        if not_pending:
            raise ValueError(f"attempt contains non-pending case ids: {sorted(not_pending)}")

        succeeded: list[str] = []
        pending: list[str] = []
        skipped: list[str] = []
        for case_id in attempted:
            self.attempts_by_case[case_id] += 1
            if case_id not in failed_case_ids:
                self.pending_case_ids.remove(case_id)
                self.succeeded_case_ids.add(case_id)
                succeeded.append(case_id)
                continue
            if self.attempts_by_case[case_id] >= self.max_attempts:
                self.pending_case_ids.remove(case_id)
                self.skipped_case_ids.add(case_id)
                skipped.append(case_id)
            else:
                pending.append(case_id)
        return {"succeeded": succeeded, "pending": pending, "skipped": skipped}

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_ids": list(self.case_ids),
            "max_attempts": self.max_attempts,
            "attempts_by_case": dict(self.attempts_by_case),
            "succeeded_case_ids": sorted(self.succeeded_case_ids),
            "skipped_case_ids": sorted(self.skipped_case_ids),
            "pending_case_ids": sorted(self.pending_case_ids),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RetryLedger":
        case_ids = [str(case_id) for case_id in payload.get("case_ids") or []]
        attempts = {str(key): int(value) for key, value in (payload.get("attempts_by_case") or {}).items()}
        return cls(
            case_ids=case_ids,
            max_attempts=int(payload["max_attempts"]),
            attempts_by_case=attempts,
            succeeded_case_ids=set(str(case_id) for case_id in payload.get("succeeded_case_ids") or []),
            skipped_case_ids=set(str(case_id) for case_id in payload.get("skipped_case_ids") or []),
            pending_case_ids=set(str(case_id) for case_id in payload.get("pending_case_ids") or []),
        )


@dataclass(frozen=True)
class BenchmarkRetryOptions:
    cases_path: Path
    out_dir: Path
    max_attempts: int = 20
    with_judge: bool = True
    llm_retry_attempts: int = 3
    llm_retry_delay_s: float = 60.0
    case_delay_s: float = 60.0
    retry_cycle_delay_s: float = 300.0
    max_service_unavailable_rate: float = 0.0
    resume: bool = True
    gate_profile_id: str | None = None
    catalog_snapshot_path: Path | None = None


def run_full_benchmark_retry(options: BenchmarkRetryOptions) -> dict[str, Any]:
    gate_profile, holdout_audit = _resolve_retry_gate_profile(options)
    raw_cases, workflow_suite_audit = _load_retry_cases(options.cases_path)
    snapshot_path, snapshot_metadata = _resolve_retry_snapshot(
        options,
        workflow_suite_audit,
        gate_profile=gate_profile,
        holdout_audit=holdout_audit,
    )
    case_ids = [str(case["case_id"]) for case in raw_cases]
    cases_by_id = {str(case["case_id"]): case for case in raw_cases}
    source_fingerprint = _source_fingerprint(raw_cases)
    options.out_dir.mkdir(parents=True, exist_ok=True)
    state_path = options.out_dir / "retry_state.json"
    state = _load_or_create_state(
        state_path,
        options,
        case_ids,
        source_fingerprint,
        workflow_suite_audit=workflow_suite_audit,
        snapshot_metadata=snapshot_metadata,
    )
    ledger = RetryLedger.from_dict(state["ledger"])

    while ledger.pending_case_ids:
        cycle = int(state.get("active_cycle") or len(state.get("cycles") or []) + 1)
        attempted_ids = [case_id for case_id in case_ids if case_id in ledger.pending_case_ids]
        cycle_dir = options.out_dir / f"attempt-{cycle:02d}"
        cycle_cases = cycle_dir / "cases.jsonl"
        _write_cases(cycle_cases, [cases_by_id[case_id] for case_id in attempted_ids])
        _seed_judge_retry_checkpoint(
            cycle_dir=cycle_dir,
            out_dir=options.out_dir,
            cycles=state.get("cycles") or [],
            attempted_case_ids=attempted_ids,
        )
        state["active_cycle"] = cycle
        state["ledger"] = ledger.to_dict()
        _write_json(state_path, state)

        started_at = int(time.time())
        run_error = None
        exit_code = None
        try:
            exit_code = run_evaluation(
                cases_dir=cycle_cases,
                out_dir=cycle_dir,
                backend="official",
                mode="workflow",
                with_judge=options.with_judge,
                thresholds=dict(OFFICIAL_BASELINE_MIN_THRESHOLDS),
                max_thresholds={
                    **OFFICIAL_BASELINE_MAX_THRESHOLDS,
                    "service_unavailable_rate": options.max_service_unavailable_rate,
                },
                llm_retry_attempts=options.llm_retry_attempts,
                llm_retry_delay_s=options.llm_retry_delay_s,
                case_delay_s=options.case_delay_s,
                reset_llm_circuit_per_case=True,
                checkpoint_dir=cycle_dir,
                resume=True,
                progress_every=1,
                catalog_snapshot_path=snapshot_path,
            )
            report_path = cycle_dir / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            quality_failed_ids = failure_case_ids(report)
            failed_ids = retryable_case_ids(report)
        except Exception as exc:  # Keep the run recoverable when a process-level fault occurs.
            run_error = f"{type(exc).__name__}: {exc}"
            failed_ids = set(attempted_ids)
            quality_failed_ids = set(attempted_ids)

        outcome = ledger.record_attempt(attempted_ids, failed_ids)
        cycle_summary = {
            "cycle": cycle,
            "started_at": started_at,
            "finished_at": int(time.time()),
            "attempted_case_count": len(attempted_ids),
            "quality_failed_case_count": len(quality_failed_ids),
            "quality_failed_case_ids": sorted(quality_failed_ids),
            "retryable_case_count": len(failed_ids),
            "retryable_case_ids": sorted(failed_ids),
            "succeeded_case_ids": outcome["succeeded"],
            "pending_case_ids": outcome["pending"],
            "skipped_case_ids": outcome["skipped"],
            "exit_code": exit_code,
            "run_error": run_error,
            "report_path": str(cycle_dir / "report.json"),
        }
        state.setdefault("cycles", []).append(cycle_summary)
        state["active_cycle"] = None
        state["ledger"] = ledger.to_dict()
        _write_json(state_path, state)
        _write_json(cycle_dir / "retry_cycle.json", cycle_summary)
        print(json.dumps({"event": "retry_cycle_complete", **cycle_summary}, ensure_ascii=False), flush=True)

        if ledger.pending_case_ids:
            time.sleep(options.retry_cycle_delay_s)

    final = _write_final_report(
        options,
        raw_cases,
        state,
        ledger,
        gate_profile,
        holdout_audit,
        workflow_suite_audit=workflow_suite_audit,
        snapshot_metadata=snapshot_metadata,
    )
    state["finalized_at"] = int(time.time())
    state["final_report_path"] = str(options.out_dir / "report.json")
    state["ledger"] = ledger.to_dict()
    _write_json(state_path, state)
    _write_json(options.out_dir / "final_summary.json", final)
    print(json.dumps({"event": "benchmark_complete", **final}, ensure_ascii=False), flush=True)
    return final


def _load_or_create_state(
    state_path: Path,
    options: BenchmarkRetryOptions,
    case_ids: list[str],
    source_fingerprint: str,
    workflow_suite_audit: dict[str, Any] | None,
    snapshot_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    if state_path.exists() and options.resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("schema_version") != STATE_SCHEMA_VERSION:
            raise ValueError("unsupported retry state schema")
        if state.get("source_fingerprint") != source_fingerprint:
            raise ValueError("retry state source cases do not match current benchmark cases")
        ledger = RetryLedger.from_dict(state["ledger"])
        if ledger.case_ids != case_ids:
            raise ValueError("retry state case order does not match current benchmark cases")
        if ledger.max_attempts != options.max_attempts:
            raise ValueError("retry state max_attempts does not match current invocation")
        if state.get("options", {}).get("gate_profile_id") != options.gate_profile_id:
            raise ValueError("retry state gate_profile_id does not match current invocation")
        if state.get("workflow_suite") != _workflow_suite_state(workflow_suite_audit):
            raise ValueError("retry state workflow suite does not match current benchmark input")
        if state.get("benchmark_catalog_snapshot") != snapshot_metadata:
            raise ValueError("retry state catalog snapshot does not match current invocation")
        return state
    if state_path.exists() and not options.resume:
        raise ValueError("retry state already exists; use --resume or choose another output directory")
    ledger = RetryLedger(case_ids=case_ids, max_attempts=options.max_attempts)
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "started_at": int(time.time()),
        "source_cases": str(options.cases_path),
        "source_fingerprint": source_fingerprint,
        "workflow_suite": _workflow_suite_state(workflow_suite_audit),
        "benchmark_catalog_snapshot": snapshot_metadata,
        "options": {
            "max_attempts": options.max_attempts,
            "with_judge": options.with_judge,
            "llm_retry_attempts": options.llm_retry_attempts,
            "llm_retry_delay_s": options.llm_retry_delay_s,
            "case_delay_s": options.case_delay_s,
            "retry_cycle_delay_s": options.retry_cycle_delay_s,
            "max_service_unavailable_rate": options.max_service_unavailable_rate,
            "gate_profile_id": options.gate_profile_id,
            "catalog_snapshot_path": str(options.catalog_snapshot_path) if options.catalog_snapshot_path else None,
        },
        "active_cycle": None,
        "cycles": [],
        "ledger": ledger.to_dict(),
    }


def _write_final_report(
    options: BenchmarkRetryOptions,
    raw_cases: list[dict[str, Any]],
    state: dict[str, Any],
    ledger: RetryLedger,
    gate_profile: GateProfile | None,
    holdout_audit: dict[str, Any] | None,
    workflow_suite_audit: dict[str, Any] | None,
    snapshot_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    cases = [BenchmarkCase.model_validate(case) for case in raw_cases]
    records_by_case = _latest_records_from_cycles(options.out_dir, state.get("cycles") or [])
    records = [records_by_case[case.case_id] for case in cases if case.case_id in records_by_case]
    missing_case_ids = [case.case_id for case in cases if case.case_id not in records_by_case]
    metrics = _aggregate_records(records) if not missing_case_ids else {}
    summary = _record_summary(cases, records) if not missing_case_ids else _empty_record_summary()
    failed_ids = set(summary["failures"] and [item["case_id"] for item in summary["failures"]] or [])
    failed_ids.update(summary["judge_failed_case_ids"])
    failed_ids.update(ledger.skipped_case_ids)
    failed_ids.update(missing_case_ids)
    max_thresholds = {
        **OFFICIAL_BASELINE_MAX_THRESHOLDS,
        "service_unavailable_rate": options.max_service_unavailable_rate,
    }
    if gate_profile is not None:
        gate = validate_gate_profile(
            profile=gate_profile,
            backend="official",
            mode="workflow",
            with_judge=options.with_judge,
            metrics=metrics,
            cases=cases,
            holdout_audit=holdout_audit,
        )
    elif metrics:
        gate = evaluate_benchmark_gate(
            metrics,
            thresholds=dict(OFFICIAL_BASELINE_MIN_THRESHOLDS),
            max_thresholds=max_thresholds,
            judge_enabled=options.with_judge,
        )
    else:
        gate = {
            "status": "evaluated",
            "passed": False,
            "thresholds": {"min": OFFICIAL_BASELINE_MIN_THRESHOLDS, "max": max_thresholds},
            "violations": [{"metric": "records", "value": len(records), "threshold": len(cases), "operator": "equals"}],
        }
    reported_failure_ids = set(failed_ids)
    reported_failure_ids.update(item["case_id"] for item in summary["failures"])
    item = {
        "case_file": str(options.cases_path),
        "benchmark_catalog_snapshot": snapshot_metadata,
        "total_cases": len(cases),
        "passed_cases": len(cases) - len(reported_failure_ids),
        "failed_cases": len(reported_failure_ids),
        "metrics": metrics,
        "gate": gate,
        "metrics_by_agent": _aggregate_by(records, "agent") if records else {},
        "metrics_by_scenario": _aggregate_by(records, "scenario") if records else {},
        "metrics_by_evaluation_lane": _aggregate_by(records, "evaluation_lane") if records else {},
        "failure_case_ids": sorted(reported_failure_ids),
        "judge_failed_case_ids": summary["judge_failed_case_ids"],
        "service_unavailable_case_ids": summary["service_unavailable_case_ids"],
        "quality_gate_rejected_case_ids": summary["quality_gate_rejected_case_ids"],
        "workflow_error_case_ids": summary["workflow_error_case_ids"],
        "error_examples": summary["error_examples"],
        "failure_examples": summary["failures"][:20],
        "workflow_trace_examples": summary["workflow_trace_examples"],
        "judge_examples": summary["judge_examples"],
        "retry": {
            "max_attempts": options.max_attempts,
            "attempts_by_case": ledger.attempts_by_case,
            "succeeded_case_ids": sorted(ledger.succeeded_case_ids),
            "skipped_case_ids": sorted(ledger.skipped_case_ids),
            "missing_case_ids": missing_case_ids,
        },
    }
    report = {
        "run_id": str(int(time.time())),
        "timestamp": int(time.time()),
        "backend_name": "official",
        "mode": "workflow",
        "with_judge": options.with_judge,
        "model": "configured_by_server_json",
        "judge_model": "configured_by_judge_json",
        "gate_profile": gate_profile.profile_id if gate_profile is not None else None,
        "holdout_audit": holdout_audit,
        "workflow_suite_audit": workflow_suite_audit,
        "benchmark_catalog_snapshot": snapshot_metadata,
        "execution": {
            "retry_cycles": len(state.get("cycles") or []),
            "completed_cases": len(ledger.succeeded_case_ids),
            "skipped_cases": len(ledger.skipped_case_ids),
        },
        "reports": [item],
        "regressions": [],
        "baseline_acceptance_violations": [],
    }
    write_reports(report, options.out_dir)
    return {
        "total_cases": len(cases),
        "succeeded_cases": len(ledger.succeeded_case_ids),
        "skipped_cases": len(ledger.skipped_case_ids),
        "missing_cases": len(missing_case_ids),
        "quality_gate_passed": gate["passed"],
        "report_path": str(options.out_dir / "report.json"),
    }


def _resolve_retry_gate_profile(
    options: BenchmarkRetryOptions,
) -> tuple[GateProfile | None, dict[str, Any] | None]:
    if options.gate_profile_id is None:
        return None, None
    profile = get_gate_profile(options.gate_profile_id)
    if profile.backend != "official" or profile.mode != "workflow":
        raise ValueError(f"unsupported retry gate profile: {profile.profile_id}")
    if profile.require_judge and not options.with_judge:
        raise ValueError(f"gate profile {profile.profile_id} requires with_judge=True")
    manifest_path = Path(__file__).resolve().parents[1] / profile.manifest_path
    audit = audit_holdout_manifest(manifest_path, profile=profile)
    if not audit["valid"]:
        raise ValueError(f"invalid holdout manifest: {audit['violations']}")
    source_path = options.cases_path.resolve()
    manifest_case_paths = {Path(item).resolve() for item in audit["case_paths"]}
    if manifest_case_paths != {source_path}:
        raise ValueError("formal retry source must match manifest holdout files exactly")
    return profile, audit


def _latest_records_from_cycles(out_dir: Path, cycles: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    entries = _latest_checkpoint_entries_from_cycles(out_dir, cycles)
    return {
        case_id: _record_from_checkpoint(entry["record"])
        for case_id, entry in entries.items()
        if isinstance(entry.get("record"), dict)
    }


def _latest_checkpoint_entries_from_cycles(out_dir: Path, cycles: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    for cycle in sorted(cycles, key=lambda item: int(item["cycle"])):
        cycle_dir = out_dir / f"attempt-{int(cycle['cycle']):02d}"
        checkpoint_path = cycle_dir / "checkpoint.jsonl"
        if not checkpoint_path.exists():
            continue
        latest: dict[str, dict[str, Any]] = {}
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            latest[str(entry["case_id"])] = entry
        for case_id, entry in latest.items():
            entries[case_id] = entry
    return entries


def _seed_judge_retry_checkpoint(
    *,
    cycle_dir: Path,
    out_dir: Path,
    cycles: list[dict[str, Any]],
    attempted_case_ids: list[str],
) -> None:
    checkpoint_path = cycle_dir / "checkpoint.jsonl"
    if checkpoint_path.exists() and checkpoint_path.stat().st_size:
        return
    latest_entries = _latest_checkpoint_entries_from_cycles(out_dir, cycles)
    reusable = [
        latest_entries[case_id]
        for case_id in attempted_case_ids
        if case_id in latest_entries
        and latest_entries[case_id].get("retry_state") == "judge_unavailable"
        and isinstance(latest_entries[case_id].get("workflow_response"), dict)
    ]
    if not reusable:
        return
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        "".join(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n" for entry in reusable),
        encoding="utf-8",
    )


def _empty_record_summary() -> dict[str, list[Any]]:
    return {
        "failures": [],
        "judge_failed_case_ids": [],
        "service_unavailable_case_ids": [],
        "quality_gate_rejected_case_ids": [],
        "workflow_error_case_ids": [],
        "error_examples": [],
        "workflow_trace_examples": [],
        "judge_examples": [],
    }


def _load_retry_cases(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    source_path = Path(path).resolve()
    if source_path.suffix == ".json":
        audit = validate_shared_workflow_suite(source_path)
        if not audit["valid"]:
            raise ValueError(f"invalid shared workflow benchmark manifest: {audit['violations']}")
        return _load_raw_cases(Path(audit["case_path"])), audit
    return _load_raw_cases(source_path), None


def _resolve_retry_snapshot(
    options: BenchmarkRetryOptions,
    workflow_suite_audit: dict[str, Any] | None,
    gate_profile: GateProfile | None = None,
    holdout_audit: dict[str, Any] | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    snapshot_path = resolve_formal_catalog_snapshot_path(
        gate_profile,
        holdout_audit,
        options.catalog_snapshot_path,
    )
    if workflow_suite_audit is not None and snapshot_path is None:
        raise ValueError("qwen3_shared_workflow_v2 requires catalog_snapshot_path")
    if snapshot_path is None:
        return None, None
    snapshot = load_benchmark_catalog_snapshot(snapshot_path)
    return snapshot_path, snapshot.metadata()


def _workflow_suite_state(audit: dict[str, Any] | None) -> dict[str, Any] | None:
    if audit is None:
        return None
    return {
        "suite_id": audit.get("suite_id"),
        "case_path": audit.get("case_path"),
        "case_count": audit.get("case_count"),
        "review_required_cases": audit.get("review_required_cases"),
    }


def _load_raw_cases(path: Path) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases:
        raise ValueError("benchmark cases are empty")
    case_ids = [str(case.get("case_id") or "") for case in cases]
    if not all(case_ids) or len(set(case_ids)) != len(case_ids):
        raise ValueError("benchmark cases must have non-empty unique case_id values")
    return cases


def _source_fingerprint(raw_cases: list[dict[str, Any]]) -> str:
    encoded = json.dumps(raw_cases, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _write_cases(path: Path, cases: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases), encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _ordered_unique(case_ids: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for case_id in case_ids:
        if case_id not in seen:
            seen.add(case_id)
            result.append(case_id)
    return result
