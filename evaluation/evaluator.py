from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

from agent.runner import AgentRunner
from agent.workflow.route_exemplars import assert_runtime_exemplar_paths_are_isolated
from core.config import load_settings
from core.llm_client import make_llm_client
from evaluation.baseline import detect_regressions, load_baseline, save_baseline
from evaluation.benchmark_adapter import BenchmarkAdapter, load_cases
from evaluation.case_catalog import ensure_generated_cases
from evaluation.checkpoint import EvaluationCheckpointStore
from evaluation.gate_profiles import GateProfile, get_gate_profile, validate_gate_profile
from evaluation.holdout import audit_holdout_manifest, resolve_formal_catalog_snapshot_path
from evaluation.judge_adapter import JudgeAdapter
from evaluation.raw_router_adapter import RawLLMRoutePlanAdapter
from evaluation.report_writer import write_reports
from evaluation.benchmark_catalog_snapshot import load_benchmark_catalog_snapshot

OFFICIAL_BASELINE_MIN_THRESHOLDS = {
    "llm_structured_json_valid_rate": 0.95,
}
OFFICIAL_BASELINE_MAX_THRESHOLDS = {
    "route_fallback_rate": 0.05,
    "answer_synthesis_fallback_rate": 0.02,
    "final_fallback_rate": 0.02,
    "handoff_false_positive_rate": 0.03,
    "business_failure_rate": 0.0,
    "spurious_executed_route_rate": 0.0,
    "locale_mismatch_rate": 0.0,
    "judge_failed_rate": 0.0,
    "service_unavailable_rate": 0.05,
    "advanced_skill_mismatch_rate": 0.0,
    "skill_no_match_downgrade_rate": 0.0,
}
WORKFLOW_OFFICIAL_PROFILE_ID = "workflow_official_v1"


def run_evaluation(
    cases_dir: str | Path | None,
    backend: str,
    out_dir: str | Path,
    thresholds: dict[str, float] | None = None,
    max_thresholds: dict[str, float] | None = None,
    mode: str = "workflow",
    with_judge: bool = False,
    baseline_path: str | Path | None = None,
    write_baseline: bool = False,
    regression_tolerance: float = 0.05,
    raw_router_provider_mode: str = "auto",
    raw_router_prompt_variant: str = "system",
    llm_retry_attempts: int = 1,
    llm_retry_delay_s: float = 0.0,
    case_delay_s: float = 0.0,
    reset_llm_circuit_per_case: bool = False,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    progress_every: int = 1,
    gate_profile_id: str | None = None,
    catalog_snapshot_path: str | Path | None = None,
) -> int:
    if progress_every < 1:
        raise ValueError("progress_every must be >= 1")
    if checkpoint_dir is not None and mode != "workflow":
        raise ValueError("checkpointing currently supports workflow mode only")
    assert_runtime_exemplar_paths_are_isolated()
    gate_profile, holdout_audit, case_paths = _resolve_case_paths(
        cases_dir=cases_dir,
        gate_profile_id=gate_profile_id,
        backend=backend,
        mode=mode,
        with_judge=with_judge,
    )
    catalog_snapshot_path = resolve_formal_catalog_snapshot_path(
        gate_profile,
        holdout_audit,
        catalog_snapshot_path,
    )
    workflow_suite_audit = _require_snapshot_for_shared_workflow(cases_dir, catalog_snapshot_path)
    settings = load_settings(backend=backend)
    catalog_snapshot = load_benchmark_catalog_snapshot(catalog_snapshot_path) if catalog_snapshot_path else None
    adapter = _make_adapter(
        settings,
        mode=mode,
        with_judge=with_judge,
        raw_router_provider_mode=raw_router_provider_mode,
        raw_router_prompt_variant=raw_router_prompt_variant,
        llm_retry_attempts=llm_retry_attempts,
        llm_retry_delay_s=llm_retry_delay_s,
        case_delay_s=case_delay_s,
        reset_llm_circuit_per_case=reset_llm_circuit_per_case,
        catalog_snapshot=catalog_snapshot,
    )
    reports = []
    execution = {
        "resume": resume,
        "checkpoint_enabled": checkpoint_dir is not None,
        "resumed_cases": 0,
        "newly_executed_cases": 0,
        "workflow_retried_cases": 0,
        "judge_retried_cases": 0,
    }
    for index, path in enumerate(case_paths):
        cases = load_cases(path)
        store = _make_checkpoint_store(checkpoint_dir, path, cases, len(case_paths), index, resume)
        item = {
            "case_file": str(path),
            **_run_cases_with_thresholds(
                adapter,
                cases,
                thresholds,
                max_thresholds,
                checkpoint_store=store,
                resume=resume,
                progress_callback=_progress_logger(path, progress_every),
            ),
        }
        if gate_profile is not None:
            item["gate"] = validate_gate_profile(
                profile=gate_profile,
                backend=backend,
                mode=mode,
                with_judge=with_judge,
                metrics=item.get("metrics", {}),
                cases=cases,
                holdout_audit=holdout_audit,
            )
        item["latency_outliers"] = _latency_outliers(item)
        _accumulate_execution(execution, item.get("execution"))
        reports.append(item)
    report = {
        "run_id": str(int(time.time())),
        "timestamp": int(time.time()),
        "backend_name": backend,
        "mode": mode,
        "with_judge": with_judge,
        "model": settings.model_server,
        "judge_model": settings.model_judge,
        "benchmark_catalog_snapshot": catalog_snapshot.metadata() if catalog_snapshot else None,
        "workflow_suite_audit": workflow_suite_audit,
        "gate_profile": gate_profile.profile_id if gate_profile is not None else None,
        "holdout_audit": holdout_audit,
        "execution": execution,
        "reports": reports,
    }
    baseline = load_baseline(baseline_path)
    report["regressions"] = detect_regressions(report, baseline, relative_tolerance=regression_tolerance)
    report["baseline_acceptance_violations"] = _baseline_acceptance_violations(
        report,
        backend=backend,
        write_baseline=write_baseline,
        gate_profile=gate_profile,
    )
    if write_baseline and baseline_path and not report["baseline_acceptance_violations"]:
        save_baseline(report, baseline_path)
    write_reports(report, out_dir)
    gate_code = _gate_exit_code(reports, judge_enabled=with_judge)
    threshold_code = threshold_exit_code(
        reports,
        min_thresholds=thresholds or {},
        max_thresholds=max_thresholds or {},
    )
    baseline_code = 1 if report["baseline_acceptance_violations"] else 0
    return 1 if report["regressions"] else max(gate_code, threshold_code, baseline_code)


def _resolve_case_paths(
    cases_dir: str | Path | None,
    gate_profile_id: str | None,
    backend: str,
    mode: str,
    with_judge: bool,
) -> tuple[GateProfile | None, dict | None, list[Path]]:
    if gate_profile_id is None:
        if cases_dir is None:
            raise ValueError("cases_dir is required when gate_profile_id is not set")
        cases_path = Path(cases_dir)
        if cases_path.is_dir() and not list(cases_path.glob("*.jsonl")):
            ensure_generated_cases(cases_path)
        return None, None, sorted(cases_path.glob("*.jsonl")) if cases_path.is_dir() else [cases_path]

    if cases_dir is not None:
        raise ValueError("cases_dir cannot be combined with gate_profile_id")
    profile = get_gate_profile(gate_profile_id)
    if backend != profile.backend:
        raise ValueError(f"gate profile {profile.profile_id} requires backend={profile.backend}")
    if mode != profile.mode:
        raise ValueError(f"gate profile {profile.profile_id} requires mode={profile.mode}")
    if profile.require_judge and not with_judge:
        raise ValueError(f"gate profile {profile.profile_id} requires with_judge=True")
    manifest_path = Path(__file__).resolve().parents[1] / profile.manifest_path
    holdout_audit = audit_holdout_manifest(manifest_path, profile=profile)
    if not holdout_audit["valid"]:
        raise ValueError(f"invalid holdout manifest: {holdout_audit['violations']}")
    return profile, holdout_audit, [Path(path) for path in holdout_audit["case_paths"]]


def _require_snapshot_for_shared_workflow(
    cases_dir: str | Path | None,
    catalog_snapshot_path: str | Path | None,
) -> dict | None:
    if cases_dir is None or Path(cases_dir).suffix != ".json":
        return None
    from evaluation.qwen3_workflow_benchmark import validate_shared_workflow_suite

    audit = validate_shared_workflow_suite(cases_dir)
    if audit.get("suite_id") != "qwen3_shared_workflow_v2":
        return None
    if not audit["valid"]:
        raise ValueError(f"invalid shared workflow benchmark manifest: {audit['violations']}")
    if catalog_snapshot_path is None:
        raise ValueError("qwen3_shared_workflow_v2 requires catalog_snapshot_path")
    return audit


def _make_adapter(
    settings,
    mode: str,
    with_judge: bool,
    raw_router_provider_mode: str = "auto",
    raw_router_prompt_variant: str = "system",
    llm_retry_attempts: int = 1,
    llm_retry_delay_s: float = 0.0,
    case_delay_s: float = 0.0,
    reset_llm_circuit_per_case: bool = False,
    catalog_snapshot=None,
):
    judge_timeout_s = max(float(settings.llm_timeout_s), 60.0)
    if mode == "workflow":
        settings = settings.model_copy(
            update={
                "llm_retry_attempts": llm_retry_attempts,
                "llm_retry_delay_s": llm_retry_delay_s,
            }
        )
        runner = AgentRunner.for_benchmark(settings, catalog_snapshot) if catalog_snapshot else AgentRunner(settings=settings)
        judge = JudgeAdapter(make_llm_client(settings, use_judge=True), timeout_s=judge_timeout_s) if with_judge else None
        return _make_workflow_benchmark_adapter(
            runner,
            judge=judge,
            case_delay_s=case_delay_s,
            reset_circuit_per_case=reset_llm_circuit_per_case,
        )
    if mode == "raw-router":
        judge = JudgeAdapter(make_llm_client(settings, use_judge=True), timeout_s=judge_timeout_s) if with_judge else None
        return RawLLMRoutePlanAdapter(
            make_llm_client(settings),
            judge=judge,
            timeout_s=settings.llm_timeout_s,
            provider_mode=raw_router_provider_mode,
            prompt_variant=raw_router_prompt_variant,
            retry_attempts=llm_retry_attempts,
            retry_delay_s=llm_retry_delay_s,
            case_delay_s=case_delay_s,
            reset_circuit_per_case=reset_llm_circuit_per_case,
        )
    raise ValueError(f"unsupported evaluation mode: {mode}")


def _make_workflow_benchmark_adapter(
    runner: AgentRunner,
    judge: JudgeAdapter | None,
    case_delay_s: float,
    reset_circuit_per_case: bool,
):
    params = inspect.signature(BenchmarkAdapter).parameters
    kwargs = {}
    if judge is not None and "judge" in params:
        kwargs["judge"] = judge
    if "case_delay_s" in params:
        kwargs["case_delay_s"] = case_delay_s
    if "reset_circuit_per_case" in params:
        kwargs["reset_circuit_per_case"] = reset_circuit_per_case
    return BenchmarkAdapter(runner, **kwargs)


def _run_cases_with_thresholds(
    adapter,
    cases,
    thresholds: dict[str, float] | None,
    max_thresholds: dict[str, float] | None = None,
    checkpoint_store: EvaluationCheckpointStore | None = None,
    resume: bool = False,
    progress_callback=None,
):
    run_cases = getattr(adapter, "run_cases")
    signature = inspect.signature(run_cases)
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
    accepts_thresholds = "thresholds" in signature.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
    )
    accepts_max_thresholds = "max_thresholds" in signature.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
    )
    kwargs = {}
    if accepts_thresholds:
        kwargs["thresholds"] = thresholds or {}
    if accepts_max_thresholds:
        kwargs["max_thresholds"] = max_thresholds or {}
    if checkpoint_store is not None and ("checkpoint_store" in signature.parameters or accepts_kwargs):
        kwargs["checkpoint_store"] = checkpoint_store
    if "resume" in signature.parameters or accepts_kwargs:
        kwargs["resume"] = resume
    if "progress_callback" in signature.parameters or accepts_kwargs:
        kwargs["progress_callback"] = progress_callback
    return run_cases(cases, **kwargs)


def _make_checkpoint_store(
    checkpoint_dir: str | Path | None,
    case_path: Path,
    cases,
    case_path_count: int,
    index: int,
    resume: bool,
) -> EvaluationCheckpointStore | None:
    if checkpoint_dir is None:
        return None
    root = Path(checkpoint_dir)
    out_dir = root if case_path_count == 1 else root / f"{index:02d}-{case_path.stem}"
    return EvaluationCheckpointStore(out_dir, cases, resume=resume)


def _progress_logger(case_path: Path, progress_every: int):
    def emit(progress: dict) -> None:
        completed = int(progress.get("completed_cases", 0))
        total = int(progress.get("total_cases", 0))
        if completed and (completed % progress_every == 0 or completed == total):
            print(
                json.dumps(
                    {
                        "event": "benchmark_progress",
                        "case_file": str(case_path),
                        "completed_cases": completed,
                        "total_cases": total,
                        "succeeded_cases": progress.get("succeeded_cases", 0),
                        "service_unavailable_cases": progress.get("service_unavailable_cases", 0),
                        "judge_unavailable_cases": progress.get("judge_unavailable_cases", 0),
                        "workflow_error_cases": progress.get("workflow_error_cases", 0),
                        "last_case_id": progress.get("last_case_id"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    return emit


def _accumulate_execution(total: dict, item: dict | None) -> None:
    if not isinstance(item, dict):
        return
    for key in ("resumed_cases", "newly_executed_cases", "workflow_retried_cases", "judge_retried_cases"):
        total[key] += int(item.get(key, 0) or 0)


def _gate_exit_code(reports: list[dict], judge_enabled: bool = False) -> int:
    if not any("gate" in item for item in reports):
        return 0
    for item in reports:
        gate = item.get("gate")
        if isinstance(gate, dict) and gate.get("passed") is False:
            return 1
    # Raw-router reports do not have the workflow gate, but a Judge run with
    # zero successful responses is still not a usable quality evaluation.
    if judge_enabled:
        for item in reports:
            if "judge_evaluable_cases" in item.get("metrics", {}) and item["metrics"].get("judge_evaluable_cases") == 0:
                return 1
    return 0


def _latency_outliers(report: dict) -> list[dict]:
    p95 = report.get("metrics", {}).get("latency_p95_ms", 0)
    return [{"case_file": report["case_file"], "latency_p95_ms": p95}] if p95 > 8000 else []


def _baseline_acceptance_violations(
    report: dict,
    backend: str,
    write_baseline: bool,
    gate_profile: GateProfile | None = None,
) -> list[dict]:
    if not write_baseline:
        return []
    violations: list[dict] = []
    if gate_profile is None:
        violations.append(
            {
                "metric": "gate_profile",
                "reason": "formal_gate_profile_required",
                "value": report.get("gate_profile"),
                "threshold": WORKFLOW_OFFICIAL_PROFILE_ID,
                "operator": "equals",
            }
        )
    elif not report.get("holdout_audit", {}).get("valid"):
        violations.append(
            {
                "metric": "holdout_audit",
                "reason": "formal_holdout_audit_required",
                "value": report.get("holdout_audit", {}).get("valid"),
                "threshold": True,
                "operator": "equals",
            }
        )
    for regression in report.get("regressions", []):
        violations.append({"reason": "regression_detected", **regression})
    for item in report.get("reports", []):
        case_file = item.get("case_file")
        gate = item.get("gate")
        if gate_profile is not None and (not isinstance(gate, dict) or gate.get("passed") is not True):
            violations.append(
                {
                    "case_file": case_file,
                    "metric": "gate",
                    "value": gate.get("passed") if isinstance(gate, dict) else None,
                    "threshold": True,
                    "operator": "equals",
                    "reason": "formal_benchmark_gate_required",
                }
            )
        elif isinstance(gate, dict) and gate.get("passed") is False:
            violations.append(
                {
                    "case_file": case_file,
                    "metric": "gate",
                    "value": False,
                    "threshold": True,
                    "operator": "equals",
                    "reason": "benchmark_gate_failed",
                }
            )
        if backend != "official":
            continue
        metrics = item.get("metrics", {})
        for metric, threshold in OFFICIAL_BASELINE_MIN_THRESHOLDS.items():
            value = metrics.get(metric)
            if value is not None and float(value) < threshold:
                violations.append(
                    {
                        "case_file": case_file,
                        "metric": metric,
                        "value": value,
                        "threshold": threshold,
                        "operator": "min",
                        "reason": "official_baseline_quality_gate",
                    }
                )
        for metric, threshold in OFFICIAL_BASELINE_MAX_THRESHOLDS.items():
            value = metrics.get(metric)
            if value is not None and float(value) > threshold:
                violations.append(
                    {
                        "case_file": case_file,
                        "metric": metric,
                        "value": value,
                        "threshold": threshold,
                        "operator": "max",
                        "reason": "official_baseline_quality_gate",
                    }
                )
    return violations


def threshold_exit_code(
    reports: list[dict],
    min_thresholds: dict[str, float] | None = None,
    max_thresholds: dict[str, float] | None = None,
) -> int:
    for metric, threshold in (min_thresholds or {}).items():
        for report in reports:
            value = report.get("metrics", {}).get(metric)
            if value is None or value < threshold:
                return 1
    for metric, threshold in (max_thresholds or {}).items():
        for report in reports:
            value = report.get("metrics", {}).get(metric)
            if value is None or value > threshold:
                return 1
    return 0


def _threshold_exit_code(reports: list[dict], thresholds: dict[str, float]) -> int:
    return threshold_exit_code(reports, min_thresholds=thresholds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=None)
    parser.add_argument("--gate-profile", default=None)
    parser.add_argument("--backend", default="fake", choices=["fake", "official"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", default="workflow", choices=["workflow", "raw-router"])
    parser.add_argument("--with-judge", action="store_true")
    parser.add_argument("--min-route-accuracy", type=float, default=None)
    parser.add_argument("--min-raw-route-accuracy", type=float, default=None)
    parser.add_argument("--min-raw-slot-f1", type=float, default=None)
    parser.add_argument("--min-judge-overall", type=float, default=None)
    parser.add_argument("--max-service-unavailable-rate", type=float, default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--regression-tolerance", type=float, default=0.05)
    parser.add_argument(
        "--raw-router-provider-mode",
        default="auto",
        choices=["auto", "function_calling", "json_mode", "prompt_json"],
    )
    parser.add_argument("--raw-router-prompt-variant", default="system", choices=["system", "user_fewshot"])
    parser.add_argument("--llm-retry-attempts", type=int, default=3)
    parser.add_argument("--llm-retry-delay-s", type=float, default=1.0)
    parser.add_argument("--case-delay-s", type=float, default=0.0)
    parser.add_argument("--reset-llm-circuit-per-case", action="store_true")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--catalog-snapshot", default=None)
    args = parser.parse_args()

    thresholds = {}
    max_thresholds = {}
    if args.min_route_accuracy is not None:
        thresholds["route_accuracy"] = args.min_route_accuracy
    if args.min_raw_route_accuracy is not None:
        thresholds["raw_route_accuracy"] = args.min_raw_route_accuracy
    if args.min_raw_slot_f1 is not None:
        thresholds["raw_slot_f1"] = args.min_raw_slot_f1
    if args.min_judge_overall is not None:
        thresholds["judge_overall_avg"] = args.min_judge_overall
    if args.max_service_unavailable_rate is not None:
        max_thresholds["service_unavailable_rate"] = args.max_service_unavailable_rate
    try:
        code = run_evaluation(
            cases_dir=args.cases,
            backend=args.backend,
            out_dir=args.out,
            thresholds=thresholds,
            max_thresholds=max_thresholds,
            mode=args.mode,
            with_judge=args.with_judge,
            baseline_path=args.baseline,
            write_baseline=args.write_baseline,
            regression_tolerance=args.regression_tolerance,
            raw_router_provider_mode=args.raw_router_provider_mode,
            raw_router_prompt_variant=args.raw_router_prompt_variant,
            llm_retry_attempts=args.llm_retry_attempts,
            llm_retry_delay_s=args.llm_retry_delay_s,
            case_delay_s=args.case_delay_s,
            reset_llm_circuit_per_case=args.reset_llm_circuit_per_case,
            checkpoint_dir=args.checkpoint_dir,
            resume=args.resume,
            progress_every=args.progress_every,
            gate_profile_id=args.gate_profile,
            catalog_snapshot_path=args.catalog_snapshot,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print({"files": len(list(Path(args.out).glob("*"))), "out": args.out, "exit_code": code})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
