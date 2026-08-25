from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluator import (
    OFFICIAL_BASELINE_MAX_THRESHOLDS,
    OFFICIAL_BASELINE_MIN_THRESHOLDS,
    run_evaluation,
)
from evaluation.phase45_quality_gate_gate import (
    evaluate_phase45_quality_gate,
    load_latest_checkpoint_records,
)
from scripts.run_official_v20_smoke import _configure_official_backend


def _resolve_catalog_snapshot(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _phase45_gate_result(cases_path: str | Path, out_dir: str | Path) -> dict[str, object]:
    resolved_cases = Path(cases_path)
    expected_case_ids = {
        row["case_id"]
        for line in resolved_cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
        if isinstance(row.get("case_id"), str) and row["case_id"]
    }
    resolved_out = Path(out_dir)
    result = evaluate_phase45_quality_gate(
        records=load_latest_checkpoint_records(resolved_out / "checkpoint.jsonl"),
        expected_case_ids=expected_case_ids,
    )
    target = resolved_out / "phase45_quality_gate.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", default="workflow", choices=["workflow", "raw-router"])
    parser.add_argument("--with-judge", action="store_true")
    parser.add_argument("--case-delay-s", type=float, default=1.0)
    parser.add_argument("--llm-retry-delay-s", type=float, default=1.0)
    parser.add_argument("--llm-retry-attempts", type=int, default=3)
    parser.add_argument("--max-service-unavailable-rate", type=float, default=0.05)
    parser.add_argument("--catalog-snapshot")
    parser.add_argument("--phase45-quality-gate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress-every", type=int, default=1)
    args = parser.parse_args()

    _configure_official_backend()
    official_max_thresholds = dict(OFFICIAL_BASELINE_MAX_THRESHOLDS)
    official_max_thresholds["service_unavailable_rate"] = args.max_service_unavailable_rate
    exit_code = run_evaluation(
        cases_dir=ROOT / args.cases,
        out_dir=ROOT / args.out,
        backend="official",
        mode=args.mode,
        with_judge=args.with_judge,
        thresholds=dict(OFFICIAL_BASELINE_MIN_THRESHOLDS),
        llm_retry_attempts=args.llm_retry_attempts,
        llm_retry_delay_s=args.llm_retry_delay_s,
        case_delay_s=args.case_delay_s,
        reset_llm_circuit_per_case=True,
        max_thresholds=official_max_thresholds,
        checkpoint_dir=ROOT / args.out,
        resume=args.resume,
        progress_every=args.progress_every,
        catalog_snapshot_path=_resolve_catalog_snapshot(args.catalog_snapshot),
    )
    phase45_gate = None
    if args.phase45_quality_gate:
        phase45_gate = _phase45_gate_result(ROOT / args.cases, ROOT / args.out)
        if not phase45_gate["passed"]:
            exit_code = 1
    summary = {
        "cases": args.cases,
        "out": args.out,
        "mode": args.mode,
        "with_judge": args.with_judge,
        "llm_retry_attempts": args.llm_retry_attempts,
        "llm_retry_delay_s": args.llm_retry_delay_s,
        "case_delay_s": args.case_delay_s,
        "catalog_snapshot": args.catalog_snapshot,
        "resume": args.resume,
        "progress_every": args.progress_every,
        "phase45_quality_gate": phase45_gate,
        "exit_code": exit_code,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
