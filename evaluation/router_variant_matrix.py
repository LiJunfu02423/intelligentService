from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from core.llm_client import reset_llm_circuit_breakers
from evaluation.evaluator import run_evaluation


VARIANT_MATRIX = [
    {
        "name": "function_calling_system",
        "provider_mode": "function_calling",
        "prompt_variant": "system",
    },
    {
        "name": "json_mode_system",
        "provider_mode": "json_mode",
        "prompt_variant": "system",
    },
    {
        "name": "prompt_json_system",
        "provider_mode": "prompt_json",
        "prompt_variant": "system",
    },
    {
        "name": "prompt_json_user_fewshot",
        "provider_mode": "prompt_json",
        "prompt_variant": "user_fewshot",
    },
]


def run_variant_matrix(
    cases_dir: str | Path,
    backend: str,
    out_dir: str | Path,
    with_judge: bool = False,
    llm_retry_attempts: int = 1,
    llm_retry_delay_s: float = 0.0,
    case_delay_s: float = 0.0,
    reset_llm_circuit_per_case: bool = False,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "cases": str(cases_dir),
        "backend": backend,
        "with_judge": with_judge,
        "variants": [],
    }
    for variant in VARIANT_MATRIX:
        reset_llm_circuit_breakers()
        variant_out = out / variant["name"]
        exit_code = run_evaluation(
            cases_dir=cases_dir,
            backend=backend,
            out_dir=variant_out,
            mode="raw-router",
            with_judge=with_judge,
            raw_router_provider_mode=variant["provider_mode"],
            raw_router_prompt_variant=variant["prompt_variant"],
            llm_retry_attempts=llm_retry_attempts,
            llm_retry_delay_s=llm_retry_delay_s,
            case_delay_s=case_delay_s,
            reset_llm_circuit_per_case=reset_llm_circuit_per_case,
        )
        metrics = _first_metrics(variant_out / "report.json")
        summary["variants"].append(
            {
                **variant,
                "exit_code": exit_code,
                "report_dir": str(variant_out),
                "metrics": metrics,
            }
        )
    _write_summary(summary, out)
    return summary


def _first_metrics(report_path: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    reports = report.get("reports", [])
    if not reports:
        return {}
    return dict(reports[0].get("metrics", {}))


def _write_summary(summary: dict[str, Any], out: Path) -> None:
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Raw Router Variant Matrix",
        "",
        f"- backend: {summary['backend']}",
        f"- cases: {summary['cases']}",
        f"- with_judge: {summary['with_judge']}",
        "",
        "| variant | provider_mode | prompt_variant | exit_code | raw_route_accuracy | raw_slot_f1 | raw_missing_required_slot_rate | raw_route_error_counts | judge_overall_avg |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary["variants"]:
        metrics = item.get("metrics", {})
        lines.append(
            "| {name} | {provider_mode} | {prompt_variant} | {exit_code} | {route} | {slot} | {missing} | {errors} | {judge} |".format(
                name=item["name"],
                provider_mode=item["provider_mode"],
                prompt_variant=item["prompt_variant"],
                exit_code=item["exit_code"],
                route=metrics.get("raw_route_accuracy", ""),
                slot=metrics.get("raw_slot_f1", ""),
                missing=metrics.get("raw_missing_required_slot_rate", ""),
                errors=json.dumps(metrics.get("raw_route_error_counts", {}), ensure_ascii=False),
                judge=metrics.get("judge_overall_avg", ""),
            )
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--backend", default="fake", choices=["fake", "official"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--with-judge", action="store_true")
    parser.add_argument("--llm-retry-attempts", type=int, default=1)
    parser.add_argument("--llm-retry-delay-s", type=float, default=0.0)
    parser.add_argument("--case-delay-s", type=float, default=0.0)
    parser.add_argument("--reset-llm-circuit-per-case", action="store_true")
    args = parser.parse_args()

    summary = run_variant_matrix(
        cases_dir=args.cases,
        backend=args.backend,
        out_dir=args.out,
        with_judge=args.with_judge,
        llm_retry_attempts=args.llm_retry_attempts,
        llm_retry_delay_s=args.llm_retry_delay_s,
        case_delay_s=args.case_delay_s,
        reset_llm_circuit_per_case=args.reset_llm_circuit_per_case,
    )
    exit_code = 1 if any(item["exit_code"] != 0 for item in summary["variants"]) else 0
    print({"variants": len(summary["variants"]), "out": args.out, "exit_code": exit_code})
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
