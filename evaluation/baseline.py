from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LOWER_IS_BETTER_METRICS = {
    "latency_p50_ms",
    "latency_p95_ms",
    "route_fallback_rate",
    "raw_missing_required_slot_rate",
    "judge_failed_rate",
    "error_rate",
    "llm_repair_rate",
    "structured_llm_compatibility_fallback_rate",
}


def load_baseline(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    target = Path(path)
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def save_baseline(report: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_regressions(
    current: dict[str, Any],
    baseline: dict[str, Any] | None,
    relative_tolerance: float = 0.05,
) -> list[dict[str, Any]]:
    if not baseline:
        return []
    baseline_by_file: dict[str, dict[str, Any]] = {}
    baseline_by_name: dict[str, dict[str, Any]] = {}
    for item in baseline.get("reports", []):
        case_file = item.get("case_file")
        if not case_file:
            continue
        metrics = item.get("metrics", {})
        baseline_by_file[str(case_file)] = metrics
        baseline_by_name[Path(str(case_file)).name] = metrics
    regressions: list[dict[str, Any]] = []
    for item in current.get("reports", []):
        case_file = str(item.get("case_file") or "")
        baseline_metrics = baseline_by_file.get(case_file) or baseline_by_name.get(Path(case_file).name, {})
        current_metrics = item.get("metrics", {})
        for metric, baseline_value in baseline_metrics.items():
            current_value = current_metrics.get(metric)
            if not _is_number(baseline_value) or not _is_number(current_value) or float(baseline_value) <= 0:
                continue
            if _lower_is_better(metric):
                relative_increase = (float(current_value) - float(baseline_value)) / float(baseline_value)
                if relative_increase > relative_tolerance:
                    regressions.append(
                        {
                            "case_file": case_file,
                            "metric": metric,
                            "baseline": baseline_value,
                            "current": current_value,
                            "relative_increase": round(relative_increase, 4),
                        }
                    )
                continue
            relative_drop = (float(baseline_value) - float(current_value)) / float(baseline_value)
            if relative_drop > relative_tolerance:
                regressions.append(
                    {
                        "case_file": case_file,
                        "metric": metric,
                        "baseline": baseline_value,
                        "current": current_value,
                        "relative_drop": round(relative_drop, 4),
                    }
                )
    return regressions


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _lower_is_better(metric: str) -> bool:
    return (
        metric in LOWER_IS_BETTER_METRICS
        or metric.endswith("_ms")
        or metric.endswith("_error_rate")
        or metric.endswith("_failed_rate")
        or metric.endswith("_fallback_rate")
    )
