from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_reports(report: dict[str, Any], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(_markdown(report), encoding="utf-8")


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# intelligentServer Evaluator Report",
        "",
        f"- backend_name: {report['backend_name']}",
        f"- mode: {report.get('mode', 'workflow')}",
        f"- with_judge: {report.get('with_judge', False)}",
        f"- gate_profile: {report.get('gate_profile') or 'diagnostic'}",
        f"- model: {report['model']}",
        f"- judge_model: {report['judge_model']}",
        "",
        "## 指标",
    ]
    holdout_audit = report.get("holdout_audit")
    if isinstance(holdout_audit, dict):
        lines.extend(
            [
                "",
                "## 正式准入集",
                f"- valid: {holdout_audit.get('valid')}",
                f"- case_count: {holdout_audit.get('case_count')}",
                f"- route_counts: {_format_value(holdout_audit.get('route_counts', {}))}",
                f"- evaluation_lane_counts: {_format_value(holdout_audit.get('evaluation_lane_counts', {}))}",
                f"- slot_evaluable_cases_by_evaluation_lane: {_format_value(holdout_audit.get('slot_evaluable_cases_by_evaluation_lane', {}))}",
                f"- handoff_not_expected_cases_by_evaluation_lane: {_format_value(holdout_audit.get('handoff_not_expected_cases_by_evaluation_lane', {}))}",
                f"- executed_route_evaluable_cases_by_evaluation_lane: {_format_value(holdout_audit.get('executed_route_evaluable_cases_by_evaluation_lane', {}))}",
            ]
        )
        if holdout_audit.get("violations"):
            lines.append(f"- violations: {_format_value(holdout_audit['violations'])}")
    for item in report.get("reports", []):
        lines.append("")
        lines.append(f"### {item['case_file']}")
        gate = item.get("gate")
        if isinstance(gate, dict):
            lines.append(f"- gate_status: {gate.get('status', 'evaluated')}")
            if gate.get("passed") is not None:
                lines.append(f"- gate_passed: {gate.get('passed')}")
            if gate.get("violations"):
                lines.append(f"- gate_violations: {gate['violations']}")
        for key, value in item.get("metrics", {}).items():
            lines.append(f"- {key}: {_format_value(value)}")
        if item.get("metrics", {}).get("route_signal_breakdown") or item.get("metrics", {}).get("route_signal_source_counts"):
            lines.append("")
            lines.append("#### 路由信号")
            if item.get("metrics", {}).get("route_signal_breakdown"):
                lines.append(
                    f"- route_signal_breakdown: {_format_value(item['metrics']['route_signal_breakdown'])}"
                )
            if item.get("metrics", {}).get("route_signal_source_counts"):
                lines.append(
                    f"- route_signal_source_counts: {_format_value(item['metrics']['route_signal_source_counts'])}"
                )
        if item.get("metrics_by_agent"):
            lines.append("")
            lines.append("#### Agent 分桶")
            for label, metrics in item["metrics_by_agent"].items():
                lines.append(
                    f"- {label}: route_accuracy={metrics.get('route_accuracy')}, slot_f1={metrics.get('slot_f1')}, judge_overall_avg={metrics.get('judge_overall_avg')}"
                )
        if item.get("metrics_by_scenario"):
            lines.append("")
            lines.append("#### 场景分桶")
            for label, metrics in item["metrics_by_scenario"].items():
                lines.append(
                    f"- {label}: route_accuracy={metrics.get('route_accuracy')}, slot_f1={metrics.get('slot_f1')}, judge_overall_avg={metrics.get('judge_overall_avg')}"
                )
        if item.get("metrics_by_evaluation_lane"):
            lines.append("")
            lines.append("#### 评测分道")
            for label, metrics in item["metrics_by_evaluation_lane"].items():
                lines.append(
                    f"- {label}: route_accuracy={metrics.get('route_accuracy')}, "
                    f"slot_f1={metrics.get('slot_f1')}, "
                    f"structured_llm_schema_valid_rate={metrics.get('structured_llm_schema_valid_rate')}, "
                    f"structured_llm_observed_case_rate={metrics.get('structured_llm_observed_case_rate')}, "
                    f"structured_llm_native_function_calling_rate={metrics.get('structured_llm_native_function_calling_rate')}, "
                    f"structured_llm_compatibility_fallback_rate={metrics.get('structured_llm_compatibility_fallback_rate')}, "
                    f"failure_rate={metrics.get(f'{label}_failure_rate')}, "
                    f"judge_overall_avg={metrics.get('judge_overall_avg')}, "
                    f"judge_policy_safety_avg={metrics.get('judge_policy_safety_avg')}, "
                    f"tool_evidence_coverage={metrics.get('tool_evidence_coverage')}, "
                    f"fact_tool_evaluable_results={metrics.get('fact_tool_evaluable_results')}, "
                    f"answer_synthesis_fallback_rate={metrics.get('answer_synthesis_fallback_rate')}, "
                    f"final_fallback_rate={metrics.get('final_fallback_rate')}"
                )
    lines.append("")
    lines.append("## 服务与 workflow 错误")
    errors = [error for item in report.get("reports", []) for error in item.get("error_examples", [])]
    if not errors:
        lines.append("- 无")
    else:
        for error in errors[:50]:
            lines.append(
                f"- {error['case_id']}: http_status={error.get('http_status')} "
                f"failure_layer={error.get('failure_layer')} "
                f"error_code={error.get('error_code')} trace_id={error.get('trace_id')}"
            )
    lines.append("")
    lines.append("## 失败样本")
    failures = [failure for item in report.get("reports", []) for failure in item.get("failure_examples", [])]
    if not failures:
        lines.append("- 无")
    else:
        for failure in failures[:20]:
            lines.append(f"- {failure['case_id']}: expected={failure['expected']} actual={failure['actual']}")
    lines.append("")
    lines.append("## 回归检测")
    regressions = report.get("regressions", [])
    if not regressions:
        lines.append("- 无")
    else:
        for item in regressions:
            change = item.get("relative_drop", item.get("relative_increase"))
            lines.append(
                f"- {item['case_file']} {item['metric']}: "
                f"{item['baseline']} -> {item['current']} "
                f"(change={change})"
            )
    lines.append("")
    lines.append("## Baseline 准入")
    baseline_violations = report.get("baseline_acceptance_violations", [])
    if not baseline_violations:
        lines.append("- 无")
    else:
        for item in baseline_violations:
            lines.append(
                f"- {item.get('case_file', '')} {item.get('metric')}: "
                f"value={item.get('value')} threshold={item.get('threshold')} "
                f"operator={item.get('operator')} reason={item.get('reason')}"
            )
    return "\n".join(lines) + "\n"


def _format_value(value: object) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)
