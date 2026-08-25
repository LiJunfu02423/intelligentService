from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Any


DEFAULT_THRESHOLDS = {
    "latency_p95_ms": 8000,
    "error_rate": 0.1,
    "route_fallback_rate": 0.2,
    "structured_llm_schema_invalid_rate": 0.02,
    "structured_llm_protocol_invalid_rate": 0.02,
    "tool_error_count": 3,
    "quality_gate_block_count": 3,
    "answer_obligation_uncovered_rate": 0.01,
    "answer_obligation_repair_rate": 0.10,
}


@dataclass
class AnomalyDetector:
    window: int = 60
    sensitivity: float = 2.5
    min_samples: int = 6
    _history: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False)

    def record(self, metric: str, value: float) -> dict[str, Any] | None:
        buf = self._history.setdefault(metric, deque(maxlen=self.window))
        buf.append(float(value))
        if len(buf) < max(3, min(self.min_samples, self.window)):
            return None
        mean = statistics.mean(buf)
        stdev = statistics.stdev(buf) if len(buf) > 1 else 0.0
        if stdev == 0:
            return None
        z_score = abs(float(value) - mean) / stdev
        if z_score <= self.sensitivity:
            return None
        severity = "critical" if z_score >= self.sensitivity * 1.8 else "warning"
        kind = "latency_spike" if "latency" in metric else "metric_spike"
        return {
            "kind": kind,
            "metric": metric,
            "title": f"{metric} 异常波动",
            "severity": severity,
            "value": float(value),
            "threshold": {
                "window": self.window,
                "sensitivity": self.sensitivity,
            },
            "mean": round(float(mean), 4),
            "stdev": round(float(stdev), 4),
            "z_score": round(float(z_score), 2),
            "message": f"{metric} 最近窗口内出现异常波动，建议检查路由串行调用、工具耗时和下游依赖。",
        }


def detect_anomalies_from_series(series: dict[str, list[float]], detector: AnomalyDetector | None = None) -> list[dict[str, Any]]:
    detector = detector or AnomalyDetector()
    alerts: list[dict[str, Any]] = []
    for metric, values in series.items():
        if not isinstance(values, list):
            continue
        for value in values:
            alert = detector.record(metric, float(value))
            if alert:
                alerts.append(alert)
    return alerts


def detect_anomalies(snapshot: dict[str, Any], thresholds: dict[str, float] | None = None) -> list[dict[str, Any]]:
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    alerts: list[dict[str, Any]] = []

    _maybe_add_metric_alert(
        alerts,
        kind="latency_p95_ms",
        title="p95 延迟超阈值",
        severity="warning",
        metric_value=float(snapshot.get("latency_p95_ms", 0)),
        threshold=float(limits["latency_p95_ms"]),
        message="最近的请求延迟偏高，建议检查路由串行调用和工具耗时。",
    )
    _maybe_add_metric_alert(
        alerts,
        kind="error_rate",
        title="错误率超阈值",
        severity="critical",
        metric_value=float(snapshot.get("error_rate", 0)),
        threshold=float(limits["error_rate"]),
        message="最近的失败率偏高，建议检查 LLM、工具和路由回退。",
    )
    _maybe_add_metric_alert(
        alerts,
        kind="route_fallback_rate",
        title="路由回退偏高",
        severity="warning",
        metric_value=float(snapshot.get("route_fallback_rate", 0)),
        threshold=float(limits["route_fallback_rate"]),
        message="路由回退比例偏高，建议检查 LLM 路由质量和兜底策略。",
    )
    structured_schema_invalid_rate = snapshot.get("structured_llm_schema_invalid_rate")
    if structured_schema_invalid_rate is not None:
        _maybe_add_metric_alert(
            alerts,
            kind="structured_llm_schema_invalid_rate",
            title="结构化协议失败率超阈值",
            severity="critical",
            metric_value=float(structured_schema_invalid_rate),
            threshold=float(limits["structured_llm_schema_invalid_rate"]),
            message="结构化 LLM 输出未通过客户端 schema 校验，建议检查 Function Calling 兼容性、模型输出和 schema 版本。",
        )
    structured_protocol_invalid_rate = snapshot.get("structured_llm_protocol_invalid_rate")
    if structured_protocol_invalid_rate is not None:
        _maybe_add_metric_alert(
            alerts,
            kind="structured_llm_protocol_invalid_rate",
            title="结构化协议格式失败率超阈值",
            severity="critical",
            metric_value=float(structured_protocol_invalid_rate),
            threshold=float(limits["structured_llm_protocol_invalid_rate"]),
            message="结构化 LLM 输出存在 JSON 解析、工具调用名或工具调用缺失问题，建议检查 Function Calling 兼容性和回退模式。",
        )
    _maybe_add_metric_alert(
        alerts,
        kind="tool_error_count",
        title="工具错误累积",
        severity="warning",
        metric_value=float(snapshot.get("tool_error_count", 0)),
        threshold=float(limits["tool_error_count"]),
        message="工具错误持续累积，建议检查供应商、超时和熔断配置。",
    )
    _maybe_add_metric_alert(
        alerts,
        kind="quality_gate_block_count",
        title="质量门禁拦截偏多",
        severity="warning",
        metric_value=float(snapshot.get("quality_gate_block_count", 0)),
        threshold=float(limits["quality_gate_block_count"]),
        message="质量门禁拦截偏多，建议检查 Evidence 约束和 fallback 文案。",
    )
    for metric, title, threshold_key, message in [
        (
            "answer_obligation_uncovered_rate",
            "答案义务覆盖缺失",
            "answer_obligation_uncovered_rate",
            "答案义务合同出现未覆盖项，建议检查上游事实、记忆选择和答案合成账本。",
        ),
        (
            "answer_obligation_repair_rate",
            "答案义务修复率偏高",
            "answer_obligation_repair_rate",
            "答案合成经常需要义务修复，建议检查 Function Calling 输出与义务合同的一致性。",
        ),
    ]:
        value = snapshot.get(metric)
        if value is not None:
            _maybe_add_metric_alert(
                alerts,
                kind=metric,
                title=title,
                severity="warning",
                metric_value=float(value),
                threshold=float(limits[threshold_key]),
                message=message,
            )

    for route, stats in snapshot.get("subgraph_stats", {}).items():
        if not isinstance(stats, dict):
            continue
        total = int(stats.get("total", 0))
        success_rate = float(stats.get("success_rate", 1.0))
        avg_ms = float(stats.get("avg_ms", 0.0))
        fallback = int(stats.get("fallback", 0))
        if total >= 10 and (success_rate < 0.85 or avg_ms > 5000):
            alerts.append(
                {
                    "kind": "subgraph_health",
                    "route": route,
                    "title": f"子图 {route} 健康度下降",
                    "severity": "warning",
                    "metric": "subgraph_stats",
                    "value": {"success_rate": success_rate, "avg_ms": avg_ms, "fallback": fallback},
                    "threshold": {"success_rate": 0.85, "avg_ms": 5000},
                    "message": "该业务子图最近表现偏弱，建议检查 SOP、技能注入和工具依赖。",
                }
            )

    for route, stats in snapshot.get("business_agent_stats", {}).items():
        if not isinstance(stats, dict):
            continue
        total = int(stats.get("total", 0))
        success_rate = float(stats.get("success_rate", 1.0))
        fallback = int(stats.get("fallback", 0))
        if total >= 10 and (success_rate < 0.85 or fallback >= 3):
            alerts.append(
                {
                    "kind": "business_agent_fallback",
                    "route": route,
                    "title": f"业务 Agent {route} 兜底偏多",
                    "severity": "warning",
                    "metric": "business_agent_stats",
                    "value": {"success_rate": success_rate, "fallback": fallback},
                    "threshold": {"success_rate": 0.85, "fallback": 3},
                    "message": "该业务 Agent 最近兜底较多，建议检查专门策略、话术和工具序列。",
                }
            )

    return alerts


def _maybe_add_metric_alert(
    alerts: list[dict[str, Any]],
    kind: str,
    title: str,
    severity: str,
    metric_value: float,
    threshold: float,
    message: str,
) -> None:
    if metric_value < threshold:
        return
    alerts.append(
        {
            "kind": kind,
            "title": title,
            "severity": severity,
            "metric": kind,
            "value": metric_value,
            "threshold": threshold,
            "message": message,
        }
    )


__all__ = ["AnomalyDetector", "DEFAULT_THRESHOLDS", "detect_anomalies", "detect_anomalies_from_series"]
