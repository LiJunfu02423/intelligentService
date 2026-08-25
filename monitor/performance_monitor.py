from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


def _percentile(values: list[int], p: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    if low == high:
        return ordered[low]
    return int(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))


@dataclass
class PerformanceMonitor:
    backend_info: dict[str, str]
    started_at: float = field(default_factory=time.time)
    total_chat_requests: int = 0
    chat_errors: int = 0
    quality_gate_block_count: int = 0
    tool_error_count: int = 0
    tool_calls_total: int = 0
    llm_calls_total: int = 0
    llm_transport_attempt_count: int = 0
    llm_transport_failure_count: int = 0
    llm_transport_retry_attempt_count: int = 0
    llm_unavailable_count: int = 0
    structured_llm_call_count: int = 0
    structured_llm_schema_evaluable_count: int = 0
    structured_llm_schema_unobserved_count: int = 0
    structured_llm_schema_valid_count: int = 0
    structured_llm_contract_failure_count: int = 0
    structured_llm_protocol_invalid_count: int = 0
    structured_llm_schema_invalid_count: int = 0
    structured_llm_native_function_calling_count: int = 0
    structured_llm_compatibility_fallback_count: int = 0
    skill_selection_contract_count: int = 0
    skill_selected_total: int = 0
    memory_use_plan_contract_count: int = 0
    memory_selected_total: int = 0
    memory_actual_used_total: int = 0
    answer_obligation_contract_count: int = 0
    answer_obligation_required_count: int = 0
    answer_obligation_covered_count: int = 0
    answer_obligation_uncovered_count: int = 0
    answer_obligation_repair_count: int = 0
    route_fallback_count: int = 0
    route_source_counts: dict[str, int] = field(default_factory=dict)
    route_error_counts: dict[str, int] = field(default_factory=dict)
    latencies_ms: list[int] = field(default_factory=list)
    llm_latencies_ms: list[int] = field(default_factory=list)
    llm_transport_latencies_ms: list[int] = field(default_factory=list)
    subgraph_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    business_agent_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    last_anomaly_at: dict[str, float] = field(default_factory=dict)
    suggestions: list[dict[str, str | int]] = field(default_factory=list)
    recent_traces: list[dict[str, str]] = field(default_factory=list)

    def record_chat(self, metadata: dict[str, Any], success: bool = True) -> None:
        self.total_chat_requests += 1
        if not success:
            self.chat_errors += 1
        self.latencies_ms.append(int(metadata.get("timings", {}).get("total_ms", 0)))
        self.llm_calls_total += int(metadata.get("llm_calls", 0))
        trace_id = metadata.get("trace_id")
        if isinstance(trace_id, str) and trace_id:
            self.recent_traces.append({"trace_id": trace_id, "route": str(metadata.get("primary_route") or "")})
            self.recent_traces = self.recent_traces[-100:]
        route_source = self._route_source_from_metadata(metadata)
        self.route_source_counts[route_source] = self.route_source_counts.get(route_source, 0) + 1
        if metadata.get("llm_unavailable") or route_source == "llm_unavailable":
            self.llm_unavailable_count += 1
        route_error_code = metadata.get("route_error_code")
        if isinstance(route_error_code, str) and route_error_code:
            self.route_error_counts[route_error_code] = self.route_error_counts.get(route_error_code, 0) + 1
        if metadata.get("route_fallback") or route_source in {"heuristic_fallback", "circuit_open"}:
            self.route_fallback_count += 1
        if metadata.get("quality_gate", {}).get("blocked"):
            self.quality_gate_block_count += 1
        if isinstance(metadata.get("subgraph_stats"), dict):
            self.subgraph_stats = metadata["subgraph_stats"]
        if isinstance(metadata.get("tool_stats"), dict):
            self.tool_stats = metadata["tool_stats"]
        if isinstance(metadata.get("business_agent_stats"), dict):
            self.business_agent_stats = metadata["business_agent_stats"]
        for span in metadata.get("spans", []):
            if span.get("kind") == "llm":
                self.llm_latencies_ms.append(int(span.get("latency_ms", 0)))
                if span.get("structured_output") is True:
                    self.structured_llm_call_count += 1
                    if _schema_validation_observed(span):
                        self.structured_llm_schema_evaluable_count += 1
                        if span.get("schema_valid") is True:
                            self.structured_llm_schema_valid_count += 1
                        elif span.get("schema_valid") is False:
                            self.structured_llm_contract_failure_count += 1
                            error_code = str(span.get("error_code") or "")
                            if error_code in {
                                "llm_schema_invalid",
                                "llm_json_parse_failed",
                                "invalid_llm_output",
                                "llm_structured_tool_call_missing",
                            }:
                                self.structured_llm_protocol_invalid_count += 1
                            if error_code == "llm_schema_invalid":
                                self.structured_llm_schema_invalid_count += 1
                    else:
                        self.structured_llm_schema_unobserved_count += 1
                    if span.get("structured_output_mode") == "function_calling":
                        self.structured_llm_native_function_calling_count += 1
                    if span.get("structured_output_fallback") is True:
                        self.structured_llm_compatibility_fallback_count += 1
            elif span.get("kind") == "llm_transport":
                self.llm_transport_attempt_count += 1
                self.llm_transport_latencies_ms.append(int(span.get("latency_ms", 0)))
                if not span.get("success", True):
                    self.llm_transport_failure_count += 1
                if span.get("transport_retry") is True:
                    self.llm_transport_retry_attempt_count += 1
            if span.get("kind") == "tool":
                self.tool_calls_total += 1
                if not span.get("success", True):
                    self.tool_error_count += 1
            if span.get("kind") == "workflow_event":
                self._record_workflow_contract_event(span)
        self._refresh_suggestions()

    def record_registry_stats(
        self,
        subgraph_stats: dict[str, dict[str, Any]] | None = None,
        business_agent_stats: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        if isinstance(subgraph_stats, dict):
            self.subgraph_stats = subgraph_stats
        if isinstance(business_agent_stats, dict):
            self.business_agent_stats = business_agent_stats

    def _record_workflow_contract_event(self, span: dict[str, Any]) -> None:
        name = str(span.get("name") or "")
        if name == "skill_selection":
            self.skill_selection_contract_count += 1
            self.skill_selected_total += _nonnegative_int(span.get("selected_count"))
        elif name == "memory_use_plan":
            self.memory_use_plan_contract_count += 1
            self.memory_selected_total += _nonnegative_int(span.get("selected_count"))
            self.memory_actual_used_total += _nonnegative_int(span.get("actual_used_count"))
        elif name == "answer_obligation_contract":
            self.answer_obligation_contract_count += 1
            required = _nonnegative_int(span.get("required_count"))
            covered = min(required, _nonnegative_int(span.get("covered_count")))
            self.answer_obligation_required_count += required
            self.answer_obligation_covered_count += covered
            self.answer_obligation_uncovered_count += required - covered
            if span.get("repair_used") is True:
                self.answer_obligation_repair_count += 1

    def record_alerts(self, alerts: list[dict[str, Any]]) -> None:
        if not alerts:
            return
        now = time.time()
        for alert in alerts:
            item = dict(alert)
            item.setdefault("timestamp", now)
            item["resolved"] = item.get("status") == "resolved"
            kind = str(item.get("kind") or item.get("metric") or "unknown")
            self.last_anomaly_at[kind] = float(item["timestamp"])
            alert_id = item.get("id")
            if isinstance(alert_id, str) and alert_id:
                for index, existing in enumerate(self.alerts):
                    if existing.get("id") == alert_id:
                        self.alerts[index] = {**existing, **item}
                        break
                else:
                    self.alerts.append(item)
            else:
                self.alerts.append(item)
        if len(self.alerts) > 100:
            self.alerts = self.alerts[-100:]
        self._refresh_suggestions()

    def recent_trace_ids(self, *, route: object = None, limit: int = 5) -> list[str]:
        selected = [
            item["trace_id"]
            for item in reversed(self.recent_traces)
            if not route or item.get("route") == str(route)
        ]
        return list(dict.fromkeys(selected))[: max(1, min(20, int(limit)))]

    def snapshot(self) -> dict[str, Any]:
        requests = self.total_chat_requests
        route_fallback_rate = self.route_fallback_count / requests if requests else 0
        return {
            "service_status": "ok",
            "uptime_seconds": int(time.time() - self.started_at),
            "total_chat_requests": requests,
            "error_rate": self.chat_errors / requests if requests else 0,
            "latency_p50_ms": _percentile(self.latencies_ms, 50),
            "latency_p95_ms": _percentile(self.latencies_ms, 95),
            "llm_calls_avg": self.llm_calls_total / requests if requests else 0,
            "llm_transport_attempts_total": self.llm_transport_attempt_count,
            "llm_transport_failure_count": self.llm_transport_failure_count,
            "llm_transport_retry_attempts_total": self.llm_transport_retry_attempt_count,
            "llm_transport_attempts_avg": self.llm_transport_attempt_count / requests if requests else 0,
            "llm_transport_failure_rate": (
                self.llm_transport_failure_count / self.llm_transport_attempt_count
                if self.llm_transport_attempt_count
                else 0.0
            ),
            "llm_transport_latency_p50_ms": _percentile(self.llm_transport_latencies_ms, 50),
            "llm_transport_latency_p95_ms": _percentile(self.llm_transport_latencies_ms, 95),
            "llm_unavailable_count": self.llm_unavailable_count,
            "structured_llm_call_count": self.structured_llm_call_count,
            "structured_llm_schema_evaluable_count": self.structured_llm_schema_evaluable_count,
            "structured_llm_schema_unobserved_count": self.structured_llm_schema_unobserved_count,
            "structured_llm_schema_valid_count": self.structured_llm_schema_valid_count,
            "structured_llm_contract_failure_count": self.structured_llm_contract_failure_count,
            "structured_llm_protocol_invalid_count": self.structured_llm_protocol_invalid_count,
            "structured_llm_schema_invalid_count": self.structured_llm_schema_invalid_count,
            "structured_llm_contract_success_rate": (
                self.structured_llm_schema_valid_count / self.structured_llm_schema_evaluable_count
                if self.structured_llm_schema_evaluable_count
                else None
            ),
            "structured_llm_contract_failure_rate": (
                self.structured_llm_contract_failure_count / self.structured_llm_schema_evaluable_count
                if self.structured_llm_schema_evaluable_count
                else None
            ),
            "structured_llm_protocol_invalid_rate": (
                self.structured_llm_protocol_invalid_count / self.structured_llm_schema_evaluable_count
                if self.structured_llm_schema_evaluable_count
                else None
            ),
            "structured_llm_schema_valid_rate": (
                self.structured_llm_schema_valid_count / self.structured_llm_schema_evaluable_count
                if self.structured_llm_schema_evaluable_count
                else None
            ),
            "structured_llm_schema_invalid_rate": (
                self.structured_llm_schema_invalid_count / self.structured_llm_schema_evaluable_count
                if self.structured_llm_schema_evaluable_count
                else None
            ),
            "structured_llm_schema_unobserved_rate": (
                self.structured_llm_schema_unobserved_count / self.structured_llm_call_count
                if self.structured_llm_call_count
                else None
            ),
            "structured_llm_native_function_calling_rate": (
                self.structured_llm_native_function_calling_count / self.structured_llm_call_count
                if self.structured_llm_call_count
                else None
            ),
            "structured_llm_compatibility_fallback_rate": (
                self.structured_llm_compatibility_fallback_count / self.structured_llm_call_count
                if self.structured_llm_call_count
                else None
            ),
            "skill_selection_contract_count": self.skill_selection_contract_count,
            "skill_selected_total": self.skill_selected_total,
            "memory_use_plan_contract_count": self.memory_use_plan_contract_count,
            "memory_selected_total": self.memory_selected_total,
            "memory_actual_used_total": self.memory_actual_used_total,
            "answer_obligation_contract_count": self.answer_obligation_contract_count,
            "answer_obligation_required_count": self.answer_obligation_required_count,
            "answer_obligation_covered_count": self.answer_obligation_covered_count,
            "answer_obligation_uncovered_count": self.answer_obligation_uncovered_count,
            "answer_obligation_uncovered_rate": (
                self.answer_obligation_uncovered_count / self.answer_obligation_required_count
                if self.answer_obligation_required_count
                else None
            ),
            "answer_obligation_repair_count": self.answer_obligation_repair_count,
            "answer_obligation_repair_rate": (
                self.answer_obligation_repair_count / self.answer_obligation_contract_count
                if self.answer_obligation_contract_count
                else None
            ),
            "route_source_counts": dict(self.route_source_counts),
            "route_error_counts": dict(self.route_error_counts),
            "route_fallback_rate": route_fallback_rate,
            "deterministic_override_rate": self.route_source_counts.get("deterministic_override", 0) / requests if requests else 0,
            "safety_override_rate": self.route_source_counts.get("safety_override", 0) / requests if requests else 0,
            "llm_router_penalty": self._llm_router_penalty(route_fallback_rate),
            "quality_gate_block_count": self.quality_gate_block_count,
            "tool_error_count": self.tool_error_count,
            "subgraph_stats": dict(self.subgraph_stats),
            "tool_stats": dict(self.tool_stats),
            "business_agent_stats": dict(self.business_agent_stats),
            "alert_count": len(self.alerts),
            "alerts": list(self.alerts[-20:]),
            "active_alerts": [item for item in self.alerts[-20:] if not item.get("resolved", False)],
            "last_anomaly_at": dict(self.last_anomaly_at),
            "suggestions": list(self.suggestions),
            **self.backend_info,
        }

    def summary(self) -> dict[str, Any]:
        return self.snapshot()

    def subgraph_penalties(self) -> dict[str, float]:
        penalties: dict[str, float] = {}
        for route, stats in self.subgraph_stats.items():
            success_rate = float(stats.get("success_rate", 1.0))
            avg_ms = float(stats.get("avg_ms", 0.0))
            penalty = 0.0
            if success_rate < 0.85:
                penalty += min(0.5, (0.85 - success_rate) * 2)
            if avg_ms > 5000:
                penalty += min(0.4, (avg_ms - 5000) / 10000)
            penalties[route] = round(min(0.9, max(0.0, penalty)), 4)
        return penalties

    def prometheus_text(self) -> str:
        snapshot = self.snapshot()
        lines = [
            f"chat_requests_total {self.total_chat_requests}",
            f"chat_errors_total {self.chat_errors}",
            f"chat_latency_ms_p50 {snapshot['latency_p50_ms']}",
            f"chat_latency_ms_p95 {snapshot['latency_p95_ms']}",
            f"llm_calls_total {self.llm_calls_total}",
            f"llm_transport_attempts_total {self.llm_transport_attempt_count}",
            f"llm_transport_failures_total {self.llm_transport_failure_count}",
            f"llm_transport_retry_attempts_total {self.llm_transport_retry_attempt_count}",
            f"llm_unavailable_total {self.llm_unavailable_count}",
            f"structured_llm_calls_total {self.structured_llm_call_count}",
            f"structured_llm_schema_evaluable_total {self.structured_llm_schema_evaluable_count}",
            f"structured_llm_schema_unobserved_total {self.structured_llm_schema_unobserved_count}",
            f"structured_llm_schema_valid_total {self.structured_llm_schema_valid_count}",
            f"structured_llm_contract_failed_total {self.structured_llm_contract_failure_count}",
            f"structured_llm_protocol_invalid_total {self.structured_llm_protocol_invalid_count}",
            f"structured_llm_schema_invalid_total {self.structured_llm_schema_invalid_count}",
            f"structured_llm_native_function_calling_total {self.structured_llm_native_function_calling_count}",
            f"structured_llm_compatibility_fallback_total {self.structured_llm_compatibility_fallback_count}",
            f"skill_selection_contracts_total {self.skill_selection_contract_count}",
            f"skills_selected_total {self.skill_selected_total}",
            f"memory_use_plan_contracts_total {self.memory_use_plan_contract_count}",
            f"memory_selected_total {self.memory_selected_total}",
            f"memory_actual_used_total {self.memory_actual_used_total}",
            f"answer_obligation_contracts_total {self.answer_obligation_contract_count}",
            f"answer_obligation_required_total {self.answer_obligation_required_count}",
            f"answer_obligation_covered_total {self.answer_obligation_covered_count}",
            f"answer_obligation_uncovered_total {self.answer_obligation_uncovered_count}",
            f"answer_obligation_repairs_total {self.answer_obligation_repair_count}",
            f"llm_latency_ms_p50 {_percentile(self.llm_latencies_ms, 50)}",
            f"tool_calls_total {self.tool_calls_total}",
            f"route_fallback_total {self.route_fallback_count}",
            f"monitor_alerts_total {len(self.alerts)}",
            f"llm_router_penalty {snapshot['llm_router_penalty']}",
            f"quality_gate_blocks_total {self.quality_gate_block_count}",
        ]
        for route_source, count in sorted(self.route_source_counts.items()):
            lines.append(f"route_source_{route_source}_total {count}")
        for route_error, count in sorted(self.route_error_counts.items()):
            lines.append(f"route_error_{route_error}_total {count}")
        for route, stats in sorted(self.subgraph_stats.items()):
            if "success_rate" in stats:
                lines.append(f"subgraph_{route}_success_rate {stats['success_rate']}")
            if "routing_score" in stats:
                lines.append(f"subgraph_{route}_routing_score {stats['routing_score']}")
        for tool, stats in sorted(self.tool_stats.items()):
            if "success_rate" in stats:
                lines.append(f"tool_{tool}_success_rate {stats['success_rate']}")
            if "failed" in stats:
                lines.append(f"tool_{tool}_failed_total {stats['failed']}")
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _route_source_from_metadata(metadata: dict[str, Any]) -> str:
        route_source = metadata.get("route_source")
        if isinstance(route_source, str) and route_source:
            return route_source
        if metadata.get("route_fallback"):
            return "heuristic_fallback"
        return "llm_valid"
    def _llm_router_penalty(self, route_fallback_rate: float) -> float:
        latency_p95 = _percentile(self.latencies_ms, 95)
        latency_penalty = max(0.0, min(0.3, (latency_p95 - 5000) / 10000)) if latency_p95 > 5000 else 0.0
        return max(0.1, 1.0 - min(0.7, route_fallback_rate * 0.7) - latency_penalty)

    def _refresh_suggestions(self) -> None:
        suggestions: list[dict[str, str | int]] = []
        for route, stats in self.subgraph_stats.items():
            success_rate = float(stats.get("success_rate", 1.0))
            total = int(stats.get("total", 0))
            if success_rate < 0.85 and total >= 10:
                suggestions.append(
                    {
                        "title": f"业务子图 {route} 成功率偏低",
                        "action": "检查该 route 的工具依赖、SOP、缺槽澄清和 fallback 话术。",
                        "priority": 8,
                    }
                )
        for tool, stats in self.tool_stats.items():
            success_rate = float(stats.get("success_rate", 1.0))
            consecutive_fails = int(stats.get("consecutive_fails", 0))
            if consecutive_fails >= 3 or success_rate < 0.90:
                suggestions.append(
                    {
                        "title": f"工具 {tool} 稳定性偏低",
                        "action": "检查工具数据源、timeout、fallback 和 circuit breaker 配置。",
                        "priority": 9,
                    }
                )
        self.suggestions = sorted(suggestions, key=lambda item: -int(item["priority"]))[:10]


def _schema_validation_observed(span: dict[str, Any]) -> bool:
    if "schema_validation_observed" in span:
        return span.get("schema_validation_observed") is True
    return span.get("schema_valid") is not None


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0
