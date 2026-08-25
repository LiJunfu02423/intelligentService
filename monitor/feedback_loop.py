from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from monitor.alert_manager import AlertManager
from monitor.anomaly_detector import AnomalyDetector, detect_anomalies
from monitor.performance_monitor import PerformanceMonitor
from monitor.trace_store import TraceStore


@dataclass
class MonitorFeedbackLoop:
    monitor: PerformanceMonitor
    subgraph_registry: Any
    business_agent_registry: Any
    interval_s: float = 30.0
    alert_manager: AlertManager = field(default_factory=AlertManager)
    latency_detector: AnomalyDetector = field(default_factory=AnomalyDetector)
    llm_latency_detector: AnomalyDetector = field(default_factory=lambda: AnomalyDetector(window=30, sensitivity=2.5))
    trace_store: TraceStore | None = None
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _latency_cursor: int = field(default=0, init=False, repr=False)
    _llm_latency_cursor: int = field(default=0, init=False, repr=False)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="monitor-feedback-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=max(1.0, self.interval_s))

    def poll_once(self) -> list[dict[str, Any]]:
        subgraph_stats = self.subgraph_registry.stats_snapshot()
        business_agent_stats = self.business_agent_registry.stats_snapshot()
        self.monitor.record_registry_stats(subgraph_stats=subgraph_stats, business_agent_stats=business_agent_stats)
        snapshot = self.monitor.snapshot()
        snapshot["subgraph_stats"] = subgraph_stats
        snapshot["business_agent_stats"] = business_agent_stats
        alerts = detect_anomalies(snapshot)
        alerts.extend(self._drain_series_alerts("latency_ms", self.monitor.latencies_ms, self.latency_detector, self._latency_cursor))
        self._latency_cursor = len(self.monitor.latencies_ms)
        alerts.extend(
            self._drain_series_alerts(
                "llm_latency_ms",
                self.monitor.llm_latencies_ms,
                self.llm_latency_detector,
                self._llm_latency_cursor,
            )
        )
        self._llm_latency_cursor = len(self.monitor.llm_latencies_ms)
        formatted_alerts = self.alert_manager.dispatch(
            [
                {
                    **alert,
                    "trace_ids": self._trace_ids_for_alert(alert),
                }
                for alert in alerts
            ],
            snapshot,
        )
        self.monitor.record_alerts(formatted_alerts)
        self.apply_penalties()
        return formatted_alerts

    def apply_penalties(self) -> dict[str, float]:
        penalties = self.monitor.subgraph_penalties()
        if self.alert_manager.store:
            penalties.update(self.alert_manager.store.active_penalty_overrides())
        self.subgraph_registry.update_monitor_penalties(penalties)
        update_agents = getattr(self.business_agent_registry, "update_monitor_penalties", None)
        if callable(update_agents):
            update_agents(penalties)
        update_instance_penalties = getattr(self.business_agent_registry, "update_monitor_instance_penalties", None)
        if callable(update_instance_penalties):
            instance_penalties = (
                self.alert_manager.store.active_agent_penalty_overrides()
                if self.alert_manager.store
                else {}
            )
            update_instance_penalties(instance_penalties)
        return penalties

    def _trace_ids_for_alert(self, alert: dict[str, Any]) -> list[str]:
        if self.trace_store is not None:
            return self.trace_store.recent_trace_ids(route=alert.get("route"), limit=5)
        return self.monitor.recent_trace_ids(route=alert.get("route"), limit=5)

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            try:
                self.poll_once()
            except Exception as exc:
                self._record_loop_failure(exc)

    def _record_loop_failure(self, exc: Exception) -> None:
        alert = {
            "kind": "monitor_feedback_failure",
            "title": "监控反馈循环执行失败",
            "severity": "warning",
            "metric": "monitor_feedback_loop",
            "message": "监控反馈循环异常，需检查告警存储和下游通知。",
            "error_code": type(exc).__name__,
        }
        try:
            formatted = self.alert_manager.dispatch([alert], self.monitor.snapshot())
        except Exception:
            # The in-memory monitor remains the final observability fallback when its store is unavailable.
            formatted = [alert]
        self.monitor.record_alerts(formatted)

    @staticmethod
    def _drain_series_alerts(
        metric_name: str,
        values: list[int],
        detector: AnomalyDetector,
        start_index: int,
    ) -> list[dict[str, Any]]:
        alerts: list[dict[str, Any]] = []
        for value in values[start_index:]:
            alert = detector.record(metric_name, float(value))
            if alert:
                alerts.append(alert)
        return alerts


__all__ = ["MonitorFeedbackLoop"]
