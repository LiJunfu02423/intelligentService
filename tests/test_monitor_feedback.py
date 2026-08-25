from monitor.alert_manager import AlertManager
from monitor.alert_store import AlertStore
from monitor.performance_monitor import PerformanceMonitor
from monitor.feedback_loop import MonitorFeedbackLoop


def test_monitor_snapshot_exposes_subgraph_and_tool_stats():
    monitor = PerformanceMonitor(backend_info={"backend_name": "fake"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 1200},
            "llm_calls": 1,
            "route_source": "llm_valid",
            "subgraph_stats": {
                "product_qa": {
                    "total": 12,
                    "success": 7,
                    "success_rate": 0.5833,
                    "avg_ms": 2200,
                    "consecutive_fails": 3,
                    "routing_score": 0.4,
                    "monitor_penalty": 0.0,
                }
            },
            "tool_stats": {
                "product_search": {
                    "total": 12,
                    "success": 8,
                    "failed": 4,
                    "success_rate": 0.6667,
                    "avg_latency_ms": 900,
                    "consecutive_fails": 3,
                    "cache_hits": 1,
                    "circuit_open": False,
                }
            },
        }
    )

    snapshot = monitor.snapshot()

    assert snapshot["subgraph_stats"]["product_qa"]["success_rate"] == 0.5833
    assert snapshot["tool_stats"]["product_search"]["failed"] == 4
    assert snapshot["suggestions"]
    assert any("product_search" in item["title"] for item in snapshot["suggestions"])


def test_monitor_prometheus_exports_tool_and_subgraph_metrics():
    monitor = PerformanceMonitor(backend_info={"backend_name": "fake"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 1200},
            "llm_calls": 1,
            "route_source": "llm_valid",
            "subgraph_stats": {"after_sales": {"success_rate": 0.5, "routing_score": 0.3}},
            "tool_stats": {"policy_lookup": {"success_rate": 0.5, "failed": 2}},
        }
    )

    text = monitor.prometheus_text()

    assert "subgraph_after_sales_success_rate 0.5" in text
    assert "tool_policy_lookup_success_rate 0.5" in text


def test_monitor_exposes_subgraph_penalties_for_feedback():
    monitor = PerformanceMonitor(backend_info={"backend_name": "fake"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 1},
            "llm_calls": 0,
            "subgraph_stats": {
                "product_qa": {
                    "total": 10,
                    "success_rate": 0.7,
                    "avg_ms": 1000,
                    "routing_score": 0.8,
                },
                "order_status": {
                    "total": 10,
                    "success_rate": 1.0,
                    "avg_ms": 100,
                    "routing_score": 1.0,
                },
                "product_recommendation": {
                    "total": 10,
                    "success_rate": 1.0,
                    "avg_ms": 9000,
                    "routing_score": 0.5,
                },
            },
        }
    )

    penalties = monitor.subgraph_penalties()

    assert penalties["product_qa"] > 0
    assert penalties["order_status"] == 0
    assert penalties["product_recommendation"] > 0


class RecordingSubgraphRegistry:
    def __init__(self):
        self.penalties = {}

    def stats_snapshot(self):
        return {
            "product_qa": {
                "total": 10,
                "success_rate": 0.7,
                "avg_ms": 6500,
                "routing_score": 0.4,
            }
        }

    def update_monitor_penalties(self, penalties):
        self.penalties = penalties


class RecordingBusinessAgentRegistry:
    def __init__(self):
        self.penalties = {}

    def stats_snapshot(self):
        return {
            "product_qa": {
                "total": 10,
                "success_rate": 0.7,
                "avg_ms": 6500,
                "fallback": 4,
                "routing_score": 0.4,
            }
        }

    def update_monitor_penalties(self, penalties):
        self.penalties = penalties


def test_monitor_feedback_loop_emits_alerts_and_updates_subgraph_penalties():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 9000},
            "llm_calls": 4,
            "route_source": "heuristic_fallback",
            "route_fallback": "heuristic",
            "spans": [],
        }
    )
    subgraphs = RecordingSubgraphRegistry()

    agents = RecordingBusinessAgentRegistry()
    loop = MonitorFeedbackLoop(
        monitor=monitor,
        subgraph_registry=subgraphs,
        business_agent_registry=agents,
        interval_s=0,
    )

    alerts = loop.poll_once()
    snapshot = monitor.snapshot()

    assert alerts
    assert snapshot["alert_count"] >= 1
    assert snapshot["alerts"][0]["title"]
    assert "latency_p95_ms" in snapshot["last_anomaly_at"]
    assert subgraphs.penalties["product_qa"] > 0
    assert agents.penalties["product_qa"] == subgraphs.penalties["product_qa"]
    assert snapshot["business_agent_stats"]["product_qa"]["fallback"] == 4


def test_monitor_feedback_loop_emits_spike_alerts_before_thresholds_are_hit():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    for total_ms in [1000, 1010, 995, 1005, 990, 1003, 997, 1008, 1001, 999]:
        monitor.record_chat(
            {
                "timings": {"total_ms": total_ms},
                "llm_calls": 1,
                "quality_gate": {"blocked": False},
                "spans": [],
            }
        )
    monitor.record_chat(
        {
            "timings": {"total_ms": 1600},
            "llm_calls": 1,
            "quality_gate": {"blocked": False},
            "spans": [],
        }
    )

    loop = MonitorFeedbackLoop(
        monitor=monitor,
        subgraph_registry=RecordingSubgraphRegistry(),
        business_agent_registry=RecordingBusinessAgentRegistry(),
        interval_s=0,
    )

    alerts = loop.poll_once()
    snapshot = monitor.snapshot()

    assert any(alert["kind"] == "latency_spike" for alert in alerts)
    assert snapshot["active_alerts"]
    assert snapshot["active_alerts"] == snapshot["alerts"]


def test_monitor_loop_failure_is_sent_to_durable_alert_lifecycle(tmp_path):
    store = AlertStore(tmp_path / "alerts.sqlite3")
    loop = MonitorFeedbackLoop(
        monitor=PerformanceMonitor(backend_info={"backend_name": "official"}),
        subgraph_registry=RecordingSubgraphRegistry(),
        business_agent_registry=RecordingBusinessAgentRegistry(),
        alert_manager=AlertManager(store=store),
    )

    loop._record_loop_failure(RuntimeError("database unavailable"))

    alerts = store.list_alerts()
    assert alerts[0]["kind"] == "monitor_feedback_failure"
    assert "database unavailable" not in str(alerts[0])


def test_resolved_durable_alert_is_not_reported_as_active(tmp_path):
    store = AlertStore(tmp_path / "alerts.sqlite3")
    manager = AlertManager(store=store)
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    alert = manager.dispatch(
        [
            {
                "kind": "subgraph_health",
                "route": "product_qa",
                "metric": "subgraph_stats",
                "title": "子图 product_qa 健康度下降",
                "severity": "warning",
                "message": "监控摘要。",
            }
        ]
    )[0]
    monitor.record_alerts([alert])
    resolved = store.resolve(alert["id"], operator="oncall", reason="已恢复")
    monitor.record_alerts([resolved])

    assert monitor.snapshot()["active_alerts"] == []
