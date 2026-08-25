from evaluation.evaluator import threshold_exit_code
from monitor.performance_monitor import PerformanceMonitor


def test_monitor_snapshot_tracks_tool_risk_and_latency():
    monitor = PerformanceMonitor(backend_info={"backend_name": "fake"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 9000},
            "llm_calls": 1,
            "quality_gate": {"blocked": False},
            "spans": [
                {"kind": "tool", "name": "price_lookup", "success": False, "latency_ms": 5000},
                {"kind": "tool", "name": "price_lookup", "success": False, "latency_ms": 5000},
                {"kind": "tool", "name": "price_lookup", "success": False, "latency_ms": 5000},
            ],
        }
    )

    snapshot = monitor.snapshot()

    assert snapshot["tool_error_count"] == 3
    assert snapshot["latency_p95_ms"] >= 9000


def test_monitor_tracks_route_source_and_llm_router_penalty():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    monitor.record_chat(
        {
            "route_source": "safety_override",
            "route_fallback": None,
            "route_error_code": None,
            "timings": {"total_ms": 2000},
            "llm_calls": 1,
            "quality_gate": {"blocked": False},
            "spans": [],
        }
    )
    monitor.record_chat(
        {
            "route_source": "circuit_open",
            "route_fallback": "heuristic",
            "route_error_code": "llm_circuit_open",
            "timings": {"total_ms": 9000},
            "llm_calls": 0,
            "quality_gate": {"blocked": False},
            "spans": [],
        }
    )

    snapshot = monitor.snapshot()
    metrics = monitor.prometheus_text()

    assert snapshot["route_source_counts"]["safety_override"] == 1
    assert snapshot["route_source_counts"]["circuit_open"] == 1
    assert snapshot["route_error_counts"]["llm_circuit_open"] == 1
    assert snapshot["route_fallback_rate"] == 0.5
    assert snapshot["deterministic_override_rate"] == 0.0
    assert snapshot["safety_override_rate"] == 0.5
    assert snapshot["llm_router_penalty"] < 1.0
    assert "route_source_circuit_open_total 1" in metrics
    assert "route_error_llm_circuit_open_total 1" in metrics


def test_threshold_exit_code_supports_higher_and_lower_is_better_metrics():
    reports = [{"metrics": {"route_accuracy": 0.95, "slot_f1": 0.91, "latency_p95_ms": 9001}}]

    assert threshold_exit_code(
        reports,
        min_thresholds={"route_accuracy": 0.9},
        max_thresholds={"latency_p95_ms": 8000},
    ) == 1
    assert threshold_exit_code(
        reports,
        min_thresholds={"route_accuracy": 0.9, "slot_f1": 0.9},
        max_thresholds={"latency_p95_ms": 10000},
    ) == 0
