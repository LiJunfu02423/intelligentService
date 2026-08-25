from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings
from monitor.performance_monitor import PerformanceMonitor
from monitor.anomaly_detector import detect_anomalies


def test_monitor_counts_chat_and_hides_api_key():
    client = TestClient(create_app(settings=Settings(api_auth_mode="disabled")))

    before = client.get("/monitor").json()["total_chat_requests"]
    client.post("/chat", json={"message": "你好", "user_id": "user-123"})
    after = client.get("/monitor").json()

    assert after["total_chat_requests"] == before + 1
    assert "api" not in str(after).lower()
    assert "backend_name" in after


def test_metrics_text_contains_core_counters_without_secret():
    client = TestClient(create_app(settings=Settings(api_auth_mode="disabled")))

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "chat_requests_total" in response.text
    assert "llm_calls_total" in response.text
    assert "sk-" not in response.text


def test_monitor_counts_llm_unavailable_as_request_error_not_successful_route_fallback():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})

    monitor.record_chat(
        {
            "llm_unavailable": True,
            "route_source": "llm_unavailable",
            "route_error_code": "llm_http_error",
            "timings": {"total_ms": 30000},
            "llm_calls": 1,
            "spans": [],
        },
        success=False,
    )

    snapshot = monitor.snapshot()
    metrics = monitor.prometheus_text()

    assert snapshot["llm_unavailable_count"] == 1
    assert snapshot["route_fallback_rate"] == 0.0
    assert snapshot["error_rate"] == 1.0
    assert "llm_unavailable_total 1" in metrics


def test_monitor_aggregates_structured_protocol_schema_and_mode_metrics():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 10},
            "llm_calls": 1,
            "spans": [
                {
                    "name": "structured_json",
                    "kind": "llm",
                    "latency_ms": 10,
                    "success": True,
                    "schema_name": "route_plan_v2",
                    "structured_output": True,
                    "schema_valid": True,
                    "structured_output_mode": "function_calling",
                    "structured_output_fallback": False,
                }
            ],
        }
    )
    monitor.record_chat(
        {
            "timings": {"total_ms": 10},
            "llm_calls": 1,
            "spans": [
                {
                    "name": "structured_json",
                    "kind": "llm",
                    "latency_ms": 10,
                    "success": False,
                    "schema_name": "answer_synthesis_v3",
                    "structured_output": True,
                    "schema_valid": False,
                    "structured_output_mode": "json_mode",
                    "structured_output_fallback": True,
                    "error_code": "llm_schema_invalid",
                }
            ],
        },
        success=False,
    )

    snapshot = monitor.snapshot()
    metrics = monitor.prometheus_text()

    assert snapshot["structured_llm_call_count"] == 2
    assert snapshot["structured_llm_schema_valid_count"] == 1
    assert snapshot["structured_llm_schema_invalid_count"] == 1
    assert snapshot["structured_llm_schema_valid_rate"] == 0.5
    assert snapshot["structured_llm_native_function_calling_rate"] == 0.5
    assert snapshot["structured_llm_compatibility_fallback_rate"] == 0.5
    assert "structured_llm_calls_total 2" in metrics
    assert "structured_llm_schema_valid_total 1" in metrics
    assert "structured_llm_schema_invalid_total 1" in metrics
    assert "structured_llm_compatibility_fallback_total 1" in metrics


def test_monitor_distinguishes_transport_failures_from_schema_invalid_failures():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 10},
            "llm_calls": 1,
            "spans": [
                {
                    "name": "structured_json",
                    "kind": "llm",
                    "latency_ms": 10,
                    "success": False,
                    "schema_name": "route_plan_v2",
                    "structured_output": True,
                    "schema_validation_observed": False,
                    "structured_output_mode": "function_calling",
                    "error_code": "llm_http_error",
                }
            ],
        },
        success=False,
    )

    snapshot = monitor.snapshot()
    metrics = monitor.prometheus_text()

    assert snapshot["structured_llm_call_count"] == 1
    assert snapshot["structured_llm_schema_evaluable_count"] == 0
    assert snapshot["structured_llm_schema_unobserved_count"] == 1
    assert snapshot["structured_llm_schema_valid_count"] == 0
    assert snapshot["structured_llm_schema_invalid_count"] == 0
    assert snapshot["structured_llm_contract_failure_count"] == 0
    assert snapshot["structured_llm_schema_valid_rate"] is None
    assert snapshot["structured_llm_schema_invalid_rate"] is None
    assert snapshot["structured_llm_contract_failure_rate"] is None
    assert "structured_llm_schema_unobserved_total 1" in metrics


def test_monitor_detects_non_schema_structured_protocol_failures():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    for error_code in ("llm_json_parse_failed", "llm_structured_tool_call_missing"):
        monitor.record_chat(
            {
                "timings": {"total_ms": 10},
                "llm_calls": 1,
                "spans": [
                    {
                        "name": "structured_json",
                        "kind": "llm",
                        "latency_ms": 10,
                        "success": False,
                        "schema_name": "route_plan_v2",
                        "structured_output": True,
                        "schema_valid": False,
                        "structured_output_mode": "json_mode",
                        "error_code": error_code,
                    }
                ],
            },
            success=False,
        )

    snapshot = monitor.snapshot()
    alerts = detect_anomalies(snapshot)

    assert snapshot["structured_llm_schema_invalid_count"] == 0
    assert snapshot["structured_llm_protocol_invalid_count"] == 2
    assert snapshot["structured_llm_protocol_invalid_rate"] == 1.0
    assert any(alert["kind"] == "structured_llm_protocol_invalid_rate" for alert in alerts)


def test_monitor_detects_structured_schema_invalid_rate_at_formal_protocol_threshold():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    for schema_valid in [True] * 49 + [False]:
        monitor.record_chat(
            {
                "timings": {"total_ms": 1},
                "llm_calls": 1,
                "spans": [
                    {
                        "name": "structured_json",
                        "kind": "llm",
                        "latency_ms": 1,
                        "success": schema_valid,
                        "schema_name": "route_plan_v2",
                        "structured_output": True,
                        "schema_valid": schema_valid,
                        "structured_output_mode": "function_calling",
                        "error_code": None if schema_valid else "llm_schema_invalid",
                    }
                ],
            },
            success=schema_valid,
        )

    alerts = detect_anomalies(monitor.snapshot())

    assert monitor.snapshot()["structured_llm_schema_invalid_rate"] == 0.02
    assert any(alert["kind"] == "structured_llm_schema_invalid_rate" for alert in alerts)


def test_monitor_tracks_transport_attempts_separately_from_logical_llm_calls():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 30},
            "llm_calls": 1,
            "llm_transport_attempts": 2,
            "spans": [
                {
                    "name": "structured_json",
                    "kind": "llm",
                    "latency_ms": 30,
                    "success": True,
                    "schema_name": "route_plan_v2",
                    "structured_output": True,
                    "schema_valid": True,
                },
                {
                    "name": "chat_completion_attempt",
                    "kind": "llm_transport",
                    "latency_ms": 10,
                    "success": False,
                    "transport_retry": False,
                    "error_code": "llm_payload_unsupported",
                },
                {
                    "name": "chat_completion_attempt",
                    "kind": "llm_transport",
                    "latency_ms": 20,
                    "success": True,
                    "transport_retry": False,
                },
            ],
        }
    )

    snapshot = monitor.snapshot()
    metrics = monitor.prometheus_text()

    assert snapshot["llm_calls_avg"] == 1.0
    assert snapshot["llm_transport_attempts_total"] == 2
    assert snapshot["llm_transport_failure_count"] == 1
    assert snapshot["llm_transport_retry_attempts_total"] == 0
    assert snapshot["llm_transport_failure_rate"] == 0.5
    assert "llm_transport_attempts_total 2" in metrics
    assert "llm_transport_failures_total 1" in metrics


def test_monitor_tracks_dynamic_skill_memory_and_answer_obligation_contracts():
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    monitor.record_chat(
        {
            "timings": {"total_ms": 10},
            "llm_calls": 3,
            "spans": [
                {
                    "name": "skill_selection",
                    "kind": "workflow_event",
                    "route": "product_recommendation",
                    "success": True,
                    "selected_count": 2,
                },
                {
                    "name": "memory_use_plan",
                    "kind": "workflow_event",
                    "route": "product_recommendation",
                    "success": True,
                    "selected_count": 1,
                    "actual_used_count": 1,
                },
                {
                    "name": "answer_obligation_contract",
                    "kind": "workflow_event",
                    "route": "product_recommendation",
                    "success": True,
                    "required_count": 4,
                    "covered_count": 4,
                    "repair_used": True,
                },
            ],
        }
    )

    snapshot = monitor.snapshot()
    metrics = monitor.prometheus_text()

    assert snapshot["skill_selected_total"] == 2
    assert snapshot["memory_actual_used_total"] == 1
    assert snapshot["answer_obligation_uncovered_rate"] == 0.0
    assert snapshot["answer_obligation_repair_rate"] == 1.0
    assert any(alert["kind"] == "answer_obligation_repair_rate" for alert in detect_anomalies(snapshot))
    assert "answer_obligation_repairs_total 1" in metrics
