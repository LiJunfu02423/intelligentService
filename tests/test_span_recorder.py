from monitor.span_recorder import SpanRecorder
from api.schemas import Span


def test_span_schema_exposes_transport_attempt_contract_fields():
    span = Span(
        name="chat_completion_attempt",
        kind="llm_transport",
        latency_ms=12,
        success=False,
        schema_name="route_plan_v2",
        transport_attempt_index=2,
        transport_retry=True,
    )

    assert span.transport_attempt_index == 2
    assert span.transport_retry is True


def test_span_schema_distinguishes_unobserved_schema_from_schema_invalid():
    span = Span(
        name="structured_json",
        kind="llm",
        latency_ms=12,
        success=False,
        schema_name="route_plan_v2",
        structured_output=True,
        schema_validation_observed=False,
        schema_valid=None,
        error_code="llm_timeout",
    )

    assert span.schema_validation_observed is False
    assert span.schema_valid is None


def test_span_recorder_records_and_summarizes_kinds():
    recorder = SpanRecorder(trace_id="trace-1")

    recorder.record("route", kind="llm", latency_ms=30, model="m", schema_name="route_slot_v1")
    recorder.record("product", kind="tool", latency_ms=20, tool_name="product_search")
    recorder.record("workflow", kind="workflow", latency_ms=60)

    summary = recorder.summary()

    assert summary["llm_calls"] == 1
    assert summary["llm_total_ms"] == 30
    assert summary["tool_total_ms"] == 20
    assert summary["total_ms"] == 60
    assert [span["kind"] for span in summary["spans"]] == ["llm", "tool", "workflow"]


def test_span_recorder_uses_workflow_wall_time_instead_of_double_counting_nested_spans():
    recorder = SpanRecorder(trace_id="trace-nested")

    recorder.record("structured_json", kind="llm", latency_ms=12000)
    recorder.record("product_search", kind="tool", latency_ms=10)
    recorder.record("workflow", kind="workflow", latency_ms=12020)

    summary = recorder.summary()

    assert summary["llm_total_ms"] == 12000
    assert summary["tool_total_ms"] == 10
    assert summary["total_ms"] == 12020


def test_span_recorder_keeps_logical_llm_calls_separate_from_transport_attempts():
    recorder = SpanRecorder(trace_id="trace-transport-attempts")

    recorder.record("structured_json", kind="llm", latency_ms=40, schema_name="route_plan_v2")
    recorder.record(
        "chat_completion_attempt",
        kind="llm_transport",
        latency_ms=10,
        success=False,
        schema_name="route_plan_v2",
        transport_attempt_index=1,
        transport_retry=False,
    )
    recorder.record(
        "chat_completion_attempt",
        kind="llm_transport",
        latency_ms=20,
        success=True,
        schema_name="route_plan_v2",
        transport_attempt_index=1,
        transport_retry=False,
    )

    summary = recorder.summary()

    assert summary["llm_calls"] == 1
    assert summary["llm_total_ms"] == 40
    assert summary["llm_transport_attempts"] == 2
    assert summary["llm_transport_failed_attempts"] == 1
    assert summary["llm_transport_retry_attempts"] == 0
    assert summary["llm_transport_total_ms"] == 30
