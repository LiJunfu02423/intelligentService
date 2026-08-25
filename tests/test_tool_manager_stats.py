import threading
from concurrent.futures import ThreadPoolExecutor

from api.schemas import ToolResult
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder


def test_tool_manager_get_stats_tracks_success_error_and_cache_hits():
    manager = MCPToolManager(circuit_failure_threshold=2, circuit_cooldown_s=60)
    calls = {"count": 0}

    def cached_tool(value: str):
        calls["count"] += 1
        return ToolResult(tool_name="cached_tool", source_system="test", status="ok", data={"value": value})

    manager.register("cached_tool", cached_tool, cache_ttl_s=60)

    first = manager.call("cached_tool", {"value": "a"})
    second = manager.call("cached_tool", {"value": "a"})

    stats = manager.get_stats()["cached_tool"]

    assert first.status == "ok"
    assert second.cached is True
    assert calls["count"] == 1
    assert stats["total"] == 2
    assert stats["success"] == 2
    assert stats["failed"] == 0
    assert stats["cache_hits"] == 1
    assert stats["success_rate"] == 1.0
    assert stats["circuit_open"] is False


def test_tool_manager_coalesces_concurrent_cacheable_calls(monkeypatch):
    manager = MCPToolManager()
    callers_ready = threading.Barrier(2)
    backend_started = threading.Event()
    waiter_ready = threading.Event()
    release_backend = threading.Event()
    calls = {"count": 0}

    original_wait_for_inflight_call = manager._wait_for_inflight_call

    def record_shared_wait(name, inflight, registration):
        waiter_ready.set()
        return original_wait_for_inflight_call(name, inflight, registration)

    monkeypatch.setattr(manager, "_wait_for_inflight_call", record_shared_wait)

    def slow_cached_tool(value: str):
        calls["count"] += 1
        backend_started.set()
        release_backend.wait(timeout=1)
        return ToolResult(tool_name="slow_cached_tool", source_system="test", status="ok", data={"value": value})

    manager.register("slow_cached_tool", slow_cached_tool, cache_ttl_s=60)

    def call_same_tool():
        callers_ready.wait(timeout=1)
        return manager.call("slow_cached_tool", {"value": "same"})

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(call_same_tool), executor.submit(call_same_tool)]
        assert backend_started.wait(timeout=1)
        assert waiter_ready.wait(timeout=1)
        release_backend.set()
        results = [future.result(timeout=2) for future in futures]

    assert calls["count"] == 1
    assert [result.status for result in results] == ["ok", "ok"]
    assert sum(result.cached for result in results) == 1
    assert manager.get_stats()["slow_cached_tool"]["cache_hits"] == 1


def test_tool_manager_get_stats_tracks_consecutive_failures_and_circuit_open():
    manager = MCPToolManager(circuit_failure_threshold=1, circuit_cooldown_s=60)

    def broken_tool():
        raise RuntimeError("down")

    manager.register("broken_tool", broken_tool)

    first = manager.call("broken_tool", {})
    second = manager.call("broken_tool", {})

    stats = manager.get_stats()["broken_tool"]

    assert first.status == "error"
    assert second.error_code == "tool_circuit_open"
    assert stats["total"] == 2
    assert stats["failed"] == 2
    assert stats["consecutive_fails"] >= 1
    assert stats["circuit_open"] is True


def test_request_scoped_tool_manager_records_only_its_own_spans():
    shared = MCPToolManager()
    started = threading.Barrier(2)

    def echo(value):
        started.wait(timeout=1)
        return ToolResult(tool_name="echo", source_system="test", status="ok", data={"value": value})

    shared.register(
        "echo",
        echo,
    )
    first_recorder = SpanRecorder("trace-a")
    second_recorder = SpanRecorder("trace-b")

    first = shared.for_request(first_recorder)
    second = shared.for_request(second_recorder)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first_result = executor.submit(first.call, "echo", {"value": "first"})
        second_result = executor.submit(second.call, "echo", {"value": "second"})
        assert first_result.result(timeout=2).status == "ok"
        assert second_result.result(timeout=2).status == "ok"

    assert shared.span_recorder is None
    assert first.span_recorder is first_recorder
    assert second.span_recorder is second_recorder
    assert len(first_recorder.summary()["spans"]) == 1
    assert len(second_recorder.summary()["spans"]) == 1
