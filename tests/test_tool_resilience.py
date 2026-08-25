from api.schemas import ToolResult
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder


def test_tool_exception_returns_safe_error_and_span():
    recorder = SpanRecorder("trace-tool-error")
    manager = MCPToolManager(span_recorder=recorder)

    def broken_tool(**kwargs):
        raise RuntimeError("backend secret failure")

    manager.register("broken_tool", broken_tool)

    result = manager.call("broken_tool", {})

    assert isinstance(result, ToolResult)
    assert result.status == "error"
    assert "稍后" in result.safe_user_message
    assert "backend secret failure" not in result.safe_user_message
    assert recorder.summary()["spans"][0]["success"] is False


def test_tool_circuit_opens_after_repeated_failures():
    manager = MCPToolManager(circuit_failure_threshold=1, circuit_cooldown_s=60)
    calls = {"count": 0}

    def broken_tool(**kwargs):
        calls["count"] += 1
        raise RuntimeError("downstream unavailable")

    manager.register("fragile_tool", broken_tool)

    first = manager.call("fragile_tool", {})
    second = manager.call("fragile_tool", {})

    assert first.status == "error"
    assert second.status == "error"
    assert second.error_code == "tool_circuit_open"
    assert calls["count"] == 1
