from __future__ import annotations

import time
from contextlib import contextmanager
from threading import Lock
from typing import Any, Iterator


class SpanRecorder:
    def __init__(self, trace_id: str):
        self.trace_id = trace_id
        self._spans: list[dict[str, Any]] = []
        self._lock = Lock()

    def record(self, name: str, kind: str, latency_ms: int, success: bool = True, **extra: Any) -> None:
        span = {
            "name": name,
            "kind": kind,
            "latency_ms": int(latency_ms),
            "success": success,
        }
        span.update({key: value for key, value in extra.items() if value is not None})
        with self._lock:
            self._spans.append(span)

    @contextmanager
    def span(self, name: str, kind: str, **extra: Any) -> Iterator[None]:
        start = time.perf_counter()
        success = True
        try:
            yield
        except Exception:
            success = False
            raise
        finally:
            self.record(name, kind, int((time.perf_counter() - start) * 1000), success=success, **extra)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            spans = list(self._spans)
        llm_total = sum(span["latency_ms"] for span in spans if span["kind"] == "llm")
        transport_spans = [span for span in spans if span["kind"] == "llm_transport"]
        transport_total = sum(span["latency_ms"] for span in transport_spans)
        tool_total = sum(span["latency_ms"] for span in spans if span["kind"] == "tool")
        workflow_totals = [span["latency_ms"] for span in spans if span["kind"] == "workflow"]
        total = max(workflow_totals) if workflow_totals else sum(span["latency_ms"] for span in self._spans)
        return {
            "total_ms": total,
            "llm_total_ms": llm_total,
            "llm_transport_total_ms": transport_total,
            "tool_total_ms": tool_total,
            "llm_calls": sum(1 for span in spans if span["kind"] == "llm"),
            "llm_transport_attempts": len(transport_spans),
            "llm_transport_failed_attempts": sum(1 for span in transport_spans if not span["success"]),
            "llm_transport_retry_attempts": sum(
                1 for span in transport_spans if span.get("transport_retry") is True
            ),
            "spans": spans,
        }
