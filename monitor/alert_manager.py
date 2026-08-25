from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import httpx

from monitor.alert_store import AlertStore


@dataclass
class AlertManager:
    webhook_urls: list[str] = field(default_factory=list)
    timeout_s: float = 2.0
    cooldown_s: float = 300.0
    store: AlertStore | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    _delivery_executor: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(max_workers=2, thread_name_prefix="alert-delivery"),
        init=False,
        repr=False,
    )
    _delivery_futures: list[Future[None]] = field(default_factory=list, init=False, repr=False)
    _delivery_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def dispatch(self, alerts: list[dict[str, Any]], context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        formatted = [self.format_alert(alert, context) for alert in alerts]
        persisted: list[tuple[dict[str, Any], bool]] = [
            self.store.create_or_refresh(alert, cooldown_s=self.cooldown_s) if self.store else (alert, True)
            for alert in formatted
        ]
        self.history.extend(item for item, _ in persisted)
        if len(self.history) > 100:
            self.history = self.history[-100:]
        output: list[dict[str, Any]] = []
        for alert, should_dispatch in persisted:
            if not self.webhook_urls or not should_dispatch:
                output.append(alert)
                continue
            if self.store:
                alert = self.store.mark_delivery_pending(str(alert["id"]))
            else:
                alert = {**alert, "delivery_status": "pending"}
            self._queue_delivery(alert)
            output.append(alert)
        return output

    def flush_delivery_jobs(self) -> None:
        """Wait for queued deliveries; used only by shutdown and deterministic tests."""
        with self._delivery_lock:
            futures = list(self._delivery_futures)
        for future in futures:
            future.result()
        with self._delivery_lock:
            self._delivery_futures = [future for future in self._delivery_futures if not future.done()]

    def close(self) -> None:
        self.flush_delivery_jobs()
        self._delivery_executor.shutdown(wait=True)

    def format_alert(self, alert: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = dict(alert)
        payload.setdefault("context", {})
        if context:
            payload["context"] = {
                key: value
                for key, value in {
                    "backend_name": context.get("backend_name"),
                    "route_fallback_rate": context.get("route_fallback_rate"),
                    "structured_llm_schema_invalid_rate": context.get("structured_llm_schema_invalid_rate"),
                    "structured_llm_protocol_invalid_rate": context.get("structured_llm_protocol_invalid_rate"),
                    "latency_p95_ms": context.get("latency_p95_ms"),
                    "error_rate": context.get("error_rate"),
                }.items()
                if value is not None
            }
        payload.setdefault("severity", "warning")
        payload.setdefault("timestamp", time.time())
        return payload

    def _send_webhook(self, alert: dict[str, Any]) -> dict[str, Any]:
        last_result = dict(alert)
        for url in self.webhook_urls:
            try:
                response = httpx.post(url, json=alert, timeout=self.timeout_s)
                last_result["delivered"] = response.is_success
            except Exception as exc:
                last_result["delivered"] = False
                last_result["delivery_error"] = str(exc)
        return last_result

    def _queue_delivery(self, alert: dict[str, Any]) -> None:
        future = self._delivery_executor.submit(self._deliver_and_persist, dict(alert))
        with self._delivery_lock:
            self._delivery_futures = [item for item in self._delivery_futures if not item.done()]
            self._delivery_futures.append(future)

    def _deliver_and_persist(self, alert: dict[str, Any]) -> None:
        delivered = self._send_webhook(alert)
        if self.store:
            try:
                self.store.record_delivery(
                    str(alert["id"]),
                    delivered=bool(delivered.get("delivered", False)),
                    error=delivered.get("delivery_error"),
                )
            except Exception:
                return


__all__ = ["AlertManager"]
