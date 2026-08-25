from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any


class AlertStore:
    """Durable lifecycle and audit storage for operational alerts only."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = RLock()
        self._initialize()

    def create_or_refresh(self, alert: dict[str, Any], *, cooldown_s: float) -> tuple[dict[str, Any], bool]:
        now = time.time()
        normalized = self._normalize_alert(alert)
        fingerprint = self._fingerprint(normalized)
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM alerts WHERE fingerprint = ? AND status != 'resolved' ORDER BY updated_at DESC LIMIT 1",
                (fingerprint,),
            ).fetchone()
            if existing is None:
                alert_id = str(uuid.uuid4())
                connection.execute(
                    """
                    INSERT INTO alerts (
                        id, fingerprint, kind, route, metric, title, severity, payload_json,
                        status, occurrences, created_at, updated_at, last_seen_at, last_dispatched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', 1, ?, ?, ?, ?)
                    """,
                    (
                        alert_id,
                        fingerprint,
                        normalized["kind"],
                        normalized.get("route"),
                        normalized.get("metric"),
                        normalized["title"],
                        normalized["severity"],
                        json.dumps(normalized, ensure_ascii=True, sort_keys=True),
                        now,
                        now,
                        now,
                        now,
                    ),
                )
                self._append_event(connection, alert_id, "opened", operator=None, reason=None, payload={})
                return self._row_to_alert(connection.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()), True

            last_dispatched = float(existing["last_dispatched_at"] or 0.0)
            should_dispatch = now - last_dispatched >= max(0.0, float(cooldown_s))
            connection.execute(
                """
                UPDATE alerts
                SET payload_json = ?, title = ?, severity = ?, occurrences = occurrences + 1,
                    updated_at = ?, last_seen_at = ?, last_dispatched_at = CASE WHEN ? THEN ? ELSE last_dispatched_at END
                WHERE id = ?
                """,
                (
                    json.dumps(normalized, ensure_ascii=True, sort_keys=True),
                    normalized["title"],
                    normalized["severity"],
                    now,
                    now,
                    int(should_dispatch),
                    now,
                    existing["id"],
                ),
            )
            if should_dispatch:
                self._append_event(connection, str(existing["id"]), "realerted", operator=None, reason=None, payload={})
            row = connection.execute("SELECT * FROM alerts WHERE id = ?", (existing["id"],)).fetchone()
            return self._row_to_alert(row), should_dispatch

    def get(self, alert_id: str) -> dict[str, Any] | None:
        with self._transaction() as connection:
            row = connection.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(row) if row else None

    def list_alerts(self, *, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if status is not None and status not in {"open", "acknowledged", "resolved"}:
            raise ValueError("invalid alert status")
        safe_limit = max(1, min(500, int(limit)))
        with self._transaction() as connection:
            if status:
                rows = connection.execute(
                    "SELECT * FROM alerts WHERE status = ? ORDER BY updated_at DESC LIMIT ?", (status, safe_limit)
                ).fetchall()
            else:
                rows = connection.execute("SELECT * FROM alerts ORDER BY updated_at DESC LIMIT ?", (safe_limit,)).fetchall()
            return [self._row_to_alert(row) for row in rows]

    def acknowledge(self, alert_id: str, *, operator: str, reason: str) -> dict[str, Any]:
        return self._transition(alert_id, status="acknowledged", operator=operator, reason=reason)

    def resolve(self, alert_id: str, *, operator: str, reason: str) -> dict[str, Any]:
        return self._transition(alert_id, status="resolved", operator=operator, reason=reason)

    def record_delivery(self, alert_id: str, *, delivered: bool, error: str | None = None) -> dict[str, Any]:
        with self._transaction() as connection:
            row = self._require_alert(connection, alert_id)
            status = "delivered" if delivered else "failed"
            connection.execute(
                "UPDATE alerts SET delivery_status = ?, delivery_error = ?, updated_at = ? WHERE id = ?",
                (status, self._safe_text(error), time.time(), alert_id),
            )
            self._append_event(
                connection,
                alert_id,
                "delivery_succeeded" if delivered else "delivery_failed",
                operator=None,
                reason=self._safe_text(error),
                payload={},
            )
            return self._row_to_alert(connection.execute("SELECT * FROM alerts WHERE id = ?", (row["id"],)).fetchone())

    def mark_delivery_pending(self, alert_id: str) -> dict[str, Any]:
        with self._transaction() as connection:
            row = self._require_alert(connection, alert_id)
            connection.execute(
                "UPDATE alerts SET delivery_status = 'pending', delivery_error = NULL, updated_at = ? WHERE id = ?",
                (time.time(), alert_id),
            )
            self._append_event(connection, alert_id, "delivery_queued", operator=None, reason=None, payload={})
            return self._row_to_alert(connection.execute("SELECT * FROM alerts WHERE id = ?", (row["id"],)).fetchone())

    def set_route_penalty(
        self,
        *,
        route: str,
        penalty: float,
        operator: str,
        reason: str,
        alert_id: str | None = None,
        ttl_s: float | None = None,
    ) -> dict[str, Any]:
        value = float(penalty)
        if not 0.0 <= value <= 0.9:
            raise ValueError("penalty must be between 0.0 and 0.9")
        now = time.time()
        expires_at = _expires_at(now, ttl_s)
        with self._transaction() as connection:
            if alert_id:
                self._require_alert(connection, alert_id)
            previous = connection.execute("SELECT penalty FROM route_penalty_overrides WHERE route = ?", (route,)).fetchone()
            old_penalty = float(previous["penalty"]) if previous else None
            connection.execute(
                """
                INSERT INTO route_penalty_overrides (route, penalty, operator, reason, alert_id, expires_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(route) DO UPDATE SET
                    penalty = excluded.penalty,
                    operator = excluded.operator,
                    reason = excluded.reason,
                    alert_id = excluded.alert_id,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at
                """,
                (route, value, operator, self._safe_text(reason), alert_id, expires_at, now),
            )
            feedback = {
                "route": route,
                "old_penalty": old_penalty,
                "new_penalty": value,
                "operator": operator,
                "reason": self._safe_text(reason),
                "alert_id": alert_id,
                "timestamp": now,
                "expires_at": expires_at,
            }
            if alert_id:
                self._append_event(connection, alert_id, "penalty_override", operator=operator, reason=reason, payload=feedback)
            return feedback

    def active_penalty_overrides(self, *, now: float | None = None) -> dict[str, float]:
        timestamp = time.time() if now is None else float(now)
        with self._transaction() as connection:
            expired = connection.execute(
                "SELECT route, alert_id FROM route_penalty_overrides WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (timestamp,),
            ).fetchall()
            for row in expired:
                if row["alert_id"]:
                    self._append_event(
                        connection,
                        str(row["alert_id"]),
                        "penalty_expired",
                        operator=None,
                        reason=None,
                        payload={"route": str(row["route"])},
                    )
            connection.execute(
                "DELETE FROM route_penalty_overrides WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (timestamp,),
            )
            rows = connection.execute("SELECT route, penalty FROM route_penalty_overrides").fetchall()
            return {str(row["route"]): float(row["penalty"]) for row in rows}

    def set_agent_penalty(
        self,
        *,
        route: str,
        agent_id: str,
        penalty: float,
        operator: str,
        reason: str,
        alert_id: str | None = None,
        ttl_s: float | None = None,
    ) -> dict[str, Any]:
        value = float(penalty)
        if not route or not agent_id or not 0.0 <= value <= 0.9:
            raise ValueError("invalid agent penalty")
        now = time.time()
        expires_at = _expires_at(now, ttl_s)
        with self._transaction() as connection:
            if alert_id:
                self._require_alert(connection, alert_id)
            previous = connection.execute(
                "SELECT penalty FROM agent_penalty_overrides WHERE route = ? AND agent_id = ?",
                (route, agent_id),
            ).fetchone()
            old_penalty = float(previous["penalty"]) if previous else None
            connection.execute(
                """
                INSERT INTO agent_penalty_overrides (route, agent_id, penalty, operator, reason, alert_id, expires_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(route, agent_id) DO UPDATE SET
                    penalty = excluded.penalty,
                    operator = excluded.operator,
                    reason = excluded.reason,
                    alert_id = excluded.alert_id,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at
                """,
                (route, agent_id, value, operator, self._safe_text(reason), alert_id, expires_at, now),
            )
            feedback = {
                "route": route,
                "agent_id": agent_id,
                "old_penalty": old_penalty,
                "new_penalty": value,
                "operator": operator,
                "reason": self._safe_text(reason),
                "alert_id": alert_id,
                "timestamp": now,
                "expires_at": expires_at,
            }
            if alert_id:
                self._append_event(connection, alert_id, "agent_penalty_override", operator=operator, reason=reason, payload=feedback)
            return feedback

    def active_agent_penalty_overrides(self, *, now: float | None = None) -> dict[str, dict[str, float]]:
        timestamp = time.time() if now is None else float(now)
        with self._transaction() as connection:
            expired = connection.execute(
                "SELECT route, agent_id, alert_id FROM agent_penalty_overrides WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (timestamp,),
            ).fetchall()
            for row in expired:
                if row["alert_id"]:
                    self._append_event(
                        connection,
                        str(row["alert_id"]),
                        "penalty_expired",
                        operator=None,
                        reason=None,
                        payload={"route": str(row["route"]), "agent_id": str(row["agent_id"])},
                    )
            connection.execute(
                "DELETE FROM agent_penalty_overrides WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (timestamp,),
            )
            rows = connection.execute("SELECT route, agent_id, penalty FROM agent_penalty_overrides").fetchall()
            overrides: dict[str, dict[str, float]] = {}
            for row in rows:
                overrides.setdefault(str(row["route"]), {})[str(row["agent_id"])] = float(row["penalty"])
            return overrides

    def list_events(self, alert_id: str) -> list[dict[str, Any]]:
        with self._transaction() as connection:
            self._require_alert(connection, alert_id)
            rows = connection.execute(
                "SELECT * FROM alert_events WHERE alert_id = ? ORDER BY created_at, id", (alert_id,)
            ).fetchall()
            return [
                {
                    "event_type": row["event_type"],
                    "operator": row["operator"],
                    "reason": row["reason"],
                    "payload": json.loads(row["payload_json"]),
                    "timestamp": float(row["created_at"]),
                }
                for row in rows
            ]

    def _transition(self, alert_id: str, *, status: str, operator: str, reason: str) -> dict[str, Any]:
        with self._transaction() as connection:
            self._require_alert(connection, alert_id)
            now = time.time()
            connection.execute("UPDATE alerts SET status = ?, updated_at = ? WHERE id = ?", (status, now, alert_id))
            self._append_event(connection, alert_id, status, operator=operator, reason=reason, payload={})
            row = connection.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(row)

    def _initialize(self) -> None:
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    route TEXT,
                    metric TEXT,
                    title TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    occurrences INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_seen_at REAL NOT NULL,
                    last_dispatched_at REAL,
                    delivery_status TEXT,
                    delivery_error TEXT
                );
                CREATE INDEX IF NOT EXISTS alerts_fingerprint_idx ON alerts(fingerprint, status);
                CREATE TABLE IF NOT EXISTS alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    operator TEXT,
                    reason TEXT,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(alert_id) REFERENCES alerts(id)
                );
                CREATE TABLE IF NOT EXISTS route_penalty_overrides (
                    route TEXT PRIMARY KEY,
                    penalty REAL NOT NULL,
                    operator TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    alert_id TEXT,
                    expires_at REAL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_penalty_overrides (
                    route TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    penalty REAL NOT NULL,
                    operator TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    alert_id TEXT,
                    expires_at REAL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(route, agent_id)
                );
                """
            )
            self._ensure_column(connection, "route_penalty_overrides", "expires_at", "REAL")

    @contextmanager
    def _transaction(self):
        with self._lock:
            connection = self._connect()
            try:
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @staticmethod
    def _ensure_column(connection: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        columns = {str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @staticmethod
    def _fingerprint(alert: dict[str, Any]) -> str:
        identity = {key: alert.get(key) for key in ("kind", "route", "metric", "title")}
        return hashlib.sha256(json.dumps(identity, ensure_ascii=True, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _safe_text(value: object) -> str | None:
        if value is None:
            return None
        return str(value)[:500]

    def _normalize_alert(self, alert: dict[str, Any]) -> dict[str, Any]:
        # The monitor must not persist a user message, tool payload, token, or secret.
        raw_context = alert.get("context") if isinstance(alert.get("context"), dict) else {}
        context = {
            key: raw_context[key]
            for key in (
                "backend_name",
                "route_fallback_rate",
                "structured_llm_schema_invalid_rate",
                "structured_llm_protocol_invalid_rate",
                "latency_p95_ms",
                "error_rate",
            )
            if key in raw_context
        }
        return {
            "kind": str(alert.get("kind") or alert.get("metric") or "unknown")[:100],
            "route": self._safe_text(alert.get("route")),
            "metric": self._safe_text(alert.get("metric")),
            "title": self._safe_text(alert.get("title")) or "监控告警",
            "severity": self._safe_text(alert.get("severity")) or "warning",
            "value": self._safe_metric_value(alert.get("value")),
            "threshold": self._safe_metric_value(alert.get("threshold")),
            "message": self._safe_text(alert.get("message")) or "",
            "context": context,
            "trace_ids": _trace_ids(alert.get("trace_ids")),
            "timestamp": float(alert.get("timestamp") or time.time()),
        }

    @staticmethod
    def _safe_metric_value(value: object) -> int | float | bool | str | dict[str, int | float | bool] | None:
        if value is None or isinstance(value, (int, float, bool)):
            return value
        if isinstance(value, str):
            return value[:200]
        if not isinstance(value, dict):
            return None
        allowed = {"success_rate", "avg_ms", "fallback", "window", "sensitivity", "mean", "stdev", "z_score"}
        return {
            str(key): item
            for key, item in value.items()
            if key in allowed and isinstance(item, (int, float, bool))
        }

    @staticmethod
    def _append_event(
        connection: sqlite3.Connection,
        alert_id: str,
        event_type: str,
        *,
        operator: str | None,
        reason: str | None,
        payload: dict[str, Any],
    ) -> None:
        connection.execute(
            "INSERT INTO alert_events (alert_id, event_type, operator, reason, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (alert_id, event_type, operator, AlertStore._safe_text(reason), json.dumps(payload, ensure_ascii=True), time.time()),
        )

    @staticmethod
    def _require_alert(connection: sqlite3.Connection, alert_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if row is None:
            raise KeyError(alert_id)
        return row

    @staticmethod
    def _row_to_alert(row: sqlite3.Row) -> dict[str, Any]:
        payload = json.loads(row["payload_json"])
        payload.update(
            {
                "id": str(row["id"]),
                "status": str(row["status"]),
                "occurrences": int(row["occurrences"]),
                "created_at": float(row["created_at"]),
                "updated_at": float(row["updated_at"]),
                "last_seen_at": float(row["last_seen_at"]),
                "last_dispatched_at": float(row["last_dispatched_at"] or 0.0),
                "delivery_status": row["delivery_status"],
                "delivery_error": row["delivery_error"],
            }
        )
        return payload


__all__ = ["AlertStore"]


def _expires_at(now: float, ttl_s: float | None) -> float | None:
    if ttl_s is None:
        return None
    ttl = float(ttl_s)
    if not 1.0 <= ttl <= 604800.0:
        raise ValueError("ttl_s must be between 1 and 604800")
    return now + ttl


def _trace_ids(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    values: list[str] = []
    for item in value[:5]:
        trace_id = str(item).strip() if isinstance(item, (str, int, float)) else ""
        if trace_id and trace_id not in values:
            values.append(trace_id[:128])
    return values
