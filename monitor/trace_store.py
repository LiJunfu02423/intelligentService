from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any


class TraceStore:
    """Persist a privacy-safe execution projection for operational tracebacks."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = RLock()
        self._initialize()

    def record(self, *, trace_id: str, metadata: dict[str, Any], http_status: int) -> None:
        if not str(trace_id).strip():
            return
        payload = _trace_projection(metadata, http_status=http_status)
        now = time.time()
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO workflow_traces (trace_id, route, http_status, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    route = excluded.route,
                    http_status = excluded.http_status,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    str(trace_id),
                    payload.get("route"),
                    int(http_status),
                    json.dumps(payload, ensure_ascii=True, sort_keys=True),
                    now,
                    now,
                ),
            )

    def get(self, trace_id: str) -> dict[str, Any] | None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT trace_id, http_status, payload_json, created_at, updated_at FROM workflow_traces WHERE trace_id = ?",
                (str(trace_id),),
            ).fetchone()
        if row is None:
            return None
        payload = json.loads(row["payload_json"])
        payload.update(
            {
                "trace_id": str(row["trace_id"]),
                "http_status": int(row["http_status"]),
                "created_at": float(row["created_at"]),
                "updated_at": float(row["updated_at"]),
            }
        )
        return payload

    def recent_trace_ids(self, *, route: str | None = None, limit: int = 5) -> list[str]:
        safe_limit = max(1, min(20, int(limit)))
        with self._transaction() as connection:
            if route:
                rows = connection.execute(
                    "SELECT trace_id FROM workflow_traces WHERE route = ? ORDER BY updated_at DESC LIMIT ?",
                    (str(route), safe_limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT trace_id FROM workflow_traces ORDER BY updated_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [str(row["trace_id"]) for row in rows]

    def _initialize(self) -> None:
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_traces (
                    trace_id TEXT PRIMARY KEY,
                    route TEXT,
                    http_status INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS workflow_traces_route_idx ON workflow_traces(route, updated_at)"
            )

    @contextmanager
    def _transaction(self):
        with self._lock:
            connection = sqlite3.connect(self.path, timeout=10.0)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout = 10000")
            try:
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()


def _trace_projection(metadata: dict[str, Any], *, http_status: int) -> dict[str, Any]:
    agents = []
    executed = ((metadata.get("business_agents") or {}).get("executed") or [])
    for item in executed:
        if not isinstance(item, dict):
            continue
        agents.append(
            {
                "agent_id": _string(item.get("agent_id")),
                "route": _string(item.get("route")),
                "success": bool(item.get("success")),
            }
        )
    structured = []
    tools = []
    workflow_events = []
    for span in metadata.get("spans") or []:
        if not isinstance(span, dict):
            continue
        kind = _string(span.get("kind"))
        if kind == "llm":
            structured.append(
                {
                    "name": _string(span.get("name")),
                    "schema_name": _string(span.get("schema_name")),
                    "success": bool(span.get("success")),
                    "structured_output_mode": _string(span.get("structured_output_mode")),
                    "structured_output_fallback": bool(span.get("structured_output_fallback")),
                    "error_code": _string(span.get("error_code")),
                }
            )
        elif kind == "tool":
            tools.append(
                {
                    "name": _string(span.get("name")),
                    "tool_name": _string(span.get("tool_name")),
                    "success": bool(span.get("success")),
                    "error_code": _string(span.get("error_code")),
                }
            )
        elif kind == "workflow_event" and _string(span.get("name")) in {
            "after_sales_intake",
            "skill_selection",
            "memory_use_plan",
            "answer_obligation_contract",
        }:
            workflow_events.append(
                {
                    "name": _string(span.get("name")),
                    "route": _string(span.get("route")),
                    "success": bool(span.get("success")),
                    "selected_count": _nonnegative_int(span.get("selected_count")),
                    "injected_count": _nonnegative_int(span.get("injected_count")),
                    "actual_used_count": _nonnegative_int(span.get("actual_used_count")),
                    "required_count": _nonnegative_int(span.get("required_count")),
                    "covered_count": _nonnegative_int(span.get("covered_count")),
                    "repair_used": bool(span.get("repair_used")),
                }
            )
    by_route = ((metadata.get("answer_synthesis") or {}).get("by_route") or {})
    required_count = 0
    covered_count = 0
    repair_used = False
    for item in by_route.values() if isinstance(by_route, dict) else []:
        if not isinstance(item, dict):
            continue
        required_count += len(item.get("answer_obligations") or [])
        covered_count += len(item.get("obligation_coverage") or [])
        repair_used = repair_used or bool(item.get("repair_used"))
    skills = ((metadata.get("skills") or {}).get("by_route") or {})
    selected_skills = {
        str(route): list((value or {}).get("matched") or [])
        for route, value in skills.items()
        if isinstance(value, dict)
    }
    memory = metadata.get("memory") if isinstance(metadata.get("memory"), dict) else {}
    return {
        "route": _string(metadata.get("primary_route")),
        "executed_routes": _strings(metadata.get("executed_routes")),
        "http_status": int(http_status),
        "route_source": _string(metadata.get("route_source")),
        "route_action": {
            "action": _string((metadata.get("route_action") or {}).get("action")),
            "risk_flags": _strings((metadata.get("route_action") or {}).get("risk_flags")),
        },
        "agents": agents,
        "skills": selected_skills,
        "memory": {
            "synthesis_used": bool(memory.get("synthesis_used")),
            "used_memory_ids_count": int(memory.get("used_memory_ids_count") or 0),
        },
        "obligations": {
            "required_count": required_count,
            "covered_count": covered_count,
            "repair_used": repair_used,
        },
        "structured": structured,
        "tools": tools,
        "workflow_events": workflow_events,
    }


def _string(value: Any) -> str:
    return str(value).strip() if isinstance(value, (str, int, float)) else ""


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(_string(item) for item in value if _string(item)))


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


__all__ = ["TraceStore"]
