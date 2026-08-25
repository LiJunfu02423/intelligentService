from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any


@dataclass
class AgentInstanceStats:
    total: int = 0
    success: int = 0
    fallback: int = 0
    total_ms: int = 0
    consecutive_fails: int = 0
    monitor_penalty: float = 0.0
    automatic_penalty: float = 0.0
    feedback_penalty: float = 0.0
    active: int = 0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.total if self.total else 0.0

    def routing_score(self) -> float:
        latency_score = max(0.0, 1.0 - self.avg_ms / 5000.0)
        failure_factor = max(0.0, 1.0 - min(self.consecutive_fails, 5) * 0.12)
        fallback_factor = max(0.0, 1.0 - min(self.fallback, 5) * 0.08)
        return (
            self.success_rate * 0.7 + latency_score * 0.3
        ) * failure_factor * fallback_factor * (1.0 - min(0.9, max(0.0, self.monitor_penalty)))

    def record(self, success: bool, latency_ms: int, fallback_used: bool) -> None:
        self.total += 1
        self.total_ms += max(0, int(latency_ms))
        if success:
            self.success += 1
            self.consecutive_fails = 0
        else:
            self.consecutive_fails += 1
        if fallback_used:
            self.fallback += 1

    def set_automatic_penalty(self, penalty: float) -> None:
        self.automatic_penalty = _penalty(penalty)
        self.monitor_penalty = max(self.automatic_penalty, self.feedback_penalty)

    def set_feedback_penalty(self, penalty: float) -> None:
        self.feedback_penalty = _penalty(penalty)
        self.monitor_penalty = max(self.automatic_penalty, self.feedback_penalty)


@dataclass
class AgentInstance:
    agent_id: str
    route: str
    agent: Any
    capabilities: frozenset[str] = field(default_factory=frozenset)
    enabled: bool = True
    max_concurrency: int = 1
    stats: AgentInstanceStats = field(default_factory=AgentInstanceStats)

    def available(self) -> bool:
        return self.enabled and self.stats.active < max(1, self.max_concurrency)

    def snapshot(self) -> dict[str, float | int | bool | list[str]]:
        return {
            "enabled": self.enabled,
            "capabilities": sorted(self.capabilities),
            "max_concurrency": self.max_concurrency,
            "active": self.stats.active,
            "total": self.stats.total,
            "success": self.stats.success,
            "fallback": self.stats.fallback,
            "success_rate": self.stats.success_rate,
            "avg_ms": self.stats.avg_ms,
            "consecutive_fails": self.stats.consecutive_fails,
            "monitor_penalty": self.stats.monitor_penalty,
            "automatic_penalty": self.stats.automatic_penalty,
            "feedback_penalty": self.stats.feedback_penalty,
            "routing_score": self.stats.routing_score(),
        }


class AgentPool:
    """Selects and observes interchangeable instances inside one business route."""

    def __init__(self, route: str):
        self.route = route
        self._instances: dict[str, AgentInstance] = {}
        self._lock = Lock()

    def register(
        self,
        agent_id: str,
        agent: Any,
        *,
        capabilities: set[str] | frozenset[str] | None = None,
        enabled: bool = True,
        max_concurrency: int = 1,
    ) -> AgentInstance:
        if not agent_id:
            raise ValueError("agent_id is required")
        with self._lock:
            instance = AgentInstance(
                agent_id=agent_id,
                route=self.route,
                agent=agent,
                capabilities=frozenset(capabilities or set()),
                enabled=bool(enabled),
                max_concurrency=max(1, int(max_concurrency)),
            )
            self._instances[agent_id] = instance
            return instance

    def select(
        self,
        *,
        required_capabilities: set[str] | frozenset[str] | None = None,
        excluded_agent_ids: set[str] | None = None,
    ) -> AgentInstance | None:
        required = frozenset(required_capabilities or set())
        excluded = excluded_agent_ids or set()
        with self._lock:
            candidates = [
                instance
                for instance in self._instances.values()
                if instance.agent_id not in excluded
                and instance.available()
                and required.issubset(instance.capabilities)
            ]
            if not candidates:
                return None
            return max(candidates, key=lambda item: item.stats.routing_score())

    def acquire(self, agent_id: str) -> None:
        with self._lock:
            instance = self._instances.get(agent_id)
            if instance is None or not instance.available():
                raise RuntimeError("agent_instance_unavailable")
            instance.stats.active += 1

    def release(self, agent_id: str) -> None:
        with self._lock:
            instance = self._instances.get(agent_id)
            if instance is not None:
                instance.stats.active = max(0, instance.stats.active - 1)

    def record(self, agent_id: str, *, success: bool, latency_ms: int, fallback_used: bool = False) -> None:
        with self._lock:
            instance = self._instances.get(agent_id)
            if instance is not None:
                instance.stats.record(success, latency_ms, fallback_used)

    def set_enabled(self, agent_id: str, enabled: bool) -> None:
        with self._lock:
            if agent_id not in self._instances:
                raise KeyError(agent_id)
            self._instances[agent_id].enabled = bool(enabled)

    def update_monitor_penalties(self, penalties: dict[str, float]) -> None:
        with self._lock:
            for agent_id, penalty in penalties.items():
                instance = self._instances.get(agent_id)
                if instance is not None:
                    instance.stats.set_automatic_penalty(penalty)

    def update_feedback_penalties(self, penalties: dict[str, float]) -> None:
        """Apply instance-specific operational feedback inside this fixed route only."""
        with self._lock:
            for agent_id, instance in self._instances.items():
                instance.stats.set_feedback_penalty(penalties.get(agent_id, 0.0))

    def stats_snapshot(self) -> dict[str, dict[str, float | int | bool | list[str]]]:
        with self._lock:
            return {agent_id: instance.snapshot() for agent_id, instance in self._instances.items()}


__all__ = ["AgentInstance", "AgentInstanceStats", "AgentPool"]


def _penalty(value: float) -> float:
    return min(0.9, max(0.0, float(value)))
