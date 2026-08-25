from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from agent.workflow.route_plan import VALID_ROUTES


SubgraphHandler = Callable[..., object]


@dataclass
class SubgraphStats:
    total: int = 0
    success: int = 0
    total_ms: int = 0
    consecutive_fails: int = 0
    monitor_penalty: float = 0.0

    @property
    def success_rate(self) -> float:
        if self.total <= 0:
            return 1.0
        return self.success / self.total

    @property
    def avg_ms(self) -> float:
        if self.total <= 0:
            return 0.0
        return self.total_ms / self.total

    def routing_score(self) -> float:
        latency_score = max(0.0, 1.0 - (self.avg_ms / 5000.0))
        failure_penalty = max(0.0, 1.0 - min(self.consecutive_fails, 5) * 0.12)
        monitor_penalty = min(0.9, max(0.0, self.monitor_penalty))
        return (self.success_rate * 0.7 + latency_score * 0.3) * failure_penalty * (1.0 - monitor_penalty)

    def record(self, success: bool, latency_ms: int) -> None:
        self.total += 1
        self.total_ms += max(0, int(latency_ms))
        if success:
            self.success += 1
            self.consecutive_fails = 0
        else:
            self.consecutive_fails += 1

    def snapshot(self) -> dict[str, float | int]:
        return {
            "total": self.total,
            "success": self.success,
            "success_rate": self.success_rate,
            "avg_ms": self.avg_ms,
            "consecutive_fails": self.consecutive_fails,
            "routing_score": self.routing_score(),
            "monitor_penalty": self.monitor_penalty,
        }


class SubgraphRegistry:
    def __init__(self, handlers: dict[str, SubgraphHandler | None] | None = None):
        self._handlers = handlers or {}
        self._stats = {route: SubgraphStats() for route in VALID_ROUTES}

    @classmethod
    def default(cls) -> "SubgraphRegistry":
        return cls({route: None for route in VALID_ROUTES})

    def get(self, route: str) -> SubgraphHandler | None:
        if route not in VALID_ROUTES:
            raise KeyError(f"unknown route: {route}")
        return self._handlers.get(route)

    def record(self, route: str, success: bool, latency_ms: int) -> None:
        if route not in self._stats:
            self._stats[route] = SubgraphStats()
        self._stats[route].record(success, latency_ms)

    def update_monitor_penalties(self, penalties: dict[str, float]) -> None:
        for route, penalty in penalties.items():
            if route not in self._stats:
                continue
            self._stats[route].monitor_penalty = min(0.9, max(0.0, float(penalty)))

    def stats_snapshot(self) -> dict[str, dict[str, float | int]]:
        return {route: stats.snapshot() for route, stats in sorted(self._stats.items())}
