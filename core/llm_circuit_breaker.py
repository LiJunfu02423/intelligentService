from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class CircuitState:
    failures: int = 0
    opened_at: float | None = None


class LLMCircuitBreaker:
    def __init__(self, failure_threshold: int = 2, cooldown_s: float = 30.0, clock: Callable[[], float] = time.time):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._states: dict[str, CircuitState] = {}

    def is_open(self, key: str) -> bool:
        state = self._states.get(key)
        if not state or state.opened_at is None:
            return False
        if self.clock() - state.opened_at >= self.cooldown_s:
            self._states[key] = CircuitState()
            return False
        return True

    def record_success(self, key: str) -> None:
        self._states[key] = CircuitState()

    def record_failure(self, key: str) -> None:
        state = self._states.setdefault(key, CircuitState())
        state.failures += 1
        if state.failures >= self.failure_threshold:
            state.opened_at = self.clock()

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._states.clear()
            return
        self._states.pop(key, None)
