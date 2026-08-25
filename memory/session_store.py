from __future__ import annotations

from collections import defaultdict
from typing import Any


class InMemorySessionStore:
    def __init__(self, max_messages: int = 20):
        self.max_messages = max_messages
        self._messages: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def append(self, session_id: str, role: str, content: str) -> None:
        messages = self._messages[session_id]
        messages.append({"role": role, "content": content})
        if len(messages) > self.max_messages:
            del messages[: len(messages) - self.max_messages]

    def get(self, session_id: str) -> list[dict[str, Any]]:
        return list(self._messages.get(session_id, []))

    def count(self, session_id: str) -> int:
        return len(self._messages.get(session_id, []))
