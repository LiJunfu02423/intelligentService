from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any


class ConversationMemory:
    def __init__(
        self,
        max_messages: int = 20,
        summary_threshold: int = 12,
        summarizer: Callable[[list[dict[str, str]]], str] | None = None,
    ):
        self.max_messages = max_messages
        self.summary_threshold = summary_threshold
        self.summarizer = summarizer
        self._messages: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._summaries: dict[str, str] = {}

    def append(self, session_id: str, role: str, content: str) -> None:
        messages = self._messages[session_id]
        messages.append({"role": role, "content": content})
        if len(messages) >= self.summary_threshold and self.summarizer:
            try:
                self._summaries[session_id] = self.summarizer(messages)
            except Exception:
                pass
        if len(messages) > self.max_messages:
            del messages[: len(messages) - self.max_messages]

    def recent(self, session_id: str) -> list[dict[str, Any]]:
        return list(self._messages.get(session_id, []))

    def summary(self, session_id: str) -> str:
        return self._summaries.get(session_id, "")
