from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentState:
    message: str
    user_id: str
    session_id: str
    locale: str = "zh"
    route: str = "general_chat"
    slots: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
