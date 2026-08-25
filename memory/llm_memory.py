from __future__ import annotations

from typing import Any

from core.llm_client import BaseLLMClient


class LLMMemorySummarizer:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def __call__(self, messages: list[dict[str, Any]]) -> str:
        text = _messages_text(messages)
        if not text:
            return ""
        payload = self.llm.structured_json(
            "你是网球商城客服的对话记忆摘要器。用中文输出简洁摘要，只保留用户偏好、预算、品类、订单和售后关键事实。",
            text,
            "summary_v1",
            timeout_s=self.timeout_s,
        )
        return str(payload.get("summary") or "").strip()


class LLMProfileExtractor:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def __call__(self, messages: list[dict[str, Any]]) -> dict[str, str]:
        text = _messages_text(messages[-10:])
        if not text:
            return {"key": "conversation_preference", "type": "profile", "content": ""}
        payload = self.llm.structured_json(
            "你是网球商城客服的用户画像提取器。提炼稳定偏好和实体，避免记录敏感支付信息；只输出中文摘要。",
            text,
            "summary_v1",
            timeout_s=self.timeout_s,
        )
        return {
            "key": "conversation_preference",
            "type": "profile",
            "content": str(payload.get("summary") or "").strip(),
        }


def _messages_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in messages:
        role = str(item.get("role") or "unknown")
        content = str(item.get("content") or "").strip()
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts)
