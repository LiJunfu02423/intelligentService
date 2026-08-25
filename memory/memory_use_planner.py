from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable


MEMORY_USE_PLAN_SCHEMA = "memory_use_plan_v1"
MEMORY_USE_PLAN_SYSTEM_PROMPT = (
    "你是网球商城的记忆使用规划 Agent。只按 memory_use_plan_v1 输出。"
    "根据已确定 route、当前用户原文和只读 safe_to_echo memory candidates，选择本轮回答确实需要且可向用户外显的 memory ID。"
    "不得选择候选以外的 ID，不得臆造记忆内容，不得修改 route、槽位、action、risk、工具参数或业务事实。"
    "结合 answer_context 中已经确定的回答约束判断记忆能否真正进入最终答案；不能真正使用时返回空 selected_memory_ids。"
)


class MemoryUsePlanError(LLMServiceUnavailable):
    def __init__(self, error_code: str = "memory_use_plan_invalid"):
        super().__init__(error_code=error_code)


@dataclass(frozen=True)
class MemoryUsePlan:
    selected_memory_ids: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"selected_memory_ids": list(self.selected_memory_ids), "reason": self.reason}


class MemoryUsePlanner:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def plan(
        self,
        *,
        route: str,
        action: str,
        message: str,
        candidates: list[dict[str, Any]],
        answer_context: dict[str, Any] | None = None,
    ) -> MemoryUsePlan:
        normalized_candidates = _normalize_candidates(candidates)
        if not normalized_candidates:
            return MemoryUsePlan((), "no_safe_memory_candidates")
        payload = {
            "route": str(route),
            "action": str(action),
            "user_message": str(message),
            "safe_memory_candidates": normalized_candidates,
            "answer_context": dict(answer_context or {}),
        }
        try:
            result = self.llm.structured_json(
                MEMORY_USE_PLAN_SYSTEM_PROMPT,
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
                MEMORY_USE_PLAN_SCHEMA,
                timeout_s=self.timeout_s,
            )
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise MemoryUsePlanError(str(exc) or "llm_client_error") from exc
        return _parse_result(result, {item["id"] for item in normalized_candidates})


def _normalize_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in candidates:
        if not isinstance(item, dict):
            raise MemoryUsePlanError()
        memory_id = _string(item.get("id"))
        memory_type = _string(item.get("type"))
        content = _string(item.get("content"))
        visibility = _string(item.get("visibility"))
        usable_for = _strings(item.get("usable_for"))
        if not memory_id or memory_id in seen or not memory_type or not content or visibility != "safe_to_echo":
            raise MemoryUsePlanError()
        seen.add(memory_id)
        normalized.append(
            {
                "id": memory_id,
                "type": memory_type,
                "content": content,
                "visibility": visibility,
                "usable_for": usable_for,
            }
        )
    return normalized


def _parse_result(value: Any, allowed_ids: set[str]) -> MemoryUsePlan:
    if not isinstance(value, dict):
        raise MemoryUsePlanError()
    selected = _strings(value.get("selected_memory_ids"))
    reason = _string(value.get("reason"))
    if not reason or len(selected) > 8 or set(selected) - allowed_ids:
        raise MemoryUsePlanError()
    return MemoryUsePlan(tuple(selected), reason)


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        text = _string(item)
        if text and text not in result:
            result.append(text)
    return result


def _string(value: Any) -> str:
    return str(value).strip() if isinstance(value, (str, int, float)) else ""


__all__ = ["MEMORY_USE_PLAN_SCHEMA", "MemoryUsePlan", "MemoryUsePlanError", "MemoryUsePlanner"]
