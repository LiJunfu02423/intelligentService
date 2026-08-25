from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable


SKILL_SELECTION_SCHEMA = "skill_selection_v1"
_SCOPES = {"tool_planning", "answer_synthesis", "both"}
_OBLIGATION_IMPACTS = {
    "answer_user_goal",
    "acknowledge_tool_state",
    "request_missing_field",
    "state_policy_boundary",
    "compare_candidate",
    "none",
}
SKILL_SELECTION_SYSTEM_PROMPT = (
    "你是网球商城的动态 Skill 选择 Agent。只按 skill_selection_v1 输出。"
    "根据已确定 route、用户原文和候选 Skill manifest 选择真正需要的 SOP。"
    "候选 metadata 的关键词和 priority 只用于理解候选，不可替代对用户语义的判断。"
    "不得返回 manifest 以外的 skill_id，不得修改 route、槽位、action、risk、工具参数或业务事实。"
    "无必要时返回空 selections。reason 必须说明选择依据，obligation_impacts 只描述该 SOP 对答案义务的约束类型。"
)


class SkillSelectionError(LLMServiceUnavailable):
    def __init__(self, error_code: str = "skill_selection_invalid"):
        super().__init__(error_code=error_code)


@dataclass(frozen=True)
class SkillSelection:
    skill_id: str
    scope: str
    reason: str
    obligation_impacts: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "scope": self.scope,
            "reason": self.reason,
            "obligation_impacts": list(self.obligation_impacts),
        }


@dataclass(frozen=True)
class SkillSelectionDecision:
    selections: tuple[SkillSelection, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"selections": [selection.to_dict() for selection in self.selections]}


class SkillSelector:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def select(
        self,
        *,
        route: str,
        message: str,
        candidates: list[dict[str, Any]],
    ) -> SkillSelectionDecision:
        normalized_candidates = _normalize_candidates(candidates)
        if not normalized_candidates:
            return SkillSelectionDecision(())
        payload = {
            "route": str(route),
            "user_message": str(message),
            "candidate_skills": normalized_candidates,
        }
        try:
            result = self.llm.structured_json(
                SKILL_SELECTION_SYSTEM_PROMPT,
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
                SKILL_SELECTION_SCHEMA,
                timeout_s=self.timeout_s,
            )
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise SkillSelectionError(str(exc) or "llm_client_error") from exc
        return _parse_result(result, {item["skill_id"] for item in normalized_candidates})


def _normalize_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in candidates:
        if not isinstance(item, dict):
            raise SkillSelectionError()
        skill_id = _string(item.get("skill_id"))
        name = _string(item.get("name"))
        version = _string(item.get("version"))
        summary = _string(item.get("content_summary"))
        routes = _strings(item.get("routes"))
        if not skill_id or skill_id in seen or not name or not version or not summary:
            raise SkillSelectionError()
        seen.add(skill_id)
        normalized.append(
            {
                "skill_id": skill_id,
                "name": name,
                "version": version,
                "routes": routes,
                "priority": item.get("priority"),
                "content_summary": summary,
            }
        )
    return normalized


def _parse_result(value: Any, allowed_ids: set[str]) -> SkillSelectionDecision:
    if not isinstance(value, dict) or not isinstance(value.get("selections"), list):
        raise SkillSelectionError()
    selections: list[SkillSelection] = []
    seen: set[str] = set()
    for item in value["selections"]:
        if not isinstance(item, dict):
            raise SkillSelectionError()
        skill_id = _string(item.get("skill_id"))
        scope = _string(item.get("scope"))
        reason = _string(item.get("reason"))
        impacts = tuple(_strings(item.get("obligation_impacts")))
        if (
            not skill_id
            or skill_id not in allowed_ids
            or skill_id in seen
            or scope not in _SCOPES
            or not reason
            or not impacts
            or set(impacts) - _OBLIGATION_IMPACTS
        ):
            raise SkillSelectionError()
        seen.add(skill_id)
        selections.append(SkillSelection(skill_id, scope, reason, impacts))
    return SkillSelectionDecision(tuple(selections))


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


__all__ = ["SKILL_SELECTION_SCHEMA", "SkillSelection", "SkillSelectionDecision", "SkillSelectionError", "SkillSelector"]
