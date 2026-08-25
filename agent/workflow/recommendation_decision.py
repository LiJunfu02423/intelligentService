from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable


RECOMMENDATION_DECISION_SYSTEM_PROMPT = (
    "你是网球商城商品推荐决策 Agent。"
    "根据用户原文、已提取槽位和候选的已验证资料，决定主推候选、备选候选，或是否需要澄清。"
    "不得输出候选列表以外的 product_id，不得编造价格、库存、适配性、证据或用户约束。"
    "user_constraints 的 source_span 必须逐字来自用户原文。"
    "candidate_evaluations 必须覆盖全部候选，evidence_ids 只能使用该候选提供的已验证 evidence_ids。"
    "候选的 evidence_by_claim_type 是 evidence_ids 的语义索引；使用价格、库存或商品事实时必须匹配对应 claim_type。"
    "预算和跨币种状态仅以候选资料中的 budget_evaluation 与 exchange_rate_status 为准。"
    "candidate_evaluation.satisfies 填写该候选满足的 user_constraints.constraint_id。"
    "主推候选必须带有证据；无法据此选择时在 clarification_needed 中写出待澄清事项。"
)


class RecommendationDecisionValidationError(LLMServiceUnavailable):
    def __init__(self, error_code: str = "recommendation_decision_invalid"):
        super().__init__(error_code=error_code)


@dataclass(frozen=True)
class UserConstraint:
    constraint_id: str
    name: str
    source_span: str
    priority: str

    def to_dict(self) -> dict[str, str]:
        return {
            "constraint_id": self.constraint_id,
            "name": self.name,
            "source_span": self.source_span,
            "priority": self.priority,
        }


@dataclass(frozen=True)
class CandidateEvaluation:
    product_id: str
    satisfies: tuple[str, ...] = field(default_factory=tuple)
    tradeoffs: tuple[str, ...] = field(default_factory=tuple)
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "product_id": self.product_id,
            "satisfies": list(self.satisfies),
            "tradeoffs": list(self.tradeoffs),
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class RecommendationDecision:
    user_constraints: tuple[UserConstraint, ...]
    candidate_evaluations: tuple[CandidateEvaluation, ...]
    primary_product_id: str | None
    alternative_product_ids: tuple[str, ...]
    clarification_needed: tuple[str, ...]
    decision_reason: str
    exchange_rate_status: str

    @classmethod
    def empty(cls, exchange_rate_status: str = "not_requested") -> "RecommendationDecision":
        return cls((), (), None, (), (), "no verified recommendation candidates", exchange_rate_status)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_constraints": [item.to_dict() for item in self.user_constraints],
            "candidate_evaluations": [item.to_dict() for item in self.candidate_evaluations],
            "primary_product_id": self.primary_product_id,
            "alternative_product_ids": list(self.alternative_product_ids),
            "clarification_needed": list(self.clarification_needed),
            "decision_reason": self.decision_reason,
            "exchange_rate_status": self.exchange_rate_status,
        }


class RecommendationDecisionAgent:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def decide(
        self,
        *,
        message: str,
        slots: dict[str, Any],
        candidates: list[dict[str, Any]],
        exchange_rate_status: str,
    ) -> RecommendationDecision:
        normalized_candidates = _validated_candidates(candidates)
        if not normalized_candidates:
            return RecommendationDecision.empty(exchange_rate_status)
        payload = {
            "user_message": message,
            "slots": dict(slots),
            "candidates": normalized_candidates,
            "exchange_rate_status": exchange_rate_status,
        }
        try:
            result = self.llm.structured_json(
                RECOMMENDATION_DECISION_SYSTEM_PROMPT,
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
                "recommendation_decision_v2",
                timeout_s=self.timeout_s,
            )
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        return _parse_decision(result, message, normalized_candidates, exchange_rate_status)


def _validated_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise RecommendationDecisionValidationError("recommendation_candidate_invalid")
        product_id = _string(candidate.get("product_id"))
        if not product_id or product_id in seen_ids:
            raise RecommendationDecisionValidationError("recommendation_candidate_invalid")
        seen_ids.add(product_id)
        evidence_ids = _string_list(candidate.get("evidence_ids"))
        normalized.append(
            {
                "product_id": product_id,
                "display_name": _string(candidate.get("display_name")) or product_id,
                "summary": _string(candidate.get("summary")),
                "verified_fields": dict(candidate.get("verified_fields") or {}),
                "price": dict(candidate.get("price") or {}),
                "budget_evaluation": dict(candidate.get("budget_evaluation") or {}),
                "evidence_ids": evidence_ids,
                "evidence_by_claim_type": _validated_evidence_by_claim_type(
                    candidate.get("evidence_by_claim_type"),
                    evidence_ids,
                ),
            }
        )
    return normalized


def _validated_evidence_by_claim_type(
    value: Any,
    evidence_ids: list[str],
) -> dict[str, list[str]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise RecommendationDecisionValidationError("recommendation_candidate_invalid")
    allowed = set(evidence_ids)
    result: dict[str, list[str]] = {}
    for claim_type, raw_ids in sorted(value.items(), key=lambda item: str(item[0])):
        normalized_type = _string(claim_type)
        ids = _string_list(raw_ids)
        if not normalized_type or set(ids) - allowed:
            raise RecommendationDecisionValidationError("recommendation_candidate_invalid")
        result[normalized_type] = ids
    return result


def _parse_decision(
    result: Any,
    message: str,
    candidates: list[dict[str, Any]],
    exchange_rate_status: str,
) -> RecommendationDecision:
    if not isinstance(result, dict):
        raise RecommendationDecisionValidationError()
    candidate_ids = [item["product_id"] for item in candidates]
    allowed_ids = set(candidate_ids)
    allowed_evidence = {item["product_id"]: set(item["evidence_ids"]) for item in candidates}
    constraints = _parse_constraints(result.get("user_constraints"), message)
    evaluations = _parse_evaluations(
        result.get("candidate_evaluations"),
        candidate_ids,
        allowed_evidence,
        {item.constraint_id for item in constraints},
    )
    evaluation_by_id = {item.product_id: item for item in evaluations}
    primary_product_id = _nullable_string(result.get("primary_product_id"))
    if primary_product_id is not None and primary_product_id not in allowed_ids:
        raise RecommendationDecisionValidationError()
    if primary_product_id is not None:
        primary_evaluation = evaluation_by_id[primary_product_id]
        if not primary_evaluation.evidence_ids:
            raise RecommendationDecisionValidationError()
    alternatives = tuple(_string_list(result.get("alternative_product_ids")))
    if len(alternatives) != len(set(alternatives)):
        raise RecommendationDecisionValidationError()
    if set(alternatives) - allowed_ids or primary_product_id in alternatives:
        raise RecommendationDecisionValidationError()
    clarification_needed = tuple(_string_list(result.get("clarification_needed")))
    if primary_product_id is None and not clarification_needed:
        raise RecommendationDecisionValidationError()
    decision_reason = _string(result.get("decision_reason"))
    if not decision_reason:
        raise RecommendationDecisionValidationError()
    return RecommendationDecision(
        user_constraints=constraints,
        candidate_evaluations=evaluations,
        primary_product_id=primary_product_id,
        alternative_product_ids=alternatives,
        clarification_needed=clarification_needed,
        decision_reason=decision_reason,
        exchange_rate_status=exchange_rate_status,
    )


def _parse_constraints(value: Any, message: str) -> tuple[UserConstraint, ...]:
    if not isinstance(value, list):
        raise RecommendationDecisionValidationError()
    constraints: list[UserConstraint] = []
    seen_ids: set[str] = set()
    normalized_message = _normalize(message)
    for item in value:
        if not isinstance(item, dict):
            raise RecommendationDecisionValidationError()
        constraint_id = _string(item.get("constraint_id"))
        name = _string(item.get("name"))
        source_span = _string(item.get("source_span"))
        priority = _string(item.get("priority"))
        if (
            not constraint_id
            or constraint_id in seen_ids
            or not name
            or not source_span
            or priority not in {"required", "preference"}
            or _normalize(source_span) not in normalized_message
        ):
            raise RecommendationDecisionValidationError()
        seen_ids.add(constraint_id)
        constraints.append(UserConstraint(constraint_id, name, source_span, priority))
    return tuple(constraints)


def _parse_evaluations(
    value: Any,
    candidate_ids: list[str],
    allowed_evidence: dict[str, set[str]],
    constraint_ids: set[str],
) -> tuple[CandidateEvaluation, ...]:
    if not isinstance(value, list) or len(value) != len(candidate_ids):
        raise RecommendationDecisionValidationError()
    evaluations: list[CandidateEvaluation] = []
    seen_ids: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            raise RecommendationDecisionValidationError()
        product_id = _string(item.get("product_id"))
        satisfies = _string_list(item.get("satisfies"))
        tradeoffs = _string_list(item.get("tradeoffs"))
        evidence_ids = _string_list(item.get("evidence_ids"))
        if (
            not product_id
            or product_id in seen_ids
            or product_id not in allowed_evidence
            or len(satisfies) != len(set(satisfies))
            or set(satisfies) - constraint_ids
            or len(tradeoffs) > 8
            or set(evidence_ids) - allowed_evidence[product_id]
        ):
            raise RecommendationDecisionValidationError()
        seen_ids.add(product_id)
        evaluations.append(CandidateEvaluation(product_id, tuple(satisfies), tuple(tradeoffs), tuple(evidence_ids)))
    if seen_ids != set(candidate_ids):
        raise RecommendationDecisionValidationError()
    return tuple(evaluations)


def _string(value: Any) -> str:
    return str(value).strip() if isinstance(value, (str, int, float)) else ""


def _nullable_string(value: Any) -> str | None:
    if value is None:
        return None
    normalized = _string(value)
    return normalized or None


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise RecommendationDecisionValidationError()
    result = [_string(item) for item in value]
    if any(not item for item in result):
        raise RecommendationDecisionValidationError()
    return result


def _normalize(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold()
