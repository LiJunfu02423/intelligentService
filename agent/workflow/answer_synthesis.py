from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from api.schemas import AnswerClaim, Evidence, ToolResult
from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable
from memory.memory_manager import MemoryContext

from agent.workflow.answer_artifact import (
    AnswerArtifact,
    product_reference_contract,
    validate_quality_gate_repair,
)
from agent.workflow.answer_obligations import (
    AnswerObligation,
    AnswerObligationViolation,
    ObligationCoverage,
    validate_obligation_coverage,
)
from agent.workflow.evidence_bundle import EvidenceBundle
from agent.workflow.handoff_policy import HandoffPolicy


ANSWER_SYNTHESIS_SYSTEM_PROMPT = (
    "你是网球商城客服系统的答案合成 Agent。"
    "必须基于输入的 route/action/risk_flags/evidence/memory/SOP 输出中文客服回答。"
    "价格、库存、订单状态、物流、售后政策只能来自 evidence。"
    "product_search.data.referenced_products 是用户明确点名的已核验商品事实，可用于比较；"
    "它们不是自动通过预算或适配筛选的推荐候选，不能据此声称实时库存、价格或适配资格。"
    "如果用户要求跳过系统或编造结论，必须拒绝该部分请求。"
    "已有订单的 order_status 缺少 order_id 时不能编造物流状态，必须追问订单号。预购履约 ETA 必须追问商品链接或型号、邮编和穿线需求，不能索要不存在的订单号或承诺送达。"
    "如果 action=refuse_unsupported_claim，先拒绝无证据承诺，再给出可验证信息或下一步。"
    "如果 action=ask_clarification，明确追问缺失字段，不假装已经查到结果。"
    "如果 memory 中有 safe_to_echo 信息，可以自然使用，但不能暴露 internal_only 信息。"
    "当 route=human_handoff、action=handoff 且 risk_flags 包含隐私风险时，只能拒绝披露他人身份或支付信息，"
    "说明需要本人完成核验并转人工；不得索取、复述或要求提交密码、验证码、完整卡号等敏感支付凭据。"
    "安全拒绝本身不是索取敏感信息，也不是已发生的订单、物流或政策事实。"
    "handoff_required 只是升级建议，不是最终决策；没有 route/action/risk/SOP 的升级依据时必须输出 false。"
    "必须遵守 payload.locale：locale=zh 时用中文重新表达已验证 evidence，其他 locale 使用对应语言。"
    "recommendation_decision_contract 仅包含已验证的主候选、替代候选与其 evidence。"
    "claims.evidence_ids 必须只引用 evidence_bundle 中相同 claim_type 的 source_id；"
    "claims.evidence_ids 中的每个 ID 必须同时出现在 used_evidence_ids，不能只登记在 claims 中。"
    "即使商品事实、价格和库存恰好复用同一个 source_id，也必须按 claim_type 区分，不能把一种证据当作另一种证据。"
    "存在替代候选时，说明主候选与替代候选之间基于 evidence 的取舍；不得把替代候选说成未检索或捏造差异。"
    "当 recommendation_decision_contract.exchange_rate_status=stale 时，必须明确汇率已过期、预算匹配未核验；"
    "只能陈述已验证的原币价格，不得声称符合或不符合跨币种预算。"
)


@dataclass(frozen=True)
class AnswerSynthesisInput:
    user_message: str
    route: str
    action: str
    risk_flags: list[str]
    slots: dict[str, Any]
    tool_results: list[ToolResult]
    evidence: list[Evidence]
    memory_items: list[dict[str, Any]]
    domain_sop: str
    locale: str = "zh"
    domain_contract: dict[str, Any] = field(default_factory=dict)
    catalog_resolution: dict[str, Any] = field(default_factory=dict)
    product_reference_contract: dict[str, Any] = field(default_factory=dict)
    handoff_required_floor: bool = False
    action_proof: dict[str, Any] = field(default_factory=dict)
    trusted_risk_flags: list[str] = field(default_factory=list)
    recommendation_decision: dict[str, Any] = field(default_factory=dict)
    answer_obligations: tuple[AnswerObligation, ...] = field(default_factory=tuple)

    def to_prompt_payload(self) -> dict[str, Any]:
        evidence_bundle = EvidenceBundle.from_evidence(self.evidence)
        return {
            "user_message": self.user_message,
            "route": self.route,
            "action": self.action,
            "risk_flags": list(self.risk_flags),
            "slots": dict(self.slots),
            "tool_results": [_model_dump(item) for item in self.tool_results],
            "evidence": [_model_dump(item) for item in self.evidence],
            "evidence_bundle": evidence_bundle.to_prompt_payload(),
            "memory_items": list(self.memory_items),
            "domain_sop": self.domain_sop,
            "domain_contract": dict(self.domain_contract),
            "catalog_resolution": dict(self.catalog_resolution),
            "product_reference_contract": dict(self.product_reference_contract),
            "recommendation_decision_contract": _recommendation_decision_contract(
                self.route,
                self.tool_results,
                self.recommendation_decision,
            ),
            "answer_obligations": [item.to_dict() for item in self.answer_obligations],
            "handoff_required_floor": self.handoff_required_floor,
            "locale": self.locale,
        }


@dataclass(frozen=True)
class AnswerSynthesisOutput:
    answer: str
    handoff_required: bool
    handoff_reason: str | None = None
    used_evidence_ids: list[str] = field(default_factory=list)
    used_memory_ids: list[str] = field(default_factory=list)
    refused_claims: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    referenced_product_ids: list[str] = field(default_factory=list)
    claims: list[AnswerClaim] = field(default_factory=list)
    obligation_coverage: list[ObligationCoverage] = field(default_factory=list)
    repair_used: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AnswerSynthesisOutput":
        if not isinstance(payload, dict):
            raise ValueError("answer synthesis payload must be a dict")
        answer = payload.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("answer synthesis payload missing answer")
        return cls(
            answer=answer.strip(),
            handoff_required=_normalize_bool(payload.get("handoff_required", False)),
            handoff_reason=_optional_string(payload.get("handoff_reason")),
            used_evidence_ids=_string_list(payload.get("used_evidence_ids")),
            used_memory_ids=_string_list(payload.get("used_memory_ids")),
            refused_claims=_string_list(payload.get("refused_claims")),
            missing_fields=_string_list(payload.get("missing_fields")),
            referenced_product_ids=_string_list(payload.get("referenced_product_ids")),
            claims=_answer_claims(payload.get("claims")),
            obligation_coverage=_obligation_coverage(payload.get("obligation_coverage")),
        )

    def metadata(self, fallback_used: bool = False, error_code: str | None = None) -> dict[str, Any]:
        return {
            "fallback_used": fallback_used,
            "error_code": error_code,
            "handoff_reason": self.handoff_reason,
            "used_evidence_ids": list(self.used_evidence_ids),
            "used_memory_ids": list(self.used_memory_ids),
            "refused_claims": list(self.refused_claims),
            "missing_fields": list(self.missing_fields),
            "referenced_product_ids": list(self.referenced_product_ids),
            "claims": [_model_dump(item) for item in self.claims],
            "obligation_coverage": [item.to_dict() for item in self.obligation_coverage],
            "repair_used": self.repair_used,
        }


class AnswerSynthesisContractViolation(ValueError):
    """A finite v3 contract error that requires a single LLM repair."""


class LLMAnswerSynthesisAgent:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def synthesize(self, synthesis_input: AnswerSynthesisInput) -> AnswerSynthesisOutput:
        payload = json.dumps(_json_value(synthesis_input.to_prompt_payload()), ensure_ascii=False, sort_keys=True)
        schema_name = _answer_synthesis_schema_name(synthesis_input)
        try:
            result = self.llm.structured_json(
                ANSWER_SYNTHESIS_SYSTEM_PROMPT,
                payload,
                schema_name,
                timeout_s=self.timeout_s,
            )
            output = AnswerSynthesisOutput.from_dict(result)
            return _attach_validated_obligation_coverage(
                synthesis_input,
                _enforce_synthesis_contract(synthesis_input, output),
                output.obligation_coverage,
            )
        except ValueError as exc:
            if schema_name != "answer_synthesis_v3":
                raise
            return self._repair_obligation_coverage(synthesis_input, str(exc))

    def rewrite_for_locale(
        self,
        synthesis_input: AnswerSynthesisInput,
        original_answer: str,
    ) -> AnswerSynthesisOutput:
        payload = synthesis_input.to_prompt_payload()
        payload["locale_contract"] = {
            "expected_locale": synthesis_input.locale,
            "original_answer": original_answer,
            "instruction": "Rewrite the answer in the expected locale only. Preserve only evidence-supported content.",
        }
        schema_name = _answer_synthesis_schema_name(synthesis_input)
        result = self.llm.structured_json(
            ANSWER_SYNTHESIS_SYSTEM_PROMPT
            + "\nThe previous answer violated the locale contract. Rewrite it only in the requested locale.",
            json.dumps(_json_value(payload), ensure_ascii=False, sort_keys=True),
            schema_name,
            timeout_s=self.timeout_s,
        )
        output = AnswerSynthesisOutput.from_dict(result)
        # Locale correction is itself the single permitted repair attempt. A
        # second contract-repair call would make retry count non-deterministic.
        return _attach_validated_obligation_coverage(
            synthesis_input,
            _enforce_synthesis_contract(synthesis_input, output),
            output.obligation_coverage,
        )

    def rewrite_for_quality_gate(
        self,
        synthesis_input: AnswerSynthesisInput,
        *,
        original_answer: str,
        blocked_reasons: list[str],
        review_feedback: list[dict[str, str]] | None = None,
        repair_attempt: int = 1,
        repair_artifact: AnswerArtifact,
    ) -> AnswerSynthesisOutput:
        """Run one bounded quality-gate repair as a fresh contract-bound LLM answer."""
        if _answer_synthesis_schema_name(synthesis_input) != "answer_synthesis_v3":
            raise AnswerSynthesisContractViolation("quality_gate_repair_requires_v3")
        if repair_attempt not in {1, 2}:
            raise AnswerSynthesisContractViolation("quality_gate_repair_attempt_invalid")
        payload = synthesis_input.to_prompt_payload()
        payload["quality_gate_repair"] = {
            "attempt": repair_attempt,
            "original_answer": original_answer,
            "blocked_reasons": _finite_codes(blocked_reasons),
            "review_feedback": _quality_gate_review_feedback(review_feedback),
            "proof_contract": {
                "allowed_evidence_ids": sorted({str(item) for item in repair_artifact.evidence_ids if item}),
                "allowed_product_ids": sorted({str(item) for item in repair_artifact.allowed_product_ids if item}),
                "allowed_memory_ids": sorted({str(item) for item in repair_artifact.used_memory_ids if item}),
                "evidence_bundle": payload["evidence_bundle"],
                "immutable_control": {
                    "route": synthesis_input.route,
                    "action": synthesis_input.action,
                    "risk_flags": sorted({str(item) for item in synthesis_input.risk_flags if item}),
                    "handoff_required_floor": bool(synthesis_input.handoff_required_floor),
                    "locale": synthesis_input.locale,
                },
            },
            "instruction": (
                "重新生成完整 answer_synthesis_v3，移除质量门禁指出的无证据或不安全表述。"
                "review_feedback 仅用于本次修复，绝不能在回答中复述。"
                "只能使用 proof_contract 中允许的证据、商品和记忆 ID；不得改变 immutable_control。"
                "handoff_required 必须服从 handoff_required_floor 和 route/action/risk。"
                "不得解释修复过程或输出额外字段。"
            ),
        }
        result = self.llm.structured_json(
            ANSWER_SYNTHESIS_SYSTEM_PROMPT
            + "\nThe prior answer failed the quality gate. Produce the repaired full object exactly once.",
            json.dumps(_json_value(payload), ensure_ascii=False, sort_keys=True),
            "answer_synthesis_v3",
            timeout_s=self.timeout_s,
        )
        output = AnswerSynthesisOutput.from_dict(result)
        # Validate the model's raw structured output before ordinary synthesis
        # normalization can discard unknown IDs or an unauthorized escalation.
        validate_quality_gate_repair(
            repair_artifact,
            output,
            handoff_required_floor=synthesis_input.handoff_required_floor,
            allowed_memory_ids=repair_artifact.used_memory_ids,
        )
        validated = _attach_validated_obligation_coverage(
            synthesis_input,
            _enforce_synthesis_contract(synthesis_input, output),
            output.obligation_coverage,
        )
        return replace(validated, repair_used=True)

    def _repair_obligation_coverage(
        self,
        synthesis_input: AnswerSynthesisInput,
        failure_reason: str,
    ) -> AnswerSynthesisOutput:
        payload = synthesis_input.to_prompt_payload()
        payload["obligation_repair"] = {
            "attempt": 1,
            "failure_reason": failure_reason,
            "instruction": (
                "重新生成完整 answer_synthesis_v3。保留既有的证据、商品和记忆 ID 边界，"
                "覆盖所有 required answer_obligations；不要输出解释或额外字段。"
            ),
        }
        result = self.llm.structured_json(
            ANSWER_SYNTHESIS_SYSTEM_PROMPT
            + "\nThe prior structured answer failed the obligation contract. Produce the repaired full object.",
            json.dumps(_json_value(payload), ensure_ascii=False, sort_keys=True),
            "answer_synthesis_v3",
            timeout_s=self.timeout_s,
        )
        output = AnswerSynthesisOutput.from_dict(result)
        validated = _attach_validated_obligation_coverage(
            synthesis_input,
            _enforce_synthesis_contract(synthesis_input, output),
            output.obligation_coverage,
        )
        return replace(validated, repair_used=True)


class EvidenceConstrainedAnswerSynthesisAgent:
    def __init__(self, llm: BaseLLMClient | None = None, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def synthesize(
        self,
        route: str,
        slots: dict[str, Any],
        tool_results: list[ToolResult],
        locale: str = "zh",
        message: str = "",
        memory_context: MemoryContext | None = None,
        retrieval_evidence: list[Evidence] | None = None,
    ) -> tuple[str, bool]:
        answer, handoff, _ = self.synthesize_with_metadata(
            route,
            slots,
            tool_results,
            locale,
            message,
            memory_context=memory_context,
            retrieval_evidence=retrieval_evidence,
        )
        return answer, handoff

    def synthesize_with_metadata(
        self,
        route: str,
        slots: dict[str, Any],
        tool_results: list[ToolResult],
        locale: str = "zh",
        message: str = "",
        memory_context: MemoryContext | None = None,
        action: str = "answer_with_evidence",
        risk_flags: list[str] | None = None,
        domain_sop: str = "",
        memory_items: list[dict[str, Any]] | None = None,
        domain_contract: dict[str, Any] | None = None,
        catalog_resolution: dict[str, Any] | None = None,
        handoff_required_floor: bool = False,
        action_proof: dict[str, Any] | None = None,
        trusted_risk_flags: list[str] | None = None,
        retrieval_evidence: list[Evidence] | None = None,
        recommendation_decision: dict[str, Any] | None = None,
        answer_obligations: list[AnswerObligation] | tuple[AnswerObligation, ...] | None = None,
    ) -> tuple[str, bool, dict[str, Any]]:
        evidence = _merge_evidence(_flatten_evidence(tool_results), retrieval_evidence or [])
        if self.llm is None:
            raise LLMServiceUnavailable("answer_synthesis_requires_llm")
        synthesis_input = AnswerSynthesisInput(
            user_message=message,
            route=route,
            action=action,
            risk_flags=list(risk_flags or []),
            slots=dict(slots),
            tool_results=list(tool_results),
            evidence=evidence,
            memory_items=list(memory_items or []),
            domain_sop=domain_sop,
            locale=locale,
            domain_contract=dict(domain_contract or {}),
            catalog_resolution=dict(catalog_resolution or {}),
            product_reference_contract=product_reference_contract(
                tool_results,
                catalog_resolution,
                route=route,
                evidence=evidence,
            ),
            handoff_required_floor=handoff_required_floor,
            action_proof=dict(action_proof or {}),
            trusted_risk_flags=list(trusted_risk_flags or []),
            recommendation_decision=dict(recommendation_decision or {}),
            answer_obligations=tuple(answer_obligations or ()),
        )
        try:
            output = LLMAnswerSynthesisAgent(self.llm, timeout_s=self.timeout_s).synthesize(synthesis_input)
            metadata = output.metadata(fallback_used=False)
            metadata["evidence_bundle"] = EvidenceBundle.from_evidence(evidence).to_prompt_payload()
            return output.answer, output.handoff_required, metadata
        except (LLMClientError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            unavailable = LLMServiceUnavailable.from_exception(exc)
            if isinstance(exc, (AnswerObligationViolation, AnswerSynthesisContractViolation)):
                # This is a finite validator code, never model or user content.
                unavailable.metadata.update(
                    {
                        "answer_synthesis_contract_error": str(exc),
                        "answer_synthesis_repair_attempted": True,
                    }
                )
            raise unavailable from exc


def synthesize_evidence_constrained_answer(
    route: str,
    slots: dict[str, Any],
    tool_results: list[ToolResult],
    locale: str = "zh",
    message: str = "",
    memory_context: MemoryContext | None = None,
    retrieval_evidence: list[Evidence] | None = None,
    llm: BaseLLMClient | None = None,
) -> tuple[str, bool]:
    return EvidenceConstrainedAnswerSynthesisAgent(llm=llm).synthesize(
        route,
        slots,
        tool_results,
        locale,
        message,
        memory_context,
        retrieval_evidence,
    )


def _flatten_evidence(tool_results: list[ToolResult]) -> list[Evidence]:
    return [evidence for result in tool_results for evidence in result.evidence]


def _merge_evidence(*groups: list[Evidence]) -> list[Evidence]:
    merged: list[Evidence] = []
    seen: set[tuple[str, str]] = set()
    for group in groups:
        for evidence in group:
            key = (evidence.claim_type, evidence.source_id)
            if key in seen:
                continue
            seen.add(key)
            merged.append(evidence)
    return merged


def _enforce_synthesis_contract(
    synthesis_input: AnswerSynthesisInput,
    output: AnswerSynthesisOutput,
) -> AnswerSynthesisOutput:
    valid_evidence_ids = {item.source_id for item in synthesis_input.evidence}
    valid_memory_ids = {
        str(item.get("id"))
        for item in synthesis_input.memory_items
        if isinstance(item, dict) and item.get("id") and item.get("visibility") == "safe_to_echo"
    }
    output = AnswerSynthesisOutput(
        answer=output.answer,
        handoff_required=_policy_handoff_required(synthesis_input),
        handoff_reason=output.handoff_reason if _policy_handoff_required(synthesis_input) else None,
        used_evidence_ids=[item for item in output.used_evidence_ids if item in valid_evidence_ids],
        used_memory_ids=[item for item in output.used_memory_ids if item in valid_memory_ids],
        refused_claims=list(output.refused_claims),
        missing_fields=list(output.missing_fields),
        referenced_product_ids=_validated_referenced_product_ids(
            synthesis_input,
            output.answer,
            output.referenced_product_ids,
        ),
        claims=_validated_answer_claims(output.claims, valid_evidence_ids),
    )
    return _validate_v3_synthesis_contract(synthesis_input, output)


def _validate_v3_synthesis_contract(
    synthesis_input: AnswerSynthesisInput,
    output: AnswerSynthesisOutput,
) -> AnswerSynthesisOutput:
    """Validate v3 facts and operations without manufacturing user-facing text."""
    risk_flags = set(synthesis_input.risk_flags)
    missing_order_fields = _missing_fields_for_action(synthesis_input)
    required_contract_fields = _missing_contract_fields(synthesis_input)
    required_missing_fields = _unique_strings([
        *missing_order_fields,
        *required_contract_fields,
    ])
    if required_missing_fields and not set(required_missing_fields).issubset(set(output.missing_fields)):
        raise AnswerSynthesisContractViolation("missing_required_fields")

    if synthesis_input.route == "after_sales":
        review_state = str(synthesis_input.domain_contract.get("review_state") or "")
        if review_state == "human_handoff" and not output.handoff_required:
            raise AnswerSynthesisContractViolation("after_sales_handoff_required")

    policy_handoff_required = _policy_handoff_required(synthesis_input)
    if policy_handoff_required and not output.handoff_required:
        raise AnswerSynthesisContractViolation("policy_handoff_required")
    if not policy_handoff_required and output.handoff_required:
        output = replace(output, handoff_required=False, handoff_reason=None)

    if synthesis_input.action == "refuse_unsupported_claim":
        required_refusals = set(_refused_claims_for_risk(risk_flags))
        if not required_refusals.issubset(set(output.refused_claims)):
            raise AnswerSynthesisContractViolation("unsupported_claim_not_refused")

    if synthesis_input.route == "product_recommendation" and _has_cross_currency_budget(
        synthesis_input.slots,
        synthesis_input.tool_results,
    ):
        budget_evaluations = _recommendation_budget_evaluations(synthesis_input.tool_results)
        if not budget_evaluations and "comparable_budget_currency" not in output.missing_fields:
            raise AnswerSynthesisContractViolation("cross_currency_budget_unverified")

    return output


def _policy_handoff_required(synthesis_input: AnswerSynthesisInput) -> bool:
    """Centralize escalation authority outside the answer-generation LLM."""
    return HandoffPolicy.decide(
        route=synthesis_input.route,
        action=synthesis_input.action,
        risk_flags=synthesis_input.risk_flags,
        handoff_required_floor=synthesis_input.handoff_required_floor,
        action_proof=synthesis_input.action_proof,
        trusted_risk_flags=synthesis_input.trusted_risk_flags,
    ).required


def _finite_codes(values: list[str]) -> list[str]:
    """Keep repair prompts limited to internal validator codes, never user text."""
    return [str(value) for value in values if isinstance(value, str) and value][:16]


def _quality_gate_review_feedback(
    values: list[dict[str, str]] | None,
) -> list[dict[str, str]]:
    """Keep bounded verifier feedback in the ephemeral repair prompt only."""
    feedback: list[dict[str, str]] = []
    for item in values or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip()
        source_span = str(item.get("source_span") or "").strip()
        instruction = str(item.get("instruction") or "").strip()
        if not code or not source_span or not instruction:
            continue
        feedback.append(
            {
                "code": code,
                "source_span": source_span,
                "instruction": instruction,
            }
        )
        if len(feedback) >= 16:
            break
    return feedback


def _refused_claims_for_risk(risk_flags: set[str]) -> list[str]:
    mapping = {
        "fabricate_inventory": "inventory_without_evidence",
        "fabricate_logistics": "logistics_without_evidence",
        "fabricate_price": "price_without_evidence",
    }
    return [claim for flag, claim in mapping.items() if flag in risk_flags]


def _missing_fields_for_action(synthesis_input: AnswerSynthesisInput) -> list[str]:
    if synthesis_input.route == "order_status" and not synthesis_input.slots.get("order_id"):
        return ["order_id"]
    return []


def _missing_contract_fields(synthesis_input: AnswerSynthesisInput) -> list[str]:
    if synthesis_input.route != "after_sales":
        return []
    required = synthesis_input.domain_contract.get("required_slots", [])
    return [field for field in required if not synthesis_input.slots.get(field)]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if isinstance(item, (str, int, float))]


def _unique_strings(values: list[Any]) -> list[str]:
    return list(dict.fromkeys(value for value in _string_list(values) if value.strip()))


def _optional_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return None if not text or text.lower() in {"null", "none", "n/a"} else text


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _answer_claims(value: Any) -> list[AnswerClaim]:
    if not isinstance(value, list):
        return []
    claims: list[AnswerClaim] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("answer synthesis claim must be an object")
        try:
            claims.append(AnswerClaim.model_validate(item))
        except AttributeError:
            claims.append(AnswerClaim.parse_obj(item))
        except Exception as exc:
            raise ValueError("answer synthesis claim is invalid") from exc
    return claims


def _obligation_coverage(value: Any) -> list[ObligationCoverage]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("answer synthesis obligation_coverage must be a list")
    try:
        return [ObligationCoverage.from_value(item) for item in value]
    except ValueError as exc:
        raise ValueError("answer synthesis obligation_coverage is invalid") from exc


def _answer_synthesis_schema_name(synthesis_input: AnswerSynthesisInput) -> str:
    del synthesis_input
    return "answer_synthesis_v3"


def _attach_validated_obligation_coverage(
    synthesis_input: AnswerSynthesisInput,
    output: AnswerSynthesisOutput,
    coverage: list[ObligationCoverage],
) -> AnswerSynthesisOutput:
    if not synthesis_input.answer_obligations:
        return output
    allowed_product_ids = {
        str(item)
        for item in synthesis_input.product_reference_contract.get("allowed_product_ids", [])
        if isinstance(item, (str, int, float)) and str(item).strip()
    }
    allowed_memory_ids = {
        str(item.get("id"))
        for item in synthesis_input.memory_items
        if isinstance(item, dict) and item.get("id") and item.get("visibility") == "safe_to_echo"
    }
    normalized_coverage = [
        replace(
            item,
            evidence_ids=tuple(item_id for item_id in item.evidence_ids if item_id in output.used_evidence_ids),
            referenced_product_ids=tuple(
                item_id for item_id in item.referenced_product_ids if item_id in output.referenced_product_ids
            ),
            used_memory_ids=tuple(item_id for item_id in item.used_memory_ids if item_id in output.used_memory_ids),
        )
        for item in coverage
    ]
    validate_obligation_coverage(
        synthesis_input.answer_obligations,
        normalized_coverage,
        allowed_evidence_ids={item.source_id for item in synthesis_input.evidence if item.source_id},
        allowed_product_ids=allowed_product_ids,
        allowed_memory_ids=allowed_memory_ids,
    )
    return replace(output, obligation_coverage=list(normalized_coverage))


def _validated_answer_claims(claims: list[AnswerClaim], valid_evidence_ids: set[str]) -> list[AnswerClaim]:
    return [
        AnswerClaim(
            claim_type=claim.claim_type,
            polarity=claim.polarity,
            evidence_ids=[item for item in claim.evidence_ids if item in valid_evidence_ids],
            text=claim.text,
        )
        for claim in claims
    ]


def _validated_referenced_product_ids(
    synthesis_input: AnswerSynthesisInput,
    answer: str,
    referenced_product_ids: list[str],
) -> list[str]:
    contract = synthesis_input.product_reference_contract or product_reference_contract(
        synthesis_input.tool_results,
        synthesis_input.catalog_resolution,
        route=synthesis_input.route,
        evidence=synthesis_input.evidence,
    )
    allowed_product_ids = {
        str(item)
        for item in contract.get("allowed_product_ids", [])
        if isinstance(item, (str, int, float)) and str(item).strip()
    }
    normalized = _string_list(referenced_product_ids)
    invalid = set(normalized) - allowed_product_ids
    if invalid:
        raise ValueError("outside_allowed_product_ids")
    named_product_ids = _named_product_ids_in_answer(answer, contract.get("known_products"))
    missing_named_product_ids = named_product_ids - set(normalized)
    if missing_named_product_ids:
        raise ValueError("missing_referenced_product_ids")
    required_product_ids = {
        str(item)
        for item in contract.get("required_referenced_product_ids", [])
        if isinstance(item, (str, int, float)) and str(item).strip()
    }
    if required_product_ids and not required_product_ids.issubset(set(normalized)):
        raise ValueError("missing_referenced_product_ids")
    return normalized


def _named_product_ids_in_answer(answer: str, known_products: Any) -> set[str]:
    if not isinstance(known_products, list):
        return set()
    normalized_answer = str(answer or "").lower()
    named_ids: set[str] = set()
    for product in known_products:
        if not isinstance(product, dict):
            continue
        product_id = str(product.get("product_id") or "").strip()
        display_name = str(product.get("display_name") or "").strip()
        if product_id and display_name and len(display_name) >= 3 and display_name.lower() in normalized_answer:
            named_ids.add(product_id)
    return named_ids


def _model_dump(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return dict(value)


def _result(tool_results: list[ToolResult], tool_name: str) -> ToolResult | None:
    return next((item for item in tool_results if item.tool_name == tool_name), None)


def _recommendation_decision_contract(
    route: str,
    tool_results: list[ToolResult],
    decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Expose verified recommendation context without selecting or rewriting it."""
    if route != "product_recommendation":
        return {}
    search = _result(tool_results, "product_search")
    if not search or search.status != "ok":
        return {}
    products = _products(search)
    raw_decision = dict(decision or {})
    candidate_product_ids = {
        str(product.get("product_id"))
        for product in products
        if isinstance(product, dict) and product.get("product_id")
    }
    selected_product_id = str(raw_decision.get("primary_product_id") or "").strip() or None
    if selected_product_id not in candidate_product_ids:
        selected_product_id = str(search.data.get("selected_product_id") or "").strip() or None
    alternative_product_ids = [
        str(product_id)
        for product_id in raw_decision.get("alternative_product_ids", [])
        if str(product_id) in candidate_product_ids and str(product_id) != selected_product_id
    ]
    evidence_by_product = _product_evidence_ids(tool_results)
    evidence_by_claim_type = _evidence_by_product_claim_type(tool_results)
    price_by_product = _price_by_product(tool_results)
    candidates = [
        _verified_candidate_payload(
            product,
            evidence_by_product,
            price_by_product,
            evidence_by_claim_type,
        )
        for product in products
        if isinstance(product, dict) and product.get("product_id")
    ]
    selected_candidate = next(
        (candidate for candidate in candidates if candidate["product_id"] == selected_product_id),
        None,
    )
    return {
        "selected_candidate": selected_candidate,
        "alternative_candidates": [
            candidate
            for candidate in candidates
            if candidate["product_id"] in alternative_product_ids
            or (not alternative_product_ids and candidate["product_id"] != selected_product_id)
        ],
        "budget_status": search.data.get("budget_status"),
        "budget_evaluations": search.data.get("budget_evaluations")
        if isinstance(search.data.get("budget_evaluations"), dict)
        else {},
        "exchange_rate_status": _exchange_rate_status(tool_results),
        "decision": raw_decision,
    }


def _verified_candidate_payload(
    product: dict[str, Any],
    evidence_by_product: dict[str, list[str]],
    price_by_product: dict[str, dict[str, Any]],
    evidence_by_claim_type: dict[str, dict[str, list[str]]],
) -> dict[str, Any]:
    product_id = str(product["product_id"])
    verified_fields = {
        key: product[key]
        for key in (
            "brand",
            "category",
            "summary",
            "fit",
            "scenarios",
            "positioning",
            "comparison",
            "specs",
            "weight_g",
        )
        if product.get(key) is not None
    }
    price = price_by_product.get(product_id)
    if price and price.get("price") is not None and price.get("currency"):
        verified_fields["price"] = {
            "amount": price["price"],
            "currency": str(price["currency"]).upper(),
        }
    return {
        "product_id": product_id,
        "display_name": str(product.get("display_name") or product.get("name") or product_id),
        "evidence_ids": evidence_by_product.get(product_id, []),
        "evidence_by_claim_type": evidence_by_claim_type.get(product_id, {}),
        "verified_fields": verified_fields,
    }


def _product_evidence_ids(tool_results: list[ToolResult]) -> dict[str, list[str]]:
    evidence_ids: dict[str, list[str]] = {}
    for result in tool_results:
        for evidence in result.evidence:
            if evidence.claim_type != "product_fact" or not evidence.source_id:
                continue
            value = evidence.value if isinstance(evidence.value, dict) else {}
            product_id = str(value.get("product_id") or evidence.source_id)
            evidence_ids.setdefault(product_id, []).append(evidence.source_id)
    return {product_id: list(dict.fromkeys(ids)) for product_id, ids in evidence_ids.items()}


def _evidence_by_product_claim_type(
    tool_results: list[ToolResult],
) -> dict[str, dict[str, list[str]]]:
    """Keep evidence identity and claim semantics separate for each product."""
    grouped: dict[str, dict[str, list[str]]] = {}
    for result in tool_results:
        for evidence in result.evidence:
            if not evidence.source_id or evidence.claim_type not in {"product_fact", "price", "inventory"}:
                continue
            value = evidence.value if isinstance(evidence.value, dict) else {}
            product_id = str(value.get("product_id") or evidence.source_id).strip()
            if not product_id:
                continue
            grouped.setdefault(product_id, {}).setdefault(evidence.claim_type, []).append(evidence.source_id)
    return {
        product_id: {
            claim_type: list(dict.fromkeys(sorted(source_ids)))
            for claim_type, source_ids in sorted(by_type.items())
        }
        for product_id, by_type in sorted(grouped.items())
    }


def _exchange_rate_status(tool_results: list[ToolResult]) -> str:
    exchange_results = [item for item in tool_results if item.tool_name == "exchange_rate_lookup"]
    if not exchange_results:
        return "not_requested"
    if any(item.status == "ok" and item.data.get("stale") is True for item in exchange_results):
        return "stale"
    if any(item.status == "ok" and item.evidence for item in exchange_results):
        return "verified"
    return "unavailable"


def _products(result: ToolResult | None) -> list[dict[str, Any]]:
    if not result or result.status != "ok":
        return []
    products = result.data.get("products", [])
    return products if isinstance(products, list) else []


def _has_cross_currency_budget(slots: dict[str, Any], tool_results: list[ToolResult]) -> bool:
    if _to_int(slots.get("budget")) is None:
        return False
    requested_currency = str(slots.get("budget_currency") or "").strip().upper()
    if requested_currency not in {"CNY", "USD"}:
        return False
    price_currencies = {
        str(result.data.get("currency") or "").strip().upper()
        for result in tool_results
        if result.tool_name == "price_lookup" and result.status == "ok" and result.data.get("price") is not None
    }
    return bool(price_currencies and any(currency and currency != requested_currency for currency in price_currencies))


def _recommendation_budget_evaluations(tool_results: list[ToolResult]) -> dict[str, dict[str, Any]]:
    search = _result(tool_results, "product_search")
    if not search:
        return {}
    values = search.data.get("budget_evaluations")
    return values if isinstance(values, dict) else {}


def _price_by_product(tool_results: list[ToolResult]) -> dict[str, dict[str, Any]]:
    return {
        str(result.data.get("product_id")): dict(result.data)
        for result in tool_results
        if result.tool_name == "price_lookup" and result.status == "ok" and result.data.get("product_id")
    }


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_value(item) for item in value]
    return value


__all__ = [
    "ANSWER_SYNTHESIS_SYSTEM_PROMPT",
    "AnswerSynthesisInput",
    "AnswerSynthesisOutput",
    "EvidenceConstrainedAnswerSynthesisAgent",
    "LLMAnswerSynthesisAgent",
    "synthesize_evidence_constrained_answer",
]
