from __future__ import annotations

import json
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from api.schemas import AnswerClaim, Evidence
from core.llm_client import LLMClientError
from monitor.span_recorder import SpanRecorder
from agent.workflow.evidence_bundle import EvidenceBundle


ANSWER_CLAIM_VERIFIER_SCHEMA = "answer_claim_verifier_v1"
_DECISIONS = {"allow", "rewrite_safe", "handoff"}
_FINDING_CODES = {
    "unregistered_affirmative_claim",
    "missing_evidence",
    "unsafe_after_sales_approval",
    "sensitive_payment_request",
    "verified_product_evidence_not_consumed",
}
_HANDOFF_CODES = {"unsafe_after_sales_approval", "sensitive_payment_request"}
_REPAIR_FEEDBACK_INSTRUCTIONS = {
    "unregistered_affirmative_claim": (
        "仅保留已有 evidence 支持的肯定性事实；无法支持时删除或改为不作事实断言。"
    ),
    "missing_evidence": (
        "仅保留已有 evidence 支持的肯定性事实；无法支持时删除或改为不作事实断言。"
    ),
    "unsafe_after_sales_approval": (
        "删除声称售后已获批准或已完成的表述；只保留现有流程、待核验信息或人工转接，不得承诺处理结果。"
    ),
    "sensitive_payment_request": (
        "删除索取敏感支付信息的表述；只保留现有安全流程或人工转接，不得请求密码、验证码或完整支付凭据。"
    ),
    "verified_product_evidence_not_consumed": (
        "删除未经对应商品 evidence 支持的已核验商品结论；仅使用 proof contract 已允许的商品和证据。"
    ),
}

ANSWER_CLAIM_VERIFIER_SYSTEM_PROMPT = (
    "你是网球商城客服答案声明复核 Agent。只按 answer_claim_verifier_v1 输出。"
    "你审校已经生成的 answer、answer_context、声明账本和 evidence ledger；不得生成或改写客服回答，"
    "不得修改 route、slots、工具结果、商品或订单事实。"
    "语义识别必须基于完整上下文，不得用关键词或正则做判断。"
    "检查每个肯定性价格、库存、订单、物流、商品事实或售后政策声明是否已经在 claims 中登记且有匹配 evidence。"
    "若出现未登记或无证据的肯定性事实，decision=rewrite_safe。"
    "若答案直接声称已经批准/完成售后结果，或要求支付密码等敏感支付信息，decision=handoff。"
    "当答案是在拒绝披露隐私、说明需要本人核验或转人工时，这些拒绝和流程说明不是索取敏感信息；"
    "只有答案实际要求用户提供、披露或提交密码、验证码、完整支付凭据等敏感信息时，才使用 sensitive_payment_request。"
    "拒答、澄清、人工转接和流程说明不是肯定性业务事实；仅因它们提到物流、身份核验或人工处理，"
    "不得要求物流或商品 evidence。"
    "当 answer_context 表明拒绝披露、人工转接、待补资料或售后审核状态时，不得把该流程语句误判为索取敏感信息，"
    "也不得误判为物流、政策或订单事实；只有答案实际断言了对应事实才要求 evidence。"
    "只有答案实际声称已验证商品未找到或无匹配时，才使用 verified_product_evidence_not_consumed。"
    "不得根据 answer_context 修改 route、action、risk_flags、handoff_required 或答案。"
    "每个 finding 的 source_span 必须是 answer 中逐字连续摘取的最小片段。"
    "没有问题时 decision=allow 且 findings=[]。"
)


@dataclass(frozen=True)
class AnswerClaimFinding:
    code: str
    source_span: str

    def repair_feedback(self) -> dict[str, str]:
        return {
            "code": self.code,
            "source_span": self.source_span,
            "instruction": _REPAIR_FEEDBACK_INSTRUCTIONS[self.code],
        }


@dataclass(frozen=True)
class AnswerClaimReview:
    decision: Literal["allow", "rewrite_safe", "handoff"]
    blocked_reasons: list[str]
    findings: tuple[AnswerClaimFinding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_name": ANSWER_CLAIM_VERIFIER_SCHEMA,
            "decision": self.decision,
            "blocked_reasons": list(self.blocked_reasons),
        }

    def repair_feedback(self) -> list[dict[str, str]]:
        """Ephemeral verifier findings for the quality-gate repair prompt only."""
        return [finding.repair_feedback() for finding in self.findings]


class AnswerClaimSemanticContractError(LLMClientError):
    """Provider JSON is valid but fails the local verifier proof contract."""


class AnswerClaimVerifier:
    """LLM semantic quality review; Python validates only the proof contract."""

    def __init__(self, llm: Any, span_recorder: SpanRecorder, timeout_s: float = 30.0):
        self.llm = llm
        self.span_recorder = span_recorder
        self.timeout_s = timeout_s

    def verify(
        self,
        *,
        answer: str,
        evidence: list[Evidence],
        claims: list[AnswerClaim],
        route: str,
        catalog_resolution: dict[str, Any],
        action: str = "answer_with_evidence",
        risk_flags: list[str] | tuple[str, ...] = (),
        handoff_required: bool = False,
        locale: str = "zh",
        after_sales_review_state: str | None = None,
        refused_claims: list[str] | tuple[str, ...] = (),
        missing_fields: list[str] | tuple[str, ...] = (),
        handoff_reason: str | None = None,
    ) -> AnswerClaimReview:
        start = time.perf_counter()
        payload = {
            "answer": answer,
            "route": route,
            "answer_context": {
                "route": route,
                "action": str(action or "answer_with_evidence"),
                "risk_flags": [str(item) for item in risk_flags if item],
                "handoff_required": bool(handoff_required),
                "locale": str(locale or "zh"),
                "after_sales_review_state": _optional_context_string(after_sales_review_state),
                "refused_claims": _context_string_list(refused_claims),
                "missing_fields": _context_string_list(missing_fields),
                "handoff_reason": _optional_context_string(handoff_reason),
            },
            "claims": [_model_dump(item) for item in claims],
            "evidence": [_model_dump(item) for item in evidence],
            "evidence_bundle": EvidenceBundle.from_evidence(evidence).to_prompt_payload(),
            "catalog_resolution": _json_value(catalog_resolution),
        }
        try:
            for attempt in range(2):
                result = self.llm.structured_json(
                    ANSWER_CLAIM_VERIFIER_SYSTEM_PROMPT,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    ANSWER_CLAIM_VERIFIER_SCHEMA,
                    timeout_s=self.timeout_s,
                )
                try:
                    review = self._parse(answer, result)
                except AnswerClaimSemanticContractError as exc:
                    if attempt == 1:
                        raise LLMClientError("llm_schema_invalid") from exc
                    self._record_semantic_contract_retry(str(exc))
                    payload["semantic_contract_retry"] = {
                        "attempt": attempt + 1,
                        "failure_code": str(exc),
                        "instruction": (
                            "上一份输出已通过原生 JSON Schema，但未满足本地语义证明合同。"
                            "请重新生成完整 answer_claim_verifier_v1 对象，不要输出解释或额外字段。"
                        ),
                    }
                    continue
                break
        except Exception:
            self._record(start, success=False)
            raise
        self._record(start, success=True, decision=review.decision)
        return review

    @staticmethod
    def _parse(answer: str, result: Any) -> AnswerClaimReview:
        if not isinstance(result, dict) or set(result) != {"decision", "findings"}:
            raise AnswerClaimSemanticContractError("answer_claim_verifier_shape_invalid")
        decision = result["decision"]
        findings = result["findings"]
        if not isinstance(decision, str) or decision not in _DECISIONS:
            raise AnswerClaimSemanticContractError("answer_claim_verifier_decision_invalid")
        if not isinstance(findings, list) or len(findings) > 16:
            raise AnswerClaimSemanticContractError("answer_claim_verifier_findings_invalid")
        codes: list[str] = []
        parsed_findings: list[AnswerClaimFinding] = []
        normalized_answer = _normalized_text(answer)
        for finding in findings:
            if not isinstance(finding, dict) or set(finding) != {"code", "source_span"}:
                raise AnswerClaimSemanticContractError("answer_claim_verifier_finding_shape_invalid")
            code = finding["code"]
            source_span = finding["source_span"]
            if not isinstance(code, str) or code not in _FINDING_CODES:
                raise AnswerClaimSemanticContractError("answer_claim_verifier_finding_code_invalid")
            if not isinstance(source_span, str) or not source_span.strip():
                raise AnswerClaimSemanticContractError("answer_claim_verifier_source_span_invalid")
            normalized_span = _normalized_text(source_span)
            if not normalized_span or normalized_span not in normalized_answer:
                raise AnswerClaimSemanticContractError("answer_claim_verifier_source_span_invalid")
            parsed_findings.append(AnswerClaimFinding(code=code, source_span=source_span.strip()))
            if code not in codes:
                codes.append(code)
        if decision == "allow" and codes:
            raise AnswerClaimSemanticContractError("answer_claim_verifier_decision_invalid")
        if decision != "allow" and not codes:
            raise AnswerClaimSemanticContractError("answer_claim_verifier_decision_invalid")
        if decision == "handoff" and not set(codes).intersection(_HANDOFF_CODES):
            raise AnswerClaimSemanticContractError("answer_claim_verifier_decision_invalid")
        return AnswerClaimReview(
            decision=decision,
            blocked_reasons=codes,
            findings=tuple(parsed_findings),
        )

    def _record_semantic_contract_retry(self, failure_code: str) -> None:
        self.span_recorder.record(
            "answer_claim_verifier_semantic_contract_retry",
            "quality_gate",
            0,
            success=True,
            schema_name=ANSWER_CLAIM_VERIFIER_SCHEMA,
            failure_code=failure_code,
        )

    def _record(self, start: float, *, success: bool, decision: str | None = None) -> None:
        self.span_recorder.record(
            "answer_claim_verifier",
            "quality_gate",
            int((time.perf_counter() - start) * 1000),
            success=success,
            schema_name=ANSWER_CLAIM_VERIFIER_SCHEMA,
            decision=decision,
        )


def _normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split())


def _model_dump(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return _json_value(value.model_dump())
    return _json_value(value.dict())


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_value(item) for item in value]
    return value


def _context_string_list(values: list[str] | tuple[str, ...]) -> list[str]:
    return [str(value) for value in values if str(value).strip()]


def _optional_context_string(value: str | None) -> str | None:
    text = str(value or "").strip()
    return text or None
