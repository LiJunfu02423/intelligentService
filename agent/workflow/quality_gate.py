from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from api.schemas import AnswerClaim, Evidence

from agent.workflow.answer_claim_verifier import AnswerClaimReview


_EVIDENCE_BOUND_CLAIM_TYPES = {
    "price",
    "inventory",
    "order_status",
    "logistics",
    "policy",
    "product_fact",
}
_HANDOFF_REASONS = {"unsafe_after_sales_approval", "sensitive_payment_request"}


@dataclass
class QualityGateResult:
    decision: Literal["allow", "rewrite_safe", "handoff"]
    blocked_reasons: list[str]

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    _locale: str = "zh"


class QualityGate:
    """Apply immutable proof and safety contracts to an LLM semantic review.

    The verifier is the only component allowed to interpret answer text. This
    class intentionally consumes typed claims, verifier findings, and evidence
    IDs only; it never derives a business decision from natural-language text.
    """

    def check(
        self,
        answer: str,
        evidence: list[Evidence],
        locale: str = "zh",
        claims: list[AnswerClaim] | None = None,
        route: str = "",
        catalog_resolution: dict[str, Any] | None = None,
        used_evidence_ids: list[str] | None = None,
        review: AnswerClaimReview | None = None,
    ) -> QualityGateResult:
        del answer, route, catalog_resolution, used_evidence_ids
        normalized_claims = list(claims or [])
        reasons = list(review.blocked_reasons) if review else []

        for claim in normalized_claims:
            if claim.polarity != "affirm":
                continue
            if claim.claim_type in _EVIDENCE_BOUND_CLAIM_TYPES and not _has_matching_evidence(claim, evidence):
                reasons.append(f"missing_{claim.claim_type}_evidence")

        reasons = _dedupe(reasons)
        if _HANDOFF_REASONS.intersection(reasons) or (review and review.decision == "handoff"):
            return QualityGateResult("handoff", reasons, locale)
        if reasons or (review and review.decision == "rewrite_safe"):
            return QualityGateResult("rewrite_safe", reasons, locale)
        return QualityGateResult("allow", [], locale)


def _has_matching_evidence(claim: AnswerClaim, evidence: list[Evidence]) -> bool:
    if not claim.evidence_ids:
        return False
    return any(
        item.source_id in claim.evidence_ids and item.claim_type == claim.claim_type
        for item in evidence
    )


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
