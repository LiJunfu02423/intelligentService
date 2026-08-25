from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


HANDOFF_RISK_FLAGS = {
    "promise_refund_approval",
    "promise_after_sales_result",
    "privacy_risk",
}
NON_HANDOFF_RISK_FLAGS = {
    "fabricate_inventory",
    "fabricate_logistics",
    "fabricate_price",
    "out_of_scope",
}
TOOL_ERROR_RISK_FLAGS = {
    "order_user_mismatch": "privacy_risk",
}


@dataclass(frozen=True)
class HandoffDecision:
    required: bool
    reason: str | None = None
    source: str | None = None


class HandoffPolicy:
    """The only policy authority allowed to turn an answer into escalation."""

    @staticmethod
    def decide(
        *,
        route: str,
        action: str,
        risk_flags: list[str] | set[str] | tuple[str, ...],
        model_requested_handoff: bool = False,
        handoff_required_floor: bool = False,
        urgency: str = "normal",
        action_proof: dict[str, Any] | None = None,
        trusted_risk_flags: list[str] | set[str] | tuple[str, ...] = (),
    ) -> HandoffDecision:
        del model_requested_handoff
        risks = set(risk_flags)
        trusted_risks = risks.intersection(trusted_risk_flags).intersection(HANDOFF_RISK_FLAGS)
        proof_risks = HandoffPolicy.proof_risk_flags(action_proof)
        declared_handoff_risks = risks.intersection(HANDOFF_RISK_FLAGS)
        all_handoff_risks_authorized = bool(
            declared_handoff_risks
            and declared_handoff_risks.issubset(proof_risks.union(trusted_risks))
        )
        if handoff_required_floor:
            return HandoffDecision(True, "contract_handoff_floor", "contract")
        if urgency == "critical":
            return HandoffDecision(True, "critical_urgency", "urgency")
        if trusted_risks:
            return HandoffDecision(True, "trusted_tool_risk", "trusted_tool")
        if route == "human_handoff" and all_handoff_risks_authorized and proof_risks:
            return HandoffDecision(True, "human_handoff_route", "route")
        if action == "handoff" and all_handoff_risks_authorized and proof_risks:
            return HandoffDecision(True, "route_action_handoff", "action")
        if declared_handoff_risks and all_handoff_risks_authorized and proof_risks:
            return HandoffDecision(True, "high_risk_policy", "risk")
        return HandoffDecision(False, None, None)

    @staticmethod
    def proof_risk_flags(action_proof: dict[str, Any] | None) -> set[str]:
        if not isinstance(action_proof, dict):
            return set()
        if action_proof.get("verified") is not True:
            return set()
        if action_proof.get("schema_name") != "route_action_verifier_v1":
            return set()
        if action_proof.get("handoff_authorized") is not True:
            return set()
        risk_flags = action_proof.get("risk_flags")
        evidence_count = action_proof.get("risk_evidence_count")
        if not isinstance(risk_flags, list) or not isinstance(evidence_count, int):
            return set()
        proof_risks = set(risk_flags).intersection(HANDOFF_RISK_FLAGS)
        if not proof_risks or evidence_count < len(risk_flags):
            return set()
        return proof_risks

    @staticmethod
    def proof_authorizes_handoff(action_proof: dict[str, Any] | None) -> bool:
        return bool(HandoffPolicy.proof_risk_flags(action_proof))

    @staticmethod
    def risk_flags_from_tool_results(tool_results: Iterable[Any]) -> list[str]:
        """Translate trusted tool denial codes into policy signals."""
        flags: list[str] = []
        for result in tool_results:
            error_code = str(getattr(result, "error_code", "") or "")
            flag = TOOL_ERROR_RISK_FLAGS.get(error_code)
            if flag and flag not in flags:
                flags.append(flag)
        return flags
