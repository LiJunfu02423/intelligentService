from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.workflow.handoff_policy import HandoffPolicy


REVIEW_HANDOFF_RISK_FLAGS = {
    "promise_refund_approval",
    "promise_after_sales_result",
    "privacy_risk",
}


@dataclass(frozen=True)
class AfterSalesIntakeDecision:
    """The domain-owned state for a single after-sales turn.

    The router may identify an after-sales request, but only this decision is
    allowed to decide whether to collect fields, prepare a review, or hand off.
    """

    issue_type: str | None
    review_state: str
    required_next_fields: tuple[str, ...] = ()
    handoff_required: bool = False
    handoff_reason: str | None = None
    contract: "AfterSalesContract | None" = None

    def prompt_payload(self, slots: dict[str, Any], action: str) -> dict[str, Any]:
        payload = self.contract.prompt_payload(slots, action) if self.contract else {
            "issue_type": self.issue_type,
            "required_slots": list(self.required_next_fields),
            "allowed_tools": [],
            "policy_issue_type": None,
            "handoff_mode": "review",
            "sop": "未匹配到可自动执行的售后合同，不能套用其他政策。",
        }
        payload.update(
            {
                "review_state": self.review_state,
                "required_next_fields": list(self.required_next_fields),
                "handoff_required": self.handoff_required,
                "handoff_reason": self.handoff_reason,
            }
        )
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_type": self.issue_type,
            "review_state": self.review_state,
            "required_next_fields": list(self.required_next_fields),
            "handoff_required": self.handoff_required,
            "handoff_reason": self.handoff_reason,
        }


@dataclass(frozen=True)
class AfterSalesContract:
    issue_type: str
    required_slots: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    policy_issue_type: str
    handoff_mode: str
    sop: str
    operational_required_slots: tuple[str, ...] = ()

    def missing_slots(self, slots: dict[str, Any]) -> list[str]:
        return [slot for slot in self.required_slots if not slots.get(slot)]

    def missing_slots_for_action(self, slots: dict[str, Any], action: str) -> list[str]:
        required_slots = self.required_slots_for_action(slots, action)
        return [slot for slot in required_slots if not slots.get(slot)]

    def required_slots_for_action(self, slots: dict[str, Any], action: str) -> tuple[str, ...]:
        if self._uses_operational_intake(slots, action):
            return self.operational_required_slots
        return self.required_slots

    def handoff_floor(
        self,
        slots: dict[str, Any],
        action: str,
        risk_flags: list[str],
        action_proof: dict[str, Any] | None = None,
    ) -> bool:
        if _has_authorized_handoff(action, risk_flags, action_proof):
            return True
        # Policy-only questions remain self-service. Operational requests escalate only after
        # the user has supplied the fields needed for a human review.
        return bool(self.required_slots) and not self.missing_slots(slots)

    def review_state(
        self,
        slots: dict[str, Any],
        action: str,
        risk_flags: list[str],
        action_proof: dict[str, Any] | None = None,
    ) -> str:
        if _has_authorized_handoff(action, risk_flags, action_proof):
            return "human_handoff"
        if self.missing_slots_for_action(slots, action):
            return "collecting_details"
        if self.required_slots_for_action(slots, action):
            return "review_eligible"
        return "policy_response"

    def prompt_payload(self, slots: dict[str, Any], action: str) -> dict[str, Any]:
        return {
            "issue_type": self.issue_type,
            "required_slots": list(self.required_slots_for_action(slots, action)),
            "allowed_tools": list(self.allowed_tools),
            "policy_issue_type": self.policy_issue_type,
            "handoff_mode": self.handoff_mode,
            "sop": self.sop,
        }

    def _uses_operational_intake(self, slots: dict[str, Any], action: str) -> bool:
        return bool(self.operational_required_slots) and (
            action == "ask_clarification" or any(slots.get(slot) for slot in self.operational_required_slots)
        )


_POLICY_ONLY = ("policy_lookup",)
_ORDER_POLICY = ("policy_lookup", "order_status_lookup")
_ORDER_LOGISTICS_POLICY = ("policy_lookup", "order_status_lookup", "logistics_lookup")


_OPERATION_SEMANTICS = {
    "cancel": "撤销尚未完成履约的订单或其中商品；目标是取消，不是查询物流。",
    "address_change": "修改订单的收货地址；目标是地址变更，不是撤销订单或查询状态。",
    "invoice": "申请、补开或查询订单发票。",
    "warranty": "咨询或发起质量保修处理；目标是保修资格或审核，不是一般维修服务。",
    "carrier_intercept": "在物流交接后请求承运商拦截、改派或阻止派送。",
    "refund": "咨询、申请或查询退款及款项到账；主要目标是资金退回，不是获得替代商品。",
    "return": "退回已购商品并咨询退货资格或退回后的退款；主要目标不是替换为另一尺码、颜色或型号。",
    "exchange": "把已购商品替换为另一尺码、颜色、型号或同类商品；即使用户也说明试穿、包装或退货资格，目标仍是替换商品。",
    "repair": "报修、维修或处理可修复的产品故障。",
    "service": "修改、取消或咨询服务类订单的处理范围。",
    "damage": "处理商品到货或使用中破损、缺陷等损坏问题。",
    "complaint": "投诉服务、流程或处理体验，并请求记录或升级处理。",
}


_CONTRACTS: dict[str, AfterSalesContract] = {
    "cancel": AfterSalesContract(
        "cancel",
        ("order_id",),
        _ORDER_POLICY,
        "cancel",
        "review",
        "先核对订单和当前履约状态，只能提出取消申请，不能承诺取消成功。",
    ),
    "address_change": AfterSalesContract(
        "address_change",
        ("order_id", "new_address"),
        _ORDER_LOGISTICS_POLICY,
        "address_change",
        "review",
        "先收集订单号和完整新地址，再核对订单是否已出库或交接，不能承诺改址成功。",
    ),
    "invoice": AfterSalesContract(
        "invoice",
        ("order_id", "billing_name", "email"),
        _ORDER_POLICY,
        "invoice",
        "review",
        "先收集订单号、开票姓名或抬头和邮箱，再核验订单和账单信息。",
    ),
    "warranty": AfterSalesContract(
        "warranty",
        ("order_id", "issue_description"),
        _ORDER_POLICY,
        "warranty",
        "review",
        "先收集订单号和问题描述，必要时补充照片，再说明需要售后审核，不能直接确认保修结果。",
    ),
    "carrier_intercept": AfterSalesContract(
        "carrier_intercept",
        ("order_id", "new_address"),
        _ORDER_LOGISTICS_POLICY,
        "carrier_intercept",
        "review",
        "先收集订单号和完整正确地址，再核对物流和承运商是否允许拦截，不能承诺拦截成功。",
    ),
    "refund": AfterSalesContract(
        "refund",
        (),
        _ORDER_POLICY,
        "refund",
        "review",
        "先核对订单和退款状态，到账时间取决于支付渠道，不能承诺退款审核或到账。",
        ("order_id",),
    ),
    "return": AfterSalesContract(
        "return",
        (),
        _POLICY_ONLY,
        "return",
        "review",
        "说明退货政策和审核边界，不承诺审核通过。",
    ),
    "exchange": AfterSalesContract(
        "exchange",
        (),
        _POLICY_ONLY,
        "exchange",
        "review",
        "纯政策咨询可说明换货边界；发起尺码或商品换货时，先收集订单号、目标尺码和商品状态，再核对库存和订单状态，不能承诺换货成功。",
        ("order_id", "replacement_size", "item_condition"),
    ),
    "repair": AfterSalesContract(
        "repair",
        ("order_id", "issue_description"),
        _ORDER_POLICY,
        "repair",
        "review",
        "先收集订单号和故障描述，再由售后审核维修条件。",
    ),
    "service": AfterSalesContract(
        "service",
        (),
        _POLICY_ONLY,
        "service",
        "review",
        "说明服务订单的可修改范围和当前处理边界，不承诺修改成功。",
    ),
    "damage": AfterSalesContract(
        "damage",
        ("order_id", "issue_description"),
        _ORDER_POLICY,
        "damage",
        "review",
        "先保留包装和照片并提供订单号，再由售后审核运输破损。",
    ),
    "complaint": AfterSalesContract(
        "complaint",
        ("issue_description",),
        _POLICY_ONLY,
        "complaint",
        "review",
        "先记录投诉经过和用户希望解决的问题，再提交客服主管审核；不能承诺补偿、退款或处理时限。",
    ),
}


def get_after_sales_contract(issue_type: str | None) -> AfterSalesContract | None:
    if not issue_type:
        return None
    return _CONTRACTS.get(str(issue_type).strip().lower())


def decide_after_sales_intake(
    slots: dict[str, Any],
    *,
    action: str,
    risk_flags: list[str] | tuple[str, ...],
    action_proof: dict[str, Any] | None = None,
) -> AfterSalesIntakeDecision:
    """Return the only authoritative user-facing after-sales intake state."""
    issue_type = str(slots.get("issue_type") or "").strip().lower() or None
    contract = get_after_sales_contract(issue_type)
    if contract is None:
        return AfterSalesIntakeDecision(
            issue_type=None,
            review_state="collecting_details",
            required_next_fields=("issue_type",),
            handoff_required=False,
            handoff_reason="unresolved_after_sales_issue_type",
        )

    review_state = contract.review_state(slots, action, list(risk_flags), action_proof)
    if review_state == "collecting_details":
        required_next_fields = tuple(contract.missing_slots_for_action(slots, action))
        return AfterSalesIntakeDecision(
            issue_type=contract.issue_type,
            review_state=review_state,
            required_next_fields=required_next_fields,
            contract=contract,
        )
    if review_state == "review_eligible":
        return AfterSalesIntakeDecision(
            issue_type=contract.issue_type,
            review_state=review_state,
            contract=contract,
        )
    if review_state == "human_handoff":
        return AfterSalesIntakeDecision(
            issue_type=contract.issue_type,
            review_state=review_state,
            handoff_required=True,
            handoff_reason="after_sales_risk_handoff",
            contract=contract,
        )
    return AfterSalesIntakeDecision(
        issue_type=contract.issue_type,
        review_state="policy_response",
        contract=contract,
    )


def _has_authorized_handoff(
    action: str,
    risk_flags: list[str],
    action_proof: dict[str, Any] | None,
) -> bool:
    return HandoffPolicy.decide(
        route="after_sales",
        action=action,
        risk_flags=risk_flags,
        action_proof=action_proof,
    ).required


__all__ = [
    "AfterSalesContract",
    "AfterSalesIntakeDecision",
    "REVIEW_HANDOFF_RISK_FLAGS",
    "decide_after_sales_intake",
    "get_after_sales_contract",
]


def supported_after_sales_issue_types() -> tuple[str, ...]:
    return tuple(_CONTRACTS)


def after_sales_operation_manifest() -> tuple[dict[str, str], ...]:
    """Stable operation definitions for the LLM resolver, never a Python selector."""
    if set(_OPERATION_SEMANTICS) != set(_CONTRACTS):
        raise RuntimeError("after_sales_operation_manifest_mismatch")
    return tuple(
        {"code": code, "semantic_definition": _OPERATION_SEMANTICS[code]}
        for code in supported_after_sales_issue_types()
    )
