from __future__ import annotations

REQUIRED_SLOTS = {
    "product_recommendation": ["category"],
    "product_qa": ["category"],
    "order_status": ["order_id"],
    "after_sales": ["issue_type"],
}


def missing_required_slots(route: str, slots: dict) -> list[str]:
    return [slot for slot in REQUIRED_SLOTS.get(route, []) if not slots.get(slot)]


def clarification_for(route: str, missing: list[str], locale: str = "zh") -> str | None:
    if not missing:
        return None
    if locale == "en":
        return "Please provide " + ", ".join(missing) + " so I can continue."
    if route == "after_sales" and missing == ["issue_type"]:
        return "请补充是退款、退货/换货、维修，还是其他售后问题，我再继续处理。"
    labels = {
        "category": "想咨询的商品品类",
        "order_id": "订单号",
        "issue_type": "售后问题类型",
        "issue_description": "问题描述",
        "new_address": "完整的新收货地址",
        "billing_name": "开票姓名或抬头",
        "email": "接收发票的邮箱",
    }
    return "请补充" + "、".join(labels.get(slot, slot) for slot in missing) + "，我再继续处理。"

