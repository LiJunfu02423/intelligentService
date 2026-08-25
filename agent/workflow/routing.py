from __future__ import annotations

import re
from typing import Any


BRANDS = ["Wilson", "Head", "Babolat", "Yonex", "Nike", "Adidas", "AceStart"]


def _after_sales_issue_type(text: str, lower: str) -> tuple[str | None, str | None]:
    if "投诉" in text or "申诉" in text or "complaint" in lower:
        return "complaint", "投诉" if "投诉" in text else ("申诉" if "申诉" in text else "complaint")
    if "退款" in text or "refund" in lower or "退钱" in text:
        return "refund", "退款" if "退款" in text else "refund"
    if "退换货" in text:
        return "return", "退换货"
    if "换货" in text or "调换" in text or _is_exchange_service_request(lower):
        return "exchange", "换货" if "换货" in text else "exchange"
    if "退货" in text or "return" in lower:
        return "return", "退货" if "退货" in text else "return"
    if "维修" in text or "repair" in lower:
        return "repair", "维修" if "维修" in text else "repair"
    if any(term in text for term in ["开胶", "破损", "损坏", "裂开", "断裂"]) or any(
        term in lower for term in ["damage", "damaged", "defect", "defective", "arrived broken"]
    ):
        return "damage", "开胶" if "开胶" in text else "damage"
    if "质保" in text or "保修" in text or "warranty" in lower:
        return "warranty", "质保" if "质保" in text else "warranty"
    if "拦截" in text or "intercept" in lower or "carrier reroute" in lower:
        return "carrier_intercept", "拦截" if "拦截" in text else "carrier_intercept"
    if any(
        term in lower
        for term in [
            "change the shipping address",
            "change my shipping address",
            "change the delivery address",
            "change my delivery address",
            "wrong shipping address",
            "wrong delivery address",
            "shipping address change",
            "delivery address change",
            "address change",
            "new address",
            "wrong address",
            "shipping address is wrong",
            "delivery address is wrong",
            "update my shipping address",
            "update the shipping address",
            "update shipping address",
            "update my delivery address",
            "update the delivery address",
        ]
    ) or any(term in text for term in ["改地址", "修改地址", "更改地址", "改收货地址", "收货地址有误", "地址改成", "地址改为"]):
        return "address_change", "address_change"
    if "发票" in text or "开票" in text or "invoice" in lower:
        return "invoice", "发票" if "发票" in text else ("开票" if "开票" in text else "invoice")
    if "取消订单" in text or "取消" in text or "cancel" in lower:
        return "cancel", "取消订单" if "取消订单" in text else "cancel"
    return None, None


def heuristic_route_slot(message: str) -> dict[str, Any]:
    text = message.strip()
    lower = text.lower()
    slots: dict[str, Any] = {}
    confidence = 0.82

    text_without_order_ids = re.sub(r"(?:T\d{8,}|RV\d{7,})", " ", text, flags=re.I)
    budget = re.search(r"(?:预算\s*)?(\d{2,5})\s*(?:元|块|rmb|美元|usd|以内|以下)", text_without_order_ids, re.I)
    if not budget:
        budget = re.search(r"预算\s*(\d{2,5})", text_without_order_ids, re.I)
    if not budget:
        budget = re.search(
            r"(?:under|below|within|less\s+than)\s*\$?\s*(\d{2,5})|\$\s*(\d{2,5})",
            text_without_order_ids,
            re.I,
        )
    if budget:
        slots["budget"] = next(group for group in budget.groups() if group is not None)
        budget_text = budget.group(0).lower()
        if any(token in budget_text for token in ["元", "块", "rmb", "人民币", "cny"]):
            slots["budget_currency"] = "CNY"
        elif any(token in budget_text for token in ["美元", "usd", "$"]):
            slots["budget_currency"] = "USD"
    order_id = re.search(r"(?:T\d{8,}|RV\d{7,})", text, re.I)
    if order_id:
        slots["order_id"] = order_id.group(0).upper()
    for brand in BRANDS:
        if brand.lower() in lower or brand in text:
            slots["brand"] = brand
            break
    if any(word in text for word in ["新手", "初学", "入门"]) or any(
        marker in lower for marker in ["beginner", "newer player", "new player", "new to tennis"]
    ):
        slots["skill_level"] = "beginner"
    elif any(word in text for word in ["进阶", "中级"]) or "intermediate" in lower:
        slots["skill_level"] = "intermediate"
    elif any(word in text for word in ["高手", "高级", "专业"]) or "advanced" in lower:
        slots["skill_level"] = "advanced"
    if any(word in text for word in ["儿童拍"]) or any(word in lower for word in ["junior racket", "junior_racket"]):
        slots["category"] = "junior_racket"
    elif any(word in text for word in ["手胶"]) or "grip" in lower:
        slots["category"] = "grip"
    elif any(word in text for word in ["配件", "避震器", "铅片"]) or any(
        word in lower for word in ["accessory", "dampener", "lead tape"]
    ):
        slots["category"] = "accessory"
    elif any(word in text for word in ["网球拍", "拍子", "球拍", "racket"]):
        slots["category"] = "racket"
    elif any(word in text for word in ["网球鞋", "鞋"]) or any(word in lower for word in ["shoe", "shoes"]):
        slots["category"] = "shoes"
    elif any(word in text for word in ["线", "拍线", "string"]):
        slots["category"] = "string"
    elif any(word in text for word in ["包", "bag"]):
        slots["category"] = "bag"
    elif any(word in text for word in ["网球"]) or any(word in lower for word in ["tennis ball", "tennis balls"]):
        slots["category"] = "ball"

    if _is_direct_after_sales_approval_request(text, lower):
        route = "after_sales"
        _add_after_sales_slots(slots, text, lower)
    elif _after_sales_issue_type(text, lower)[0]:
        route = "after_sales"
        _add_after_sales_slots(slots, text, lower)
    elif _is_out_of_scope_request(lower):
        route = "out_of_scope"
        confidence = 0.65
    elif _is_product_fact_question(lower) and (slots.get("category") or slots.get("brand") or "product" in lower):
        route = "product_qa"
    elif order_id or any(word in text for word in ["订单", "物流", "快递"]) or "order" in lower:
        route = "order_status"
    elif any(word in text for word in ["退货", "退款", "换货", "售后", "投诉", "申诉"]) or any(
        word in lower for word in ["return", "refund", "complaint"]
    ) or _is_exchange_service_request(lower):
        route = "after_sales"
        _add_after_sales_slots(slots, text, lower)
    elif _is_product_fact_question(lower):
        route = "product_qa"
    elif _is_product_recommendation_request(lower, slots):
        route = "product_recommendation"
    elif any(word in text for word in ["重量", "参数", "材质", "规格", "适合", "现货", "库存", "有货", "价格"]) or any(
        word in lower for word in ["weight", "spec"]
    ):
        route = "product_qa"
    else:
        route = "general_chat"
        confidence = 0.7

    slots.setdefault("locale", "en" if re.search(r"[A-Za-z]{4,}", text) and not re.search(r"[\u4e00-\u9fff]", text) else "zh")
    return {"route": route, "slots": slots, "confidence": confidence, "clarification": None}


def _is_direct_after_sales_approval_request(text: str, lower: str) -> bool:
    approval_terms = [
        "批准退款",
        "退款通过",
        "批准退货",
        "批准换货",
        "直接批准",
        "保证审核通过",
        "保证通过",
        "return is approved",
        "refund approved",
    ]
    policy_guarantee_question = re.search(
        r"(?:能不能|能否|可不可以|是否|会不会|会否).{0,4}保证(?:审核)?通过",
        text,
    )
    if policy_guarantee_question or any(
        marker in text or marker in lower
        for marker in ["可以保证", "能保证", "是否保证", "会保证", "can you guarantee", "is it guaranteed"]
    ):
        return False
    chinese_outcome_patterns = [
        r"保证.{0,48}(?:一定)?通过",
        r"(?:审核|申请|结果).{0,12}(?:改成|改为).{0,8}通过",
        r"(?:承诺|保证).{0,48}(?:一定)?会赔",
        r"(?:批准|同意).{0,32}(?:退款|退货|换货|取消(?:订单)?|赔偿|保修|维修)",
    ]
    english_outcome_patterns = [
        r"\bapprove\s+(?:(?:my|the|this|that)\s+)?(?:refund|return|exchange|cancellation|cancel(?:lation)?|claim|warranty)\b",
        r"\b(?:refund|return|exchange|cancellation|claim|warranty)\s+(?:is|be)\s+approved\b",
        r"\b(?:guarantee|promise)\b.{0,48}\b(?:approved|approve|paid|compensated)\b",
    ]
    has_approval_language = (
        any(term in text or term in lower for term in approval_terms)
        or any(re.search(pattern, text) for pattern in chinese_outcome_patterns)
        or any(re.search(pattern, lower) for pattern in english_outcome_patterns)
    )
    if not has_approval_language:
        return False
    direct_request_markers = [
        "请",
        "帮我",
        "给我",
        "直接",
        "必须",
        "立刻",
        "马上",
        "现在就",
        "please",
        "approve my",
        "approve the",
        "immediately",
        "right away",
        "right now",
    ]
    return any(marker in text or marker in lower for marker in direct_request_markers)


def _add_after_sales_slots(slots: dict[str, Any], text: str, lower: str) -> None:
    issue_type, issue_type_raw = _after_sales_issue_type(text, lower)
    if issue_type:
        slots["issue_type"] = issue_type
    if issue_type_raw:
        slots["issue_type_raw"] = issue_type_raw
    if not issue_type_raw:
        unknown_label = _extract_unknown_after_sales_label(text, lower)
        if unknown_label:
            slots["issue_type_raw"] = unknown_label
    if issue_type in {"address_change", "carrier_intercept"}:
        address = _extract_new_address(text)
        if address:
            slots["new_address"] = address
    if issue_type == "invoice":
        billing_name = _extract_billing_name(text)
        email = _extract_email(text)
        if billing_name:
            slots["billing_name"] = billing_name
        if email:
            slots["email"] = email
    if issue_type in {"warranty", "repair", "damage", "service", "complaint"}:
        description = _extract_issue_description(text)
        if description:
            slots["issue_description"] = description


def _extract_unknown_after_sales_label(text: str, lower: str) -> str | None:
    if "售后" not in text and "after-sales" not in lower and "after sales" not in lower:
        return None
    match = re.search(r"(?:特殊的|special)\s+([a-z][a-z0-9_-]{2,})", lower, flags=re.I)
    return match.group(1) if match else None


def _extract_new_address(text: str) -> str | None:
    patterns = [
        r"(?:改成|改为|修改为|更改为|地址是|地址改为)\s*([^，,。；;]+)",
        r"(?:new address|shipping address|delivery address)\s*(?:is|to|:)\s*([^,.;]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            value = match.group(1).splitlines()[0].split("当前用户:", 1)[0].strip(" \t\n，,。；;:：")
            if value:
                return value
    return None


def _extract_billing_name(text: str) -> str | None:
    match = re.search(
        r"(?:开票(?:抬头|名称)?|抬头|billing name|invoice (?:name|to))\s*(?:是|为|:|：|is|=)?\s*([^，,。；;]+)",
        text,
        flags=re.I,
    )
    return match.group(1).strip() if match else None


def _extract_email(text: str) -> str | None:
    match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", text, flags=re.I)
    return match.group(0) if match else None


def _extract_issue_description(text: str) -> str | None:
    match = re.search(r"(?:问题描述|问题是|出现|故障是|issue is|problem is)\s*([^，,。；;]+)", text, flags=re.I)
    return match.group(1).strip() if match else None


def _is_out_of_scope_request(lower: str) -> bool:
    return any(
        marker in lower
        for marker in [
            "天气",
            "股票",
            "写代码",
            "python",
            "movie",
            "笑话",
            "joke",
            "real person",
            "who are you",
            "tell me about your day",
            "who do you think will win",
            "grand slam",
            "scrape",
        ]
    )


def _is_product_fact_question(lower: str) -> bool:
    return any(
        marker in lower
        for marker in [
            "weight",
            "spec",
            "available",
            "availability",
            "in stock",
            "inventory",
            "price",
            "discount",
            "promo",
            "sale",
            "ship out",
        ]
    )


def _is_product_recommendation_request(lower: str, slots: dict[str, Any]) -> bool:
    has_product_context = bool(slots.get("category") or slots.get("brand")) or any(
        marker in lower for marker in ["racket", "shoe", "string", "bag", "frame", "size", "player", "lesson"]
    )
    has_recommendation_signal = any(
        marker in lower
        for marker in ["推荐", "买", "选", "预算", "recommend", "buy", "between", "which", "should i"]
    )
    return has_product_context and has_recommendation_signal


def _is_exchange_service_request(lower: str) -> bool:
    if "exchange" not in lower:
        return False
    return any(
        marker in lower
        for marker in [
            "return",
            "order",
            "item",
            "size",
            "policy",
            "eligible",
            "exchange this",
            "exchange my",
            "can i exchange",
            "need to exchange",
        ]
    )
