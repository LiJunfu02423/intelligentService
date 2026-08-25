from __future__ import annotations

SKILL_LABELS_ZH = {
    "beginner": "初学者",
    "intermediate": "进阶",
    "advanced": "高级",
}


ROUTE_LABELS_ZH = {
    "product_recommendation": "商品推荐",
    "product_qa": "商品咨询",
    "order_status": "订单查询",
    "after_sales": "售后政策",
    "human_handoff": "人工客服",
    "general_chat": "客服助手",
    "out_of_scope": "服务范围",
}


ROUTE_LABELS_EN = {
    "product_recommendation": "Product recommendation",
    "product_qa": "Product consultation",
    "order_status": "Order status",
    "after_sales": "After-sales policy",
    "human_handoff": "Human support",
    "general_chat": "Customer assistant",
    "out_of_scope": "Service scope",
}


def format_route_answer(route: str, answer: str, locale: str = "zh") -> str:
    if locale == "en":
        return f"{ROUTE_LABELS_EN.get(route, route)}: {answer}"
    return f"{ROUTE_LABELS_ZH.get(route, route)}：{answer}"
