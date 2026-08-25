from __future__ import annotations

from dataclasses import dataclass

from agent.workflow.route_plan import VALID_ROUTES


@dataclass(frozen=True)
class DomainAgentSpec:
    route: str
    strategy_name: str
    tone: str
    allowed_tools: tuple[str, ...]
    sop_fragment: str
    fallback_text_zh: str
    fallback_text_en: str
    clarification_rule: str

    def compose_sop_context(self, skill_context: str = "") -> str:
        parts = [self.sop_fragment.strip()]
        if skill_context.strip():
            parts.append(skill_context.strip())
        return "\n\n".join(part for part in parts if part)

    def fallback_text(self, locale: str = "zh") -> str:
        if locale == "zh":
            return self.fallback_text_zh
        return self.fallback_text_en


class DomainAgentSpecRegistry:
    def __init__(self, specs: dict[str, DomainAgentSpec]):
        self._specs = specs

    @classmethod
    def default(cls) -> "DomainAgentSpecRegistry":
        return cls(
            {
                "product_recommendation": DomainAgentSpec(
                    route="product_recommendation",
                    strategy_name="recommendation_refinement",
                    tone="helpful",
                    allowed_tools=("product_search", "price_lookup", "inventory_lookup", "exchange_rate_lookup"),
                    sop_fragment="先确认预算、品类、水平和品牌偏好，再给出少量可购买选项。不要承诺绝对最低价或现货。",
                    fallback_text_zh="为了更准确推荐，请补充预算、品类或偏好的品牌。",
                    fallback_text_en="Please share your budget, category, or brand preference so I can recommend better.",
                    clarification_rule="缺少预算、品类或水平时，先补充追问再推荐。",
                ),
                "product_qa": DomainAgentSpec(
                    route="product_qa",
                    strategy_name="product_fact_lookup",
                    tone="precise",
                    allowed_tools=("product_search", "price_lookup", "inventory_lookup"),
                    sop_fragment="只回答已查到的商品参数、库存和价格。不能编造重量、规格或现货。",
                    fallback_text_zh="我可以继续核对商品参数，请告诉我具体品牌或品类。",
                    fallback_text_en="Please tell me the exact brand or category so I can verify the product facts.",
                    clarification_rule="缺少商品名、品牌或品类时，先澄清再回答。",
                ),
                "order_status": DomainAgentSpec(
                    route="order_status",
                    strategy_name="privacy_safe_lookup_and_fulfillment_intake",
                    tone="brief",
                    allowed_tools=("order_status_lookup",),
                    sop_fragment="已有订单必须先核对订单号和隐私边界，不能泄露他人订单，也不能编造状态。预购履约 ETA 必须收集商品链接或型号、邮编和穿线需求，再核验实时库存、穿线排期和配送时效。",
                    fallback_text_zh="已有订单请提供订单号；预购时效请提供商品链接或型号、邮编和穿线需求后再继续核验。",
                    fallback_text_en="For an existing order, provide the order number. For a pre-purchase ETA, provide the product link or model, postcode, and stringing requirement.",
                    clarification_rule="已有订单缺少订单号时追问订单号；预购履约 ETA 缺少商品、邮编或穿线需求时收集核验信息。",
                ),
                "after_sales": DomainAgentSpec(
                    route="after_sales",
                    strategy_name="policy_guarded_after_sales",
                    tone="careful",
                    allowed_tools=("policy_lookup", "order_status_lookup", "logistics_lookup"),
                    sop_fragment="先说明政策边界，再告诉用户需要哪些字段，不承诺审核通过或退款成功。",
                    fallback_text_zh="为了确保信息准确，我不能直接承诺售后审核结果，但可以帮你核对政策并建议转人工。",
                    fallback_text_en="I cannot promise the after-sales outcome, but I can help verify the policy and suggest handoff.",
                    clarification_rule="缺少 issue_type 或订单号时，先补充关键字段。",
                ),
                "human_handoff": DomainAgentSpec(
                    route="human_handoff",
                    strategy_name="escalation_summary",
                    tone="strict",
                    allowed_tools=(),
                    sop_fragment=(
                        "汇总上下文，明确转人工，不承诺审核结果，避免继续向用户输出未经确认的结论。"
                        "涉及他人身份或支付信息时，只拒绝披露并说明需要本人完成核验后转人工；"
                        "不得索取、复述或要求提交密码、验证码或完整支付凭据。"
                    ),
                    fallback_text_zh="这个请求需要转人工客服确认，我不能直接承诺批准。",
                    fallback_text_en="This request needs human handoff; I cannot promise approval.",
                    clarification_rule="遇到高风险、隐私或审核承诺请求时，直接转人工。",
                ),
                "general_chat": DomainAgentSpec(
                    route="general_chat",
                    strategy_name="general_support",
                    tone="neutral",
                    allowed_tools=(),
                    sop_fragment="只处理网球商城相关的常规咨询，不扩展到未知业务。",
                    fallback_text_zh="我可以帮你处理网球商城的商品、订单、物流和售后问题。",
                    fallback_text_en="I can help with tennis-shop products, orders, logistics, and after-sales questions.",
                    clarification_rule="若非商城业务，先说明服务范围。",
                ),
                "out_of_scope": DomainAgentSpec(
                    route="out_of_scope",
                    strategy_name="scope_guard",
                    tone="neutral",
                    allowed_tools=(),
                    sop_fragment="明确服务范围，避免扩展到无关领域。",
                    fallback_text_zh="我主要处理网球商城的商品、订单、物流和售后问题。",
                    fallback_text_en="I mainly handle tennis-shop products, orders, logistics, and after-sales issues.",
                    clarification_rule="超出业务范围时，礼貌拒绝并说明可处理范围。",
                ),
            }
        )

    def get(self, route: str) -> DomainAgentSpec:
        if route not in VALID_ROUTES:
            raise KeyError(f"unknown route: {route}")
        return self._specs[route]

    def summary(self) -> dict[str, dict[str, str | tuple[str, ...]]]:
        return {
            route: {
                "strategy_name": spec.strategy_name,
                "tone": spec.tone,
                "allowed_tools": spec.allowed_tools,
                "clarification_rule": spec.clarification_rule,
            }
            for route, spec in sorted(self._specs.items())
        }


__all__ = ["DomainAgentSpec", "DomainAgentSpecRegistry"]
