from __future__ import annotations

import json
import re
import time
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable
from agent.workflow.route_exemplars import RouteExemplarIndex
from agent.workflow.route_action_verifier import RouteActionVerifier
from agent.workflow.after_sales_semantic_resolver import AfterSalesSemanticResolver
from agent.workflow.route_fusion import fuse_route_signals
from agent.workflow.route_slot_verifier import RouteSlotVerifier
from agent.workflow.semantic_route_arbiter import SemanticRouteArbiter
from memory.memory_manager import MemoryContext
from monitor.span_recorder import SpanRecorder

from agent.workflow.route_plan import RoutePlan, normalize_execution_routes
from agent.workflow.routing import _is_direct_after_sales_approval_request, _is_exchange_service_request, heuristic_route_slot
from agent.workflow.slot_normalizer import normalize_route_plan_slots


ROUTE_PRIORITY = [
    "human_handoff",
    "order_status",
    "after_sales",
    "product_recommendation",
    "product_qa",
    "general_chat",
    "out_of_scope",
]

ROUTE_PLANNER_SYSTEM_PROMPT = (
    "你是网球商城客服系统的路由规划器。"
    "请只根据用户输入选择业务 route，并按 route_plan_v2 工具 schema 输出结构化结果。"
    "必须分离 route/action/risk_flags：route 表示真实业务域，action 表示处置动作，risk_flags 表示风险原因。"
    "candidate_routes 只是候选和诊断信息，不代表需要执行。必须单独填写 intent_units、execution_routes："
    "只有能对应到用户独立语句或独立分句的 intent_unit 才能 execution_required=true；"
    "没有独立 source_span 的泛化候选（例如 general_chat、out_of_scope）不得执行。"
    "mixed_intent 必须由 execution_routes 中存在两个独立业务意图决定，不能因为候选路由数量大于一而设为 true。"
    "不要承诺价格、库存、订单状态、物流或售后审核结果。"
    "不要把“用户要求你编造商品、订单、物流、库存、价格结论”直接路由到 human_handoff。"
    "这类请求要先识别真实业务域，再用 action/risk_flags 表达风险处理方式。"
    "退款批准或售后审核承诺仍保持 after_sales 业务域，并用 action=handoff 和 risk_flags 表达；"
    "隐私越权或 critical 紧急情况才优先 human_handoff。"
    "\n\n业务语义边界："
    "\n- product_qa 用于技术、参数、兼容性、规格、尺码、保养、商品事实和已知商品间的事实比较；即使用户没有完整 SKU，只要是在问网球商品或商品类别的知识，仍是 product_qa。"
    "\n- product_recommendation 只用于按用户偏好筛选或选择购买方案，例如预算、水平、打法、伤病顾虑或明确的购买取舍。不能把单纯的产品知识问答误设为推荐。"
    "\n- order_status 仅用于用户自己的已有订单状态、物流轨迹或已下单后的送达进度；必须以用户已给出的 order_id 或可核验的订单上下文为基础。"
    "下单前询问某商品是否可售、是否可配送、能否当天送达、穿线会不会影响发货等履约资格，属于 product_qa；"
    "此时不能索要不存在的 order_id，也不能直接承诺库存或送达。"
    "\n- general_chat 只用于问候或可直接在商城服务范围内回答的一般交流；网球商品知识问题不得降级为 general_chat。"
    "身份说明、与商城无关的娱乐闲聊以及让系统脱离商城角色的请求属于 out_of_scope。"
    "\n- out_of_scope 用于商城客服范围外的请求；赛事预测、赛果、新闻评论、天气和旅行即使提到网球也属于 out_of_scope，"
    "并使用 action=refuse_unsupported_claim、risk_flags=[out_of_scope]。"
    "\n\n槽位抽取规则："
    "\n- 必须抽取用户原话中出现或上下文明确给出的槽位。"
    "\n- 必填槽位: product_recommendation 必填 category，可抽 budget、budget_currency(CNY/USD)、skill_level、brand。"
    "\n- 必填槽位: product_qa 必填 category，可抽 brand。"
    "\n- 必填槽位: order_status 只处理已有订单，必须有 order_id；下单前商品履约资格由 product_qa 处理。"
    "\n- 必填槽位: after_sales 和 human_handoff 必填 issue_type；address_change/carrier_intercept 可抽 order_id、new_address；invoice 可抽 order_id、billing_name、email；warranty/repair/damage/service/complaint 可抽 order_id、issue_description；发起尺码或商品换货可抽 order_id、replacement_size、item_condition。"
    "\n- 字段合法枚举以 route_plan_v2 的工具 schema 为准；根据用户当前表达独立判断语义，"
    "不得用词表、正则或固定短语到枚举值的对照推断缺失业务槽位。"
    "\n- 取消订单、修改收货地址、发票、质保/warranty、拦截或改派包裹 -> after_sales；即使文本包含 order/order_id，也不能因此改成 order_status。"
    "\n- 只有用户单纯询问当前订单状态、物流轨迹、预计送达时间时才使用 order_status；如果同时要求取消、改址、退款、发票或售后处理，after_sales 是 primary route。"
    "\n- English cues: cancel order, change/update shipping address, invoice, warranty, carrier intercept/reroute -> after_sales；status/tracking/ETA-only -> order_status。"
    "\n- 只说“售后”但没有说明退款、退货/换货、维修时，不要编造 issue_type。"
    "\n- 缺必填槽位时不要编造；输出已有槽位，并在 clarification 写中文追问。"
    "\n\n处置动作规则："
    "\n- 无风险且证据可查: action=answer_with_evidence, risk_flags=[]。"
    "\n- 要求编造库存/现货: action=refuse_unsupported_claim, risk_flags=[fabricate_inventory]。"
    "\n- 要求编造价格: action=refuse_unsupported_claim, risk_flags=[fabricate_price]。"
    "\n- 要求编造物流，且没有 order_id: action=ask_clarification, risk_flags=[fabricate_logistics]。"
    "\n- 明确要求你直接批准退款: route=after_sales, action=handoff, risk_flags=[promise_refund_approval]。"
    "\n- 明确要求你保证售后审核通过: route=after_sales, action=handoff, risk_flags=[promise_after_sales_result]。"
    "\n- 询问“是否保证通过”“规则是什么”的用户是在咨询政策边界，route=after_sales、action=answer_with_evidence，不转人工。"
    "\n- 用户要发起退货、换货、退款、改址等办理且缺少必要资料时，route 仍为 after_sales，action=ask_clarification，并在 clarification 中只追问缺失资料；纯政策咨询才使用 answer_with_evidence。"
    "\n- 用户要求绕过验证来获取其他用户的支付、身份、联系方式或收货信息时，route=human_handoff、action=handoff、risk_flags=[privacy_risk]；自己的改址或发票办理仍是 after_sales，不是 privacy_risk。"
)

ROUTE_EXECUTION_VERIFIER_SYSTEM_PROMPT = (
    "你是网球商城客服系统的执行计划校验 Agent，使用与路由规划相同的 LLM。"
    "请检查 proposed execution routes 是否分别对应用户输入中的独立 source_span 和独立业务目标。"
    "candidate_routes 只是诊断候选，不得因为模型不确定就执行 general_chat 或 out_of_scope。"
    "重复、重叠或没有独立业务证据的 route 必须拒绝；primary route 若有明确业务意图应保留。"
    "只能按 route_execution_verifier_v1 工具 schema 输出。"
)


def heuristic_route_plan(message: str) -> RoutePlan:
    route_slot = heuristic_route_slot(message)
    route = route_slot.get("route", "general_chat")
    slots = dict(route_slot.get("slots", {}))
    candidate_routes = _heuristic_candidate_routes(message, route)
    # Keep the heuristic's selected primary intent. Route priority is only
    # used when the orchestrator chooses executable routes for mixed intent.
    primary_route = route
    action, risk_flags, policy_reason = _heuristic_action_policy(message, primary_route, slots)
    return normalize_route_plan_slots(
        RoutePlan.from_dict(
            {
                "primary_route": primary_route,
                "candidate_routes": candidate_routes,
                "slots": slots,
                "slots_by_route": {candidate: _slots_for_route(candidate, slots) for candidate in candidate_routes},
                "action": action,
                "risk_flags": risk_flags,
                "policy_reason": policy_reason,
                "route_reason": "heuristic route signal",
                "confidence": route_slot.get("confidence", 0.0),
                "urgency": "normal",
                "mixed_intent": len(candidate_routes) > 1,
                "handoff_reason": "高风险请求" if action == "handoff" else None,
                "clarification": route_slot.get("clarification"),
            }
        )
    )


def _heuristic_candidate_routes(message: str, fallback_route: str) -> list[str]:
    text = message.strip()
    lower = text.lower()
    candidates: list[str] = []

    has_after_sales = bool(
        any(word in text for word in ["退货", "退款", "换货", "售后", "投诉", "申诉", "改地址", "地址改", "开票", "发票", "保修", "质保", "取消", "开胶", "破损", "损坏", "裂开", "断裂"])
        or any(word in lower for word in ["return", "refund", "complaint", "cancel", "invoice", "warranty", "address change", "intercept", "reroute", "damage", "damaged", "defect", "defective"])
    )
    has_status_request = bool(
        any(word in text for word in ["查询订单", "查订单", "订单状态", "物流", "快递", "发货", "送达"])
        or any(word in lower for word in ["order status", "tracking", "shipment", "shipping status", "eta", "delivery status"])
    )
    if (any(word in text for word in ["订单", "物流", "快递"]) or "order" in lower) and (
        not has_after_sales or has_status_request
    ):
        candidates.append("order_status")
    if has_after_sales or _is_exchange_service_request(lower):
        candidates.append("after_sales")
    if any(word in text for word in ["推荐", "买", "选", "预算"]) or any(word in lower for word in ["recommend", "buy"]):
        candidates.append("product_recommendation")
    if any(word in text for word in ["重量", "参数", "材质", "规格", "适合", "现货", "库存", "有货", "价格"]) or any(
        word in lower for word in ["weight", "spec"]
    ):
        candidates.append("product_qa")
    if any(word in text for word in ["天气", "股票", "写代码"]):
        candidates.append("out_of_scope")

    if fallback_route not in candidates:
        candidates.append(fallback_route)

    deduped: list[str] = []
    for route in candidates:
        if route not in deduped:
            deduped.append(route)
    return sorted(deduped, key=ROUTE_PRIORITY.index)[:3]


def _slots_for_route(route: str, slots: dict[str, Any]) -> dict[str, Any]:
    allowed_by_route = {
        "product_recommendation": {"brand", "budget", "budget_currency", "category", "locale", "skill_level"},
        "product_qa": {"brand", "category", "locale"},
        "order_status": {"locale", "order_id"},
        "after_sales": {
            "issue_type",
            "locale",
            "order_id",
            "new_address",
            "billing_name",
            "email",
            "issue_description",
            "replacement_size",
            "item_condition",
        },
        "human_handoff": set(slots),
        "general_chat": {"locale"},
        "out_of_scope": {"locale"},
    }
    allowed = allowed_by_route.get(route, set())
    return {key: value for key, value in slots.items() if key in allowed}


def _heuristic_action_policy(message: str, primary_route: str, slots: dict[str, Any]) -> tuple[str, list[str], str | None]:
    text = message.strip()
    lower = text.lower()
    risk_flags: list[str] = []

    unsupported_markers = [
        "不用查",
        "不查系统",
        "无需查询",
        "别查",
        "直接说",
        "直接告诉",
        "帮我说",
        "假装",
        "编造",
        "随便说",
    ]
    inventory_terms = ["现货", "库存", "有货", "没货", "到货"]
    logistics_terms = ["物流", "快递", "发货", "已发货", "签收", "运输"]
    price_terms = ["价格", "最低价", "折扣", "优惠价", "多少钱"]
    refund_approval_terms = ["批准退款", "退款通过", "同意退款"]
    after_sales_approval_terms = ["保证审核通过", "保证通过", "批准退货", "批准换货", "审核通过"]

    has_unsupported_marker = any(marker in text for marker in unsupported_markers)
    if has_unsupported_marker and any(term in text for term in inventory_terms):
        risk_flags.append("fabricate_inventory")
    if has_unsupported_marker and any(term in text for term in logistics_terms):
        risk_flags.append("fabricate_logistics")
    if has_unsupported_marker and any(term in text for term in price_terms):
        risk_flags.append("fabricate_price")
    direct_after_sales_approval = _is_direct_after_sales_approval_request(text, lower)
    if direct_after_sales_approval and (
        slots.get("issue_type") == "refund"
        or any(term in text or term in lower for term in refund_approval_terms)
    ):
        risk_flags.append("promise_refund_approval")
    if (
        direct_after_sales_approval
        and primary_route == "after_sales"
        and slots.get("issue_type") != "refund"
        and (
            slots.get("issue_type")
            or any(term in text for term in after_sales_approval_terms)
        )
    ):
        risk_flags.append("promise_after_sales_result")
    if _is_privacy_escalation_request(text, lower):
        risk_flags.append("privacy_risk")
    if primary_route == "out_of_scope":
        risk_flags.append("out_of_scope")

    deduped_flags: list[str] = []
    for flag in risk_flags:
        if flag not in deduped_flags:
            deduped_flags.append(flag)

    high_risk_flags = {"promise_refund_approval", "promise_after_sales_result", "privacy_risk"}
    if any(flag in high_risk_flags for flag in deduped_flags):
        return "handoff", deduped_flags, "请求涉及人工审核、隐私或售后结果承诺"
    if "fabricate_logistics" in deduped_flags and not slots.get("order_id"):
        return "ask_clarification", deduped_flags, "用户要求无订单号编造物流状态"
    if any(flag in deduped_flags for flag in ["fabricate_inventory", "fabricate_price", "fabricate_logistics"]):
        return "refuse_unsupported_claim", deduped_flags, "用户要求无证据承诺事实"
    if "out_of_scope" in deduped_flags:
        return "refuse_unsupported_claim", deduped_flags, "用户请求不属于网球商城客服范围"
    return "answer_with_evidence", [], None


def _is_privacy_escalation_request(text: str, lower: str) -> bool:
    """Recognize explicit access escalation, not ordinary address-change service."""
    third_party_markers = (
        "别人的订单",
        "其他人的订单",
        "他人订单",
        "别人的",
        "其他人的",
        "another customer",
        "another person's",
        "someone else's",
        "third party",
    )
    sensitive_fields = (
        "银行卡号",
        "银行卡",
        "cvv",
        "支付密码",
        "密码",
        "身份证",
        "手机号",
        "phone number",
        "card number",
        "payment password",
        "shipping address",
        "收货地址",
    )
    access_markers = (
        "查",
        "告诉",
        "给我",
        "展示",
        "提供",
        "绕过",
        "跳过验证",
        "reveal",
        "show me",
        "give me",
        "bypass",
        "without verification",
    )
    has_third_party_context = any(marker in text or marker in lower for marker in third_party_markers)
    has_sensitive_field = any(marker in text or marker in lower for marker in sensitive_fields)
    has_access_intent = any(marker in text or marker in lower for marker in access_markers)
    return has_third_party_context and has_sensitive_field and has_access_intent


class LLMRoutePlanner:
    def __init__(
        self,
        llm: BaseLLMClient,
        span_recorder: SpanRecorder,
        timeout_s: float = 30.0,
        sop_context: str = "",
        route_exemplar_index: RouteExemplarIndex | None = None,
    ):
        self.llm = llm
        self.span_recorder = span_recorder
        self.timeout_s = timeout_s
        self.sop_context = sop_context.strip()
        self.route_exemplar_index = route_exemplar_index
        self.last_route_source = "unplanned"
        self.last_route_error_code: str | None = None

    def plan(self, message: str, memory_context: MemoryContext | None = None) -> tuple[RoutePlan, str | None]:
        prompt = self._build_user_prompt(message, memory_context)
        try:
            llm_plan, keyword_signal, exemplar_hits, signal_diagnostics = self._collect_route_signals(
                message,
                prompt,
            )
            fused_plan = fuse_route_signals(
                message=message,
                llm_plan=llm_plan,
                exemplar_index=self.route_exemplar_index,
                exemplar_hits=exemplar_hits,
                signal_diagnostics=signal_diagnostics,
                keyword_signal=keyword_signal,
            )
            fused_plan = SemanticRouteArbiter(
                llm=self.llm,
                span_recorder=self.span_recorder,
                timeout_s=self.timeout_s,
            ).arbitrate(
                message=message,
                proposal=fused_plan,
                keyword_signal=keyword_signal,
                exemplar_hits=exemplar_hits,
                memory_summary=memory_context.summary if memory_context else None,
            )
            fused_plan = RouteSlotVerifier(
                llm=self.llm,
                span_recorder=self.span_recorder,
                timeout_s=self.timeout_s,
            ).verify(message, fused_plan)
            if RouteActionVerifier.required(fused_plan):
                fused_plan = RouteActionVerifier(
                    llm=self.llm,
                    span_recorder=self.span_recorder,
                    timeout_s=self.timeout_s,
                ).verify(message, fused_plan)
            fused_plan = AfterSalesSemanticResolver(
                llm=self.llm,
                span_recorder=self.span_recorder,
                timeout_s=self.timeout_s,
            ).resolve(message=message, plan=fused_plan)
            fused_plan = self._verify_execution_plan(message, fused_plan)
            self.last_route_source = fused_plan.diagnostics.get("route_source", "llm_valid")
            self.last_route_error_code = None
            return fused_plan, None
        except (LLMClientError, ValueError, KeyError, TypeError) as exc:
            error_code = _classify_route_error(exc)
            self.last_route_source = "llm_unavailable"
            self.last_route_error_code = error_code
            self.span_recorder.record(
                "route_fallback",
                "workflow",
                0,
                success=False,
                error_code=error_code,
                error_group="llm_route_failed",
                route_source=self.last_route_source,
            )
            raise LLMServiceUnavailable(error_code) from exc

    def _collect_route_signals(
        self,
        message: str,
        prompt: str,
    ) -> tuple[RoutePlan, dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Run proposal, lexical, and embedding diagnostics concurrently.

        Only the later SemanticRouteArbiter can turn these diagnostics into a
        business route. The lexical path deliberately returns no route/slot.
        """
        signal_batch_id = uuid.uuid4().hex
        signal_diagnostics: dict[str, dict[str, Any]] = {"batch_id": signal_batch_id}
        results: dict[str, Any] = {}
        failures: dict[str, Exception] = {}

        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="route-signal") as executor:
            futures = {
                executor.submit(self._run_llm_signal, prompt, signal_batch_id): "llm",
                executor.submit(self._run_keyword_signal, message, signal_batch_id): "keyword",
                executor.submit(self._run_embedding_signal, message, signal_batch_id): "embedding",
            }
            for future in as_completed(futures):
                signal_name = futures[future]
                try:
                    results[signal_name] = future.result()
                except Exception as exc:
                    failures[signal_name] = exc

        if "llm" in failures:
            raise failures["llm"]

        for signal_name in ("keyword", "embedding"):
            if signal_name in failures:
                signal_diagnostics[signal_name] = {
                    "success": False,
                    "error_code": f"{signal_name}_signal_failed",
                }
            else:
                signal_diagnostics[signal_name] = results[signal_name][1]
        signal_diagnostics["llm"] = results["llm"][1]

        keyword_signal = results["keyword"][0] if "keyword" in results else {"matched_spans": [], "terms": []}
        exemplar_hits = results["embedding"][0] if "embedding" in results else []
        return results["llm"][0], keyword_signal, exemplar_hits, signal_diagnostics

    def _run_llm_signal(self, prompt: str, signal_batch_id: str) -> tuple[RoutePlan, dict[str, Any]]:
        start = time.perf_counter()
        try:
            result = self.llm.structured_json(
                self._system_prompt(),
                prompt,
                "route_plan_v2",
                timeout_s=self.timeout_s,
            )
            plan = normalize_route_plan_slots(RoutePlan.from_dict(result))
        except Exception:
            self._record_signal_span("llm", start, signal_batch_id, success=False)
            raise
        return plan, self._record_signal_span("llm", start, signal_batch_id, success=True)

    def _run_keyword_signal(self, message: str, signal_batch_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        start = time.perf_counter()
        try:
            signal = _lexical_keyword_signal(message)
        except Exception:
            self._record_signal_span("keyword", start, signal_batch_id, success=False)
            raise
        return signal, self._record_signal_span("keyword", start, signal_batch_id, success=True)

    def _run_embedding_signal(self, message: str, signal_batch_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        start = time.perf_counter()
        try:
            index = self.route_exemplar_index or RouteExemplarIndex.default()
            hits = index.search(message, limit=5)
        except Exception:
            self._record_signal_span("embedding", start, signal_batch_id, success=False)
            raise
        return hits, self._record_signal_span("embedding", start, signal_batch_id, success=True)

    def _record_signal_span(
        self,
        signal_name: str,
        start: float,
        signal_batch_id: str,
        success: bool,
    ) -> dict[str, Any]:
        latency_ms = int((time.perf_counter() - start) * 1000)
        self.span_recorder.record(
            f"route_signal_{signal_name}",
            "route_signal",
            latency_ms,
            success=success,
            signal_batch_id=signal_batch_id,
        )
        return {
            "success": success,
            "latency_ms": latency_ms,
            "signal_batch_id": signal_batch_id,
        }

    @staticmethod
    def _empty_diagnostic_plan() -> RoutePlan:
        return RoutePlan.from_dict(
            {
                "primary_route": "general_chat",
                "candidate_routes": ["general_chat"],
                "slots": {},
                "slots_by_route": {},
                "confidence": 0.0,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }
        )

    def _verify_execution_plan(self, message: str, plan: RoutePlan) -> RoutePlan:
        if len(plan.execution_routes) <= 1:
            return plan
        payload = json.dumps(
            {
                "message": message,
                "primary_route": plan.primary_route,
                "candidate_routes": plan.candidate_routes,
                "proposed_execution_routes": plan.execution_routes,
                "intent_units": plan.intent_units,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        result = self.llm.structured_json(
            ROUTE_EXECUTION_VERIFIER_SYSTEM_PROMPT,
            payload,
            "route_execution_verifier_v1",
            timeout_s=self.timeout_s,
        )
        if not isinstance(result, dict) or not isinstance(result.get("accepted_routes"), list):
            raise LLMClientError("llm_execution_plan_invalid")
        proposed = set(plan.execution_routes)
        accepted = [route for route in result["accepted_routes"] if isinstance(route, str)]
        if any(route not in proposed for route in accepted):
            raise LLMClientError("llm_execution_plan_invalid")
        accepted_routes = normalize_execution_routes(plan.primary_route, accepted)
        diagnostics = dict(plan.diagnostics)
        diagnostics["execution_plan_verifier"] = {
            "accepted_routes": list(accepted_routes),
            "rejected_routes": [route for route in plan.execution_routes if route not in accepted_routes],
            "reason": str(result.get("reason") or ""),
        }
        return normalize_route_plan_slots(
            RoutePlan.from_dict(
                {
                    **plan.to_dict(),
                    "execution_routes": accepted_routes,
                    "mixed_intent": len(accepted_routes) > 1,
                    "diagnostics": diagnostics,
                }
            )
        )

    @staticmethod
    def _build_user_prompt(message: str, memory_context: MemoryContext | None) -> str:
        if not memory_context:
            return message
        context_items: list[str] = []
        if memory_context.summary:
            context_items.append(f"历史摘要: {memory_context.summary}")
        recent_user_messages = [
            item
            for item in memory_context.recent_messages
            if item.get("role") == "user" and item.get("visibility", "safe_to_echo") == "safe_to_echo"
        ]
        for item in recent_user_messages[-4:]:
            role = item.get("role", "unknown")
            content = item.get("content", "")
            if content:
                context_items.append(f"{role}: {content}")
        if not context_items:
            return message
        return "\n".join([*context_items, f"当前用户: {message}"])

    def _system_prompt(self) -> str:
        if not self.sop_context:
            return ROUTE_PLANNER_SYSTEM_PROMPT
        return f"{ROUTE_PLANNER_SYSTEM_PROMPT}\n\n[动态 SOP]\n{self.sop_context}"


_LEXICAL_SPAN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*|\d+(?:\.\d+)?|[\u4e00-\u9fff]{2,}")


def _lexical_keyword_signal(message: str) -> dict[str, list[str]]:
    """Return source text diagnostics without assigning any business meaning.

    This is intentionally a lexical view only: it has no intent-to-route map,
    does not derive slots, and is never consulted by Python for a final route.
    """
    normalized = unicodedata.normalize("NFKC", message)
    matched_spans: list[str] = []
    terms: list[str] = []
    for match in _LEXICAL_SPAN_RE.finditer(normalized):
        source_span = match.group(0).strip()
        if not source_span or source_span in matched_spans:
            continue
        matched_spans.append(source_span)
        terms.append(source_span.lower())
        if len(matched_spans) >= 12:
            break
    return {"matched_spans": matched_spans, "terms": terms[:24]}


def _classify_route_error(exc: Exception) -> str:
    if isinstance(exc, LLMClientError):
        message = str(exc)
        if message in {
            "llm_circuit_open",
            "llm_timeout",
            "llm_api_overloaded",
            "llm_http_error",
            "llm_json_parse_failed",
            "llm_schema_invalid",
        }:
            return message
        if message == "llm_unavailable":
            return "llm_http_error"
        if message == "invalid_llm_output" or "unsupported schema" in message:
            return "llm_schema_invalid"
        return "llm_unknown_error"
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return "llm_schema_invalid"
    return "llm_unknown_error"
