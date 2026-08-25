from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import replace
from typing import Any

from agent.workflow.after_sales_contract import after_sales_operation_manifest, supported_after_sales_issue_types
from agent.workflow.route_plan import RoutePlan
from core.llm_client import LLMClientError
from monitor.span_recorder import SpanRecorder


AFTER_SALES_SEMANTIC_RESOLVER_SCHEMA = "after_sales_semantic_resolver_v1"
_RESOLUTION_FIELDS = {
    "canonical_issue_type",
    "raw_issue_description",
    "source_spans",
    "basis",
    "operational_goal",
}
_VALID_BASIS = {"verbatim", "semantic_interpretation"}
_VALID_GOALS = {"policy_question", "status_check", "start_request"}

AFTER_SALES_SEMANTIC_RESOLVER_SYSTEM_PROMPT = (
    "你是网球商城客服系统的售后语义标准化 Agent。只按 after_sales_semantic_resolver_v1 输出。"
    "你只把 after_sales 请求的语义归入既有稳定 operation code，或在无法判断时返回 null。"
    "不能根据关键词、别名表或 Python 规则推断；必须根据当前 user_message 的完整语义判断。"
    "operation_manifest 是 code 的能力定义。先判断用户想达成的最终业务结果，再选择最贴近该结果的 code；"
    "支持条件、商品状态、包装或履约信息不能替代最终业务结果。"
    "canonical_issue_type 只能是给定工具 schema 中的 code。source_spans 必须从当前 user_message 逐字摘取。"
    "raw_issue_description 是对用户售后目标的简短说明；operational_goal 必须区分政策咨询、状态查询和发起办理。"
    "不得更改 route、action、risk、订单资料、用户资料，不能承诺创建工单、提交审核、退款或售后结果。"
)


class AfterSalesSemanticResolver:
    """LLM-owned resolver from an after-sales semantic request to a contract code."""

    def __init__(self, llm: Any, span_recorder: SpanRecorder, timeout_s: float = 30.0):
        self.llm = llm
        self.span_recorder = span_recorder
        self.timeout_s = timeout_s

    def resolve(self, *, message: str, plan: RoutePlan) -> RoutePlan:
        if "after_sales" not in {plan.primary_route, *plan.candidate_routes, *plan.execution_routes}:
            return plan
        start = time.perf_counter()
        try:
            result = self.llm.structured_json(
                AFTER_SALES_SEMANTIC_RESOLVER_SYSTEM_PROMPT,
                json.dumps(self._payload(message, plan), ensure_ascii=False, sort_keys=True),
                AFTER_SALES_SEMANTIC_RESOLVER_SCHEMA,
                timeout_s=self.timeout_s,
            )
            resolution = self._resolution_or_error(message, result)
            resolved_plan = self._merge(plan, resolution)
        except Exception:
            self._record_span(start, success=False)
            raise

        self._record_span(
            start,
            success=True,
            issue_type=resolved_plan.diagnostics["after_sales_semantic_resolution"]["canonical_issue_type"],
        )
        return resolved_plan

    @staticmethod
    def _payload(message: str, plan: RoutePlan) -> dict[str, Any]:
        return {
            "user_message": message,
            "operation_manifest": list(after_sales_operation_manifest()),
            "route_context": {
                "route": "after_sales",
                "action": plan.action,
            },
        }

    def _resolution_or_error(self, message: str, result: Any) -> dict[str, Any]:
        if not isinstance(result, dict) or set(result) != _RESOLUTION_FIELDS:
            self._schema_error()
        canonical_issue_type = result["canonical_issue_type"]
        raw_issue_description = result["raw_issue_description"]
        source_spans = result["source_spans"]
        basis = result["basis"]
        operational_goal = result["operational_goal"]

        codes = set(supported_after_sales_issue_types())
        if canonical_issue_type is not None and (
            not isinstance(canonical_issue_type, str) or canonical_issue_type not in codes
        ):
            self._schema_error()
        if not isinstance(raw_issue_description, str) or not raw_issue_description.strip():
            self._schema_error()
        if not isinstance(basis, str) or basis not in _VALID_BASIS:
            self._schema_error()
        if not isinstance(operational_goal, str) or operational_goal not in _VALID_GOALS:
            self._schema_error()
        validated_spans = self._validated_spans(message, source_spans)
        return {
            "canonical_issue_type": canonical_issue_type,
            "raw_issue_description": raw_issue_description.strip(),
            "source_spans": validated_spans,
            "basis": basis,
            "operational_goal": operational_goal,
        }

    def _validated_spans(self, message: str, spans: Any) -> list[str]:
        if not isinstance(spans, list) or not spans:
            self._schema_error()
        normalized_message = _normalized_text(message)
        normalized_spans: set[str] = set()
        validated: list[str] = []
        for span in spans:
            if not isinstance(span, str) or not span.strip():
                self._schema_error()
            normalized = _normalized_text(span)
            if not normalized or normalized not in normalized_message or normalized in normalized_spans:
                self._schema_error()
            normalized_spans.add(normalized)
            validated.append(span.strip())
        return validated

    @staticmethod
    def _merge(plan: RoutePlan, resolution: dict[str, Any]) -> RoutePlan:
        slots_by_route = {route: dict(slots) for route, slots in plan.slots_by_route.items()}
        after_sales_slots = dict(slots_by_route.get("after_sales") or {})
        if plan.primary_route == "after_sales":
            after_sales_slots = {**after_sales_slots, **plan.slots}

        raw_issue_type = str(after_sales_slots.get("issue_type") or "").strip() or None
        # Free-form issue text belongs in resolver diagnostics only. The domain
        # contract receives the LLM-selected canonical code and verified fields.
        after_sales_slots.pop("issue_type_raw", None)
        # The resolver is the sole semantic owner of the canonical contract
        # code. The RouteProposal value is retained only as diagnostics.
        effective_issue_type = resolution["canonical_issue_type"]
        if effective_issue_type:
            after_sales_slots["issue_type"] = effective_issue_type
        else:
            after_sales_slots.pop("issue_type", None)
        slots_by_route["after_sales"] = after_sales_slots

        intent_units = []
        for unit in plan.intent_units:
            updated = dict(unit)
            if updated.get("route") == "after_sales":
                updated["slots"] = dict(after_sales_slots)
            intent_units.append(updated)

        diagnostics = dict(plan.diagnostics)
        diagnostics["after_sales_semantic_resolution"] = {
            "called": True,
            "schema_name": AFTER_SALES_SEMANTIC_RESOLVER_SCHEMA,
            "raw_issue_type": raw_issue_type,
            "canonical_issue_type": effective_issue_type,
            "raw_issue_description": resolution["raw_issue_description"],
            "source_spans": list(resolution["source_spans"]),
            "basis": resolution["basis"],
            "operational_goal": resolution["operational_goal"],
        }
        primary_slots = dict(plan.slots)
        if plan.primary_route == "after_sales":
            primary_slots = dict(after_sales_slots)
        return replace(
            plan,
            slots=primary_slots,
            slots_by_route=slots_by_route,
            intent_units=intent_units,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _schema_error() -> None:
        raise LLMClientError("llm_schema_invalid")

    def _record_span(self, start: float, *, success: bool, issue_type: str | None = None) -> None:
        self.span_recorder.record(
            "after_sales_semantic_resolver",
            "workflow",
            int((time.perf_counter() - start) * 1000),
            success=success,
            schema_name=AFTER_SALES_SEMANTIC_RESOLVER_SCHEMA,
            canonical_issue_type=issue_type,
        )


def _normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())
