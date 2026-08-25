from __future__ import annotations

import copy
import json
import time
import unicodedata
from dataclasses import replace
from typing import Any

from agent.workflow.route_plan import MAX_CANDIDATE_ROUTES, MAX_EXECUTION_ROUTES, RoutePlan, VALID_ROUTES
from core.llm_client import LLMClientError
from monitor.span_recorder import SpanRecorder


SEMANTIC_ROUTE_ARBITER_SCHEMA = "semantic_route_arbiter_v1"
_REVIEW_FIELDS = {
    "semantic_frame",
    "primary_route",
    "candidate_routes",
    "execution_routes",
    "intent_units",
    "confidence",
    "reason",
}
_SEMANTIC_FRAME_FIELDS = {"customer_stage", "subject", "requested_capability", "reason"}
_SUBJECT_FIELDS = {"kind", "source_spans"}
_INTENT_UNIT_FIELDS = {"source_span", "route", "execution_required"}

SEMANTIC_ROUTE_ARBITER_SYSTEM_PROMPT = (
    "你是网球商城客服系统的语义路由仲裁 Agent。只按 semantic_route_arbiter_v1 输出。"
    "你是最终 route、candidate_routes 和 execution_routes 的唯一业务语义决策者。"
    "immutable_route_proposal 是第一轮 LLM 初判；keyword_signal 和 embedding_exemplars 只用于诊断，"
    "它们不能单独决定 route、槽位、action 或 risk。"
    "必须先判断购买阶段、业务对象和用户要系统执行的能力，再选择 route；不要用单个词或示例相似度替代语义判断。"
    "购买前询问商品是否可售、能否配送或配送资格，即使提供邮编和时效，也不是已有订单查询；"
    "只有查询一个已存在订单的状态、轨迹或送达进度才是 order_status。"
    "每个 subject.source_spans 和 intent_units.source_span 都必须从当前 user_message 逐字摘取。"
    "不要生成、补充或修改业务 slots、action、risk_flags、商品事实、订单事实或售后结论。"
)


class SemanticRouteArbiterContractError(LLMClientError):
    """Provider JSON is valid but fails the local semantic route contract."""


class SemanticRouteArbiter:
    """LLM-only semantic authority over a RouteProposal and diagnostic signals."""

    def __init__(self, llm: Any, span_recorder: SpanRecorder, timeout_s: float = 30.0):
        self.llm = llm
        self.span_recorder = span_recorder
        self.timeout_s = timeout_s

    def arbitrate(
        self,
        *,
        message: str,
        proposal: RoutePlan,
        keyword_signal: dict[str, Any] | None,
        exemplar_hits: list[dict[str, Any]] | None,
        memory_summary: str | None,
    ) -> RoutePlan:
        start = time.perf_counter()
        payload = self._payload(
            message=message,
            proposal=proposal,
            keyword_signal=keyword_signal,
            exemplar_hits=exemplar_hits,
            memory_summary=memory_summary,
        )
        try:
            for attempt in range(2):
                result = self.llm.structured_json(
                    SEMANTIC_ROUTE_ARBITER_SYSTEM_PROMPT,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    SEMANTIC_ROUTE_ARBITER_SCHEMA,
                    timeout_s=self.timeout_s,
                )
                try:
                    review = self._review_or_error(message, result)
                except SemanticRouteArbiterContractError as exc:
                    if attempt == 1:
                        raise LLMClientError("llm_schema_invalid") from exc
                    self._record_semantic_contract_retry(str(exc))
                    payload["semantic_contract_retry"] = {
                        "attempt": attempt + 1,
                        "failure_code": str(exc),
                        "instruction": (
                            "上一份输出已通过原生 JSON Schema，但未满足本地语义证明合同。"
                            "请重新生成完整 semantic_route_arbiter_v1 对象，不要输出解释或额外字段。"
                        ),
                    }
                    continue
                plan = self._merge(proposal, review, keyword_signal, exemplar_hits)
                break
        except Exception:
            self._record_span(start, success=False)
            raise

        self._record_span(start, success=True, final_route=plan.primary_route)
        return plan

    @staticmethod
    def _payload(
        *,
        message: str,
        proposal: RoutePlan,
        keyword_signal: dict[str, Any] | None,
        exemplar_hits: list[dict[str, Any]] | None,
        memory_summary: str | None,
    ) -> dict[str, Any]:
        return {
            "user_message": message,
            "immutable_route_proposal": copy.deepcopy(proposal.to_model_output(version=2)),
            "keyword_signal": _safe_keyword_signal(keyword_signal),
            "embedding_exemplars": _safe_exemplar_hits(exemplar_hits),
            "memory_summary": memory_summary.strip() if isinstance(memory_summary, str) and memory_summary.strip() else None,
        }

    def _review_or_error(self, message: str, result: Any) -> dict[str, Any]:
        if not isinstance(result, dict) or set(result) != _REVIEW_FIELDS:
            self._schema_error()

        semantic_frame = self._semantic_frame_or_error(message, result["semantic_frame"])
        primary_route = result["primary_route"]
        candidates = result["candidate_routes"]
        execution = result["execution_routes"]
        intent_units = result["intent_units"]
        confidence = result["confidence"]
        reason = result["reason"]

        if not isinstance(primary_route, str) or primary_route not in VALID_ROUTES:
            self._schema_error()
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= MAX_CANDIDATE_ROUTES:
            self._schema_error()
        if any(not isinstance(route, str) or route not in VALID_ROUTES for route in candidates):
            self._schema_error()
        if len(set(candidates)) != len(candidates) or primary_route not in candidates:
            self._schema_error()
        if not isinstance(execution, list) or not 1 <= len(execution) <= MAX_EXECUTION_ROUTES:
            self._schema_error()
        if any(not isinstance(route, str) or route not in candidates for route in execution):
            self._schema_error()
        if len(set(execution)) != len(execution) or primary_route not in execution:
            self._schema_error()
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= float(confidence) <= 1:
            self._schema_error()
        if not isinstance(reason, str) or not reason.strip():
            self._schema_error()

        normalized_units = self._intent_units_or_error(message, intent_units, candidates, execution)
        return {
            "semantic_frame": semantic_frame,
            "primary_route": primary_route,
            "candidate_routes": list(candidates),
            "execution_routes": list(execution),
            "intent_units": normalized_units,
            "confidence": float(confidence),
            "reason": reason.strip(),
        }

    def _semantic_frame_or_error(self, message: str, frame: Any) -> dict[str, Any]:
        if not isinstance(frame, dict) or set(frame) != _SEMANTIC_FRAME_FIELDS:
            self._schema_error()
        customer_stage = frame["customer_stage"]
        subject = frame["subject"]
        requested_capability = frame["requested_capability"]
        reason = frame["reason"]
        if not all(isinstance(value, str) and value.strip() for value in (customer_stage, requested_capability, reason)):
            self._schema_error()
        if not isinstance(subject, dict) or set(subject) != _SUBJECT_FIELDS:
            self._schema_error()
        kind = subject["kind"]
        source_spans = subject["source_spans"]
        if not isinstance(kind, str) or not kind.strip() or not isinstance(source_spans, list) or not source_spans:
            self._schema_error()
        normalized_spans = self._validated_spans(message, source_spans)
        return {
            "customer_stage": customer_stage.strip(),
            "subject": {"kind": kind.strip(), "source_spans": normalized_spans},
            "requested_capability": requested_capability.strip(),
            "reason": reason.strip(),
        }

    def _intent_units_or_error(
        self,
        message: str,
        intent_units: Any,
        candidates: list[str],
        execution: list[str],
    ) -> list[dict[str, Any]]:
        if not isinstance(intent_units, list) or not 1 <= len(intent_units) <= MAX_EXECUTION_ROUTES:
            self._schema_error()
        normalized: list[dict[str, Any]] = []
        for index, item in enumerate(intent_units):
            if not isinstance(item, dict) or set(item) != _INTENT_UNIT_FIELDS:
                self._schema_error()
            source_span = item["source_span"]
            route = item["route"]
            execution_required = item["execution_required"]
            if not isinstance(route, str) or route not in candidates or not isinstance(execution_required, bool):
                self._schema_error()
            validated_span = self._validated_spans(message, [source_span])[0]
            if any(_spans_overlap(validated_span, current["source_span"]) for current in normalized):
                self._schema_error()
            normalized.append(
                {
                    "intent_id": f"semantic-arbiter-{index + 1}",
                    "route": route,
                    "source_span": validated_span,
                    "execution_required": execution_required,
                    "slots": {},
                }
            )
        executed_routes = {item["route"] for item in normalized if item["execution_required"]}
        if not set(execution).issubset(executed_routes):
            self._schema_error()
        return normalized

    def _validated_spans(self, message: str, spans: list[Any]) -> list[str]:
        normalized_message = _normalized_text(message)
        valid_spans: list[str] = []
        for span in spans:
            if not isinstance(span, str) or not span.strip():
                self._schema_error("semantic_route_arbiter_source_span_invalid")
            normalized_span = _normalized_text(span)
            if not normalized_span or normalized_span not in normalized_message or normalized_span in valid_spans:
                self._schema_error("semantic_route_arbiter_source_span_invalid")
            valid_spans.append(span.strip())
        return valid_spans

    @staticmethod
    def _merge(
        proposal: RoutePlan,
        review: dict[str, Any],
        keyword_signal: dict[str, Any] | None,
        exemplar_hits: list[dict[str, Any]] | None,
    ) -> RoutePlan:
        slots_by_route = {
            route: dict(proposal.slots_by_route.get(route) or {})
            for route in review["candidate_routes"]
        }
        primary_route = review["primary_route"]
        primary_slots = dict(slots_by_route.get(primary_route) or {})
        if primary_route == proposal.primary_route and not primary_slots:
            primary_slots = dict(proposal.slots)
            slots_by_route[primary_route] = dict(primary_slots)

        diagnostics = dict(proposal.diagnostics)
        diagnostics["route_source"] = SEMANTIC_ROUTE_ARBITER_SCHEMA
        diagnostics["semantic_route_arbiter"] = {
            "called": True,
            "schema_name": SEMANTIC_ROUTE_ARBITER_SCHEMA,
            "proposal_route": proposal.primary_route,
            "proposal_candidate_routes": list(proposal.candidate_routes),
            "final_route": primary_route,
            "final_candidate_routes": list(review["candidate_routes"]),
            "final_execution_routes": list(review["execution_routes"]),
            "semantic_frame": copy.deepcopy(review["semantic_frame"]),
            "reason": review["reason"],
            "keyword_signal": _safe_keyword_signal(keyword_signal),
            "embedding_exemplars": _safe_exemplar_hits(exemplar_hits),
        }
        diagnostics["route_selection"] = {
            **dict(diagnostics.get("route_selection") or {}),
            "proposal_route": proposal.primary_route,
            "selected_route": primary_route,
            "arbiter_route": primary_route,
        }
        diagnostics["route_action_consistency"] = _route_action_consistent(
            primary_route,
            proposal.action,
            proposal.risk_flags,
        )

        return replace(
            proposal,
            primary_route=primary_route,
            candidate_routes=list(review["candidate_routes"]),
            execution_routes=list(review["execution_routes"]),
            intent_units=list(review["intent_units"]),
            slots=primary_slots,
            slots_by_route=slots_by_route,
            confidence=review["confidence"],
            mixed_intent=len(review["execution_routes"]) > 1,
            route_reason=review["reason"],
            diagnostics=diagnostics,
        )

    @staticmethod
    def _schema_error(failure_code: str = "semantic_route_arbiter_contract_invalid") -> None:
        raise SemanticRouteArbiterContractError(failure_code)

    def _record_semantic_contract_retry(self, failure_code: str) -> None:
        self.span_recorder.record(
            "semantic_route_arbiter_semantic_contract_retry",
            "workflow",
            0,
            success=True,
            schema_name=SEMANTIC_ROUTE_ARBITER_SCHEMA,
            failure_code=failure_code,
        )

    def _record_span(self, start: float, *, success: bool, final_route: str | None = None) -> None:
        self.span_recorder.record(
            "semantic_route_arbiter",
            "workflow",
            int((time.perf_counter() - start) * 1000),
            success=success,
            schema_name=SEMANTIC_ROUTE_ARBITER_SCHEMA,
            final_route=final_route,
        )


def _safe_keyword_signal(signal: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(signal, dict):
        return {"matched_spans": [], "terms": []}
    matched_spans = signal.get("matched_spans")
    terms = signal.get("terms")
    return {
        "matched_spans": [str(item) for item in matched_spans if isinstance(item, str) and item.strip()][:12]
        if isinstance(matched_spans, list)
        else [],
        "terms": [str(item) for item in terms if isinstance(item, str) and item.strip()][:24]
        if isinstance(terms, list)
        else [],
    }


def _safe_exemplar_hits(hits: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    safe_hits: list[dict[str, Any]] = []
    for item in hits or []:
        if not isinstance(item, dict):
            continue
        route = item.get("route")
        if route not in VALID_ROUTES:
            continue
        safe_hits.append(
            {
                "case_id": str(item.get("case_id") or ""),
                "route": route,
                "score": float(item.get("score") or 0.0),
                "content": str(item.get("content") or "")[:240],
            }
        )
        if len(safe_hits) >= 5:
            break
    return safe_hits


def _normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _spans_overlap(left: str, right: str) -> bool:
    left_compact = "".join(_normalized_text(left).lower().split())
    right_compact = "".join(_normalized_text(right).lower().split())
    return left_compact in right_compact or right_compact in left_compact


def _route_action_consistent(route: str, action: str, risk_flags: list[str]) -> bool:
    escalation_risks = {"promise_refund_approval", "promise_after_sales_result", "privacy_risk"}
    if action == "handoff":
        return bool(escalation_risks.intersection(risk_flags))
    if escalation_risks.intersection(risk_flags):
        return False
    if route == "human_handoff" and action != "handoff":
        return False
    return True
