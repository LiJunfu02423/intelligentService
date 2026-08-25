from __future__ import annotations

import copy
import json
import time
import unicodedata
from dataclasses import replace
from typing import Any

from agent.workflow.route_plan import RoutePlan
from core.llm_client import BUSINESS_SLOT_CONTRACTS, LLMClientError
from monitor.span_recorder import SpanRecorder


SLOT_VERIFIER_SCHEMA = "route_slot_verifier_v2"
_COMPLETION_FIELDS = {"target_route", "slot_name", "value", "source_span", "basis"}
_VALID_BASIS = {"verbatim", "semantic_interpretation"}
SLOT_VERIFIER_SYSTEM_PROMPT = (
    "你是网球商城客服系统的通用槽位审校 Agent。只按 route_slot_verifier_v2 输出。"
    "你只能根据当前 user_message，为 immutable_route_plan 已有 candidate_routes 中的空业务槽位补值。"
    "不能修改或新增路由、执行计划、意图、action、risk、urgency 或已有非空槽位。"
    "empty_slot_capabilities 是本轮唯一允许填写的 (target_route, slot_name) 不可变能力清单；"
    "清单外的任何 completion 都必须省略。"
    "每条 completion 必须提供用户原文 source_span 和 basis。无法从当前原文支持时返回空 slot_completions。"
)


def _is_empty_slot(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value == "")


class RouteSlotVerifier:
    def __init__(self, llm: Any, span_recorder: SpanRecorder, timeout_s: float = 30.0):
        self.llm = llm
        self.span_recorder = span_recorder
        self.timeout_s = timeout_s

    def verify(self, message: str, plan: RoutePlan) -> RoutePlan:
        start = time.perf_counter()
        try:
            result = self.llm.structured_json(
                SLOT_VERIFIER_SYSTEM_PROMPT,
                json.dumps(self._payload(message, plan), ensure_ascii=False, sort_keys=True),
                SLOT_VERIFIER_SCHEMA,
                timeout_s=self.timeout_s,
            )
            completions = self._completions_or_error(plan, result)
            verified_plan = self._merge(message, plan, completions)
        except Exception:
            self._record_span(start, success=False)
            raise

        self._record_span(start, success=True)
        return verified_plan

    @staticmethod
    def _payload(message: str, plan: RoutePlan) -> dict[str, Any]:
        return {
            "user_message": message,
            "immutable_route_plan": copy.deepcopy(plan.to_model_output(version=2)),
            "empty_slot_capabilities": [
                {"target_route": route, "slot_name": slot_name}
                for route in plan.candidate_routes
                for slot_name in BUSINESS_SLOT_CONTRACTS
                if not RouteSlotVerifier._has_nonempty_slot(plan, route, slot_name)
            ],
        }

    def _completions_or_error(self, plan: RoutePlan, result: Any) -> list[dict[str, str]]:
        if not isinstance(result, dict) or set(result) != {"slot_completions"}:
            self._schema_error()
        raw_completions = result["slot_completions"]
        if not isinstance(raw_completions, list):
            self._schema_error()

        completions: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        allowed_routes = set(plan.candidate_routes)
        for item in raw_completions:
            if not isinstance(item, dict) or set(item) != _COMPLETION_FIELDS:
                self._schema_error()
            target_route = item["target_route"]
            slot_name = item["slot_name"]
            value = item["value"]
            source_span = item["source_span"]
            basis = item["basis"]
            if not isinstance(target_route, str) or target_route not in allowed_routes:
                self._schema_error()
            if not isinstance(slot_name, str) or slot_name not in BUSINESS_SLOT_CONTRACTS:
                self._schema_error()
            if not isinstance(value, str) or not value:
                self._schema_error()
            if not isinstance(source_span, str) or not source_span:
                self._schema_error()
            if not isinstance(basis, str) or basis not in _VALID_BASIS:
                self._schema_error()
            slot_contract = BUSINESS_SLOT_CONTRACTS[slot_name]
            if value not in slot_contract.get("enum", [value]):
                self._schema_error()
            pair = (target_route, slot_name)
            if pair in seen or self._has_nonempty_slot(plan, target_route, slot_name):
                self._schema_error()
            seen.add(pair)
            completions.append(
                {
                    "target_route": target_route,
                    "slot_name": slot_name,
                    "value": value,
                    "source_span": source_span,
                    "basis": basis,
                }
            )
        return completions

    @staticmethod
    def _has_nonempty_slot(plan: RoutePlan, route: str, slot_name: str) -> bool:
        route_slots = plan.slots_by_route.get(route)
        if isinstance(route_slots, dict) and not _is_empty_slot(route_slots.get(slot_name)):
            return True
        return route == plan.primary_route and not _is_empty_slot(plan.slots.get(slot_name))

    @staticmethod
    def _schema_error() -> None:
        raise LLMClientError("llm_schema_invalid")

    @staticmethod
    def _normalized_text(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).split())

    def _merge(
        self,
        message: str,
        plan: RoutePlan,
        completions: list[dict[str, str]],
    ) -> RoutePlan:
        payload = copy.deepcopy(plan.to_dict())
        completed: list[str] = []
        rejected: list[str] = []
        normalized_message = self._normalized_text(message)

        for completion in completions:
            target_route = completion["target_route"]
            slot_name = completion["slot_name"]
            slot_label = f"{target_route}:{slot_name}"
            normalized_span = self._normalized_text(completion["source_span"])
            source_supported = bool(normalized_span and normalized_span in normalized_message)
            value_supported = completion["basis"] != "verbatim" or (
                self._normalized_text(completion["value"]) in normalized_span
            )
            if not source_supported or not value_supported:
                rejected.append(slot_label)
                continue

            route_slots = payload["slots_by_route"].setdefault(target_route, {})
            if not _is_empty_slot(route_slots.get(slot_name)):
                self._schema_error()
            if target_route == plan.primary_route:
                if not _is_empty_slot(payload["slots"].get(slot_name)):
                    self._schema_error()
                payload["slots"][slot_name] = completion["value"]
            route_slots[slot_name] = completion["value"]
            completed.append(slot_label)

            diagnostics = payload["diagnostics"]
            provenance = diagnostics.setdefault("route_slot_provenance", {})
            route_provenance = provenance.setdefault(target_route, {})
            route_provenance[slot_name] = "llm_slot_verifier_v2"

        diagnostics = payload["diagnostics"]
        diagnostics["slot_verifier_called"] = True
        diagnostics["slot_verifier_allowed_routes"] = list(plan.candidate_routes)
        diagnostics["slot_verifier_completed_slots"] = completed
        diagnostics["slot_verifier_rejected_slots"] = rejected
        diagnostics["slot_verifier_empty_result"] = not completions
        return replace(
            plan,
            slots=payload["slots"],
            slots_by_route=payload["slots_by_route"],
            diagnostics=diagnostics,
        )

    def _record_span(self, start: float, *, success: bool) -> None:
        self.span_recorder.record(
            "route_slot_verifier",
            "workflow",
            int((time.perf_counter() - start) * 1000),
            success=success,
            schema_name=SLOT_VERIFIER_SCHEMA,
        )
