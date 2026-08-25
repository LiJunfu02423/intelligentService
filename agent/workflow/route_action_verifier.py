from __future__ import annotations

import copy
import json
import time
import unicodedata
from dataclasses import replace
from typing import Any

from agent.workflow.route_plan import RoutePlan, VALID_ACTIONS, VALID_RISK_FLAGS
from core.llm_client import LLMClientError
from monitor.span_recorder import SpanRecorder


ACTION_RISK_VERIFIER_SCHEMA = "route_action_verifier_v1"
ESCALATION_RISK_FLAGS = {
    "promise_refund_approval",
    "promise_after_sales_result",
    "privacy_risk",
}
_REVIEW_FIELDS = {"verdict", "action", "risk_flags", "risk_evidence", "reason"}
_RISK_EVIDENCE_FIELDS = {"risk_flag", "source_span", "rationale"}
_VERDICTS = {"accept", "revise"}

ACTION_RISK_VERIFIER_SYSTEM_PROMPT = (
    "你是网球商城客服系统的动作风险复核 Agent。只按 route_action_verifier_v1 输出。"
    "你只能审校 immutable_route_plan 的 action 和 risk_flags，绝不能修改 route、slots、候选路由、执行路由或 urgency。"
    "普通业务办理即使需要后台核验，也不等于本轮必须人工转交。"
    "只有当前用户明确要求越权结果、承诺售后审批结果、直接批准退款，或提出隐私越权时，才可保留 action=handoff。"
    "每个 risk_flag 都必须提供当前 user_message 中逐字摘取的 source_span。"
    "若原动作不成立，用 verdict=revise 给出正确动作；无风险时 risk_flags 与 risk_evidence 均为空数组。"
)


class RouteActionVerifier:
    """LLM-owned semantic review for action/risk escalation decisions."""

    def __init__(self, llm: Any, span_recorder: SpanRecorder, timeout_s: float = 30.0):
        self.llm = llm
        self.span_recorder = span_recorder
        self.timeout_s = timeout_s

    @staticmethod
    def required(plan: RoutePlan) -> bool:
        return bool(
            plan.action == "handoff"
            or plan.primary_route == "human_handoff"
            or set(plan.risk_flags).intersection(ESCALATION_RISK_FLAGS)
            or not bool(plan.diagnostics.get("route_action_consistency", True))
        )

    def verify(self, message: str, plan: RoutePlan) -> RoutePlan:
        start = time.perf_counter()
        try:
            result = self.llm.structured_json(
                ACTION_RISK_VERIFIER_SYSTEM_PROMPT,
                json.dumps(self._payload(message, plan), ensure_ascii=False, sort_keys=True),
                ACTION_RISK_VERIFIER_SCHEMA,
                timeout_s=self.timeout_s,
            )
            review = self._review_or_error(message, plan, result)
            verified_plan = self._merge(plan, review)
        except Exception:
            self._record_span(start, success=False)
            raise

        self._record_span(start, success=True, verdict=review["verdict"])
        return verified_plan

    @staticmethod
    def _payload(message: str, plan: RoutePlan) -> dict[str, Any]:
        signal_sources = plan.diagnostics.get("route_signal_sources", {})
        if not isinstance(signal_sources, dict):
            signal_sources = {}
        diagnostics = {
            signal_name: {
                "action": source.get("action"),
                "risk_flags": list(source.get("risk_flags") or []),
            }
            for signal_name, source in signal_sources.items()
            if signal_name in {"llm", "keyword", "embedding"} and isinstance(source, dict)
        }
        return {
            "user_message": message,
            "immutable_route_plan": copy.deepcopy(plan.to_model_output(version=2)),
            "route_diagnostics": {
                "raw_route_action_consistency": bool(plan.diagnostics.get("route_action_consistency", True)),
                "signal_actions": diagnostics,
            },
        }

    def _review_or_error(self, message: str, plan: RoutePlan, result: Any) -> dict[str, Any]:
        if not isinstance(result, dict) or set(result) != _REVIEW_FIELDS:
            self._schema_error()
        verdict = result["verdict"]
        action = result["action"]
        risk_flags = result["risk_flags"]
        risk_evidence = result["risk_evidence"]
        reason = result["reason"]
        if not isinstance(verdict, str) or verdict not in _VERDICTS:
            self._schema_error()
        if not isinstance(action, str) or action not in VALID_ACTIONS:
            self._schema_error()
        if not isinstance(risk_flags, list) or not all(
            isinstance(flag, str) and flag in VALID_RISK_FLAGS for flag in risk_flags
        ):
            self._schema_error()
        if len(set(risk_flags)) != len(risk_flags):
            self._schema_error()
        if not isinstance(reason, str) or not reason.strip():
            self._schema_error()
        if verdict == "accept" and (action != plan.action or risk_flags != plan.risk_flags):
            self._schema_error()

        evidence_by_flag = self._risk_evidence_or_error(message, risk_flags, risk_evidence)
        if action == "handoff" and not (set(risk_flags) & ESCALATION_RISK_FLAGS):
            self._schema_error()
        if action == "handoff" and not evidence_by_flag:
            self._schema_error()
        if set(risk_flags).intersection(ESCALATION_RISK_FLAGS) and action != "handoff":
            self._schema_error()

        return {
            "verdict": verdict,
            "action": action,
            "risk_flags": risk_flags,
            "reason": reason.strip(),
            "evidence_count": len(evidence_by_flag),
        }

    def _risk_evidence_or_error(
        self,
        message: str,
        risk_flags: list[str],
        risk_evidence: Any,
    ) -> dict[str, dict[str, str]]:
        if not isinstance(risk_evidence, list):
            self._schema_error()
        if len(risk_evidence) != len(risk_flags):
            self._schema_error()
        normalized_message = self._normalized_text(message)
        evidence_by_flag: dict[str, dict[str, str]] = {}
        for item in risk_evidence:
            if not isinstance(item, dict) or set(item) != _RISK_EVIDENCE_FIELDS:
                self._schema_error()
            risk_flag = item["risk_flag"]
            source_span = item["source_span"]
            rationale = item["rationale"]
            if risk_flag not in risk_flags or risk_flag in evidence_by_flag:
                self._schema_error()
            if not isinstance(source_span, str) or not source_span.strip():
                self._schema_error()
            if not isinstance(rationale, str) or not rationale.strip():
                self._schema_error()
            if self._normalized_text(source_span) not in normalized_message:
                self._schema_error()
            evidence_by_flag[risk_flag] = {
                "source_span": source_span.strip(),
                "rationale": rationale.strip(),
            }
        if set(evidence_by_flag) != set(risk_flags):
            self._schema_error()
        return evidence_by_flag

    @staticmethod
    def _normalized_text(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).split())

    @staticmethod
    def _schema_error() -> None:
        raise LLMClientError("llm_schema_invalid")

    @staticmethod
    def _merge(plan: RoutePlan, review: dict[str, Any]) -> RoutePlan:
        diagnostics = dict(plan.diagnostics)
        diagnostics["raw_route_action_consistency"] = bool(diagnostics.get("route_action_consistency", True))
        diagnostics["route_action_consistency"] = True
        diagnostics["action_verifier"] = {
            "called": True,
            "schema_name": ACTION_RISK_VERIFIER_SCHEMA,
            "verdict": review["verdict"],
            "raw_action": plan.action,
            "raw_risk_flags": list(plan.risk_flags),
            "action": review["action"],
            "risk_flags": list(review["risk_flags"]),
            "reason": review["reason"],
            "risk_evidence_count": review["evidence_count"],
        }
        action_proof = {
            "verified": True,
            "schema_name": ACTION_RISK_VERIFIER_SCHEMA,
            "verdict": review["verdict"],
            "handoff_authorized": review["action"] == "handoff",
            "risk_flags": list(review["risk_flags"]),
            "risk_evidence_count": review["evidence_count"],
        }
        return replace(
            plan,
            action=review["action"],
            risk_flags=list(review["risk_flags"]),
            action_proof=action_proof,
            policy_reason=review["reason"],
            handoff_reason=review["reason"] if review["action"] == "handoff" else None,
            diagnostics=diagnostics,
        )

    def _record_span(self, start: float, *, success: bool, verdict: str | None = None) -> None:
        self.span_recorder.record(
            "route_action_verifier",
            "workflow",
            int((time.perf_counter() - start) * 1000),
            success=success,
            schema_name=ACTION_RISK_VERIFIER_SCHEMA,
            verdict=verdict,
        )
