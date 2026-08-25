from __future__ import annotations

import hashlib
import inspect
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from api.schemas import AnswerClaim, ChatResponse, Evidence, ToolResult
from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable
from core.skill_loader import SkillManager
from mcp.knowledge_base import KnowledgeBase
from mcp.tool_manager import MCPToolManager
from memory.memory_manager import MemoryContext
from monitor.span_recorder import SpanRecorder

from agent.workflow.answer_synthesis import AnswerSynthesisInput, LLMAnswerSynthesisAgent
from agent.workflow.answer_artifact import (
    AnswerArtifact,
    AnswerArtifactViolation,
    QualityGateRepairViolation,
    validate_quality_gate_repair,
)
from agent.workflow.answer_claim_verifier import AnswerClaimReview, AnswerClaimVerifier
from agent.workflow.business_agents import BusinessAgentRegistry, BusinessAgentResult
from agent.workflow.handoff_policy import HandoffPolicy
from agent.workflow.quality_gate import QualityGate
from agent.workflow.response_synthesis import format_route_answer
from agent.workflow.route_orchestrator import RouteDecision, RouteOrchestrator
from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import LLMRoutePlanner
from agent.workflow.subgraph_registry import SubgraphRegistry
from monitor.reporting import latency_budget_report


_MAX_QUALITY_GATE_REPAIR_ATTEMPTS = 2


class TennisWorkflowAgent:
    def __init__(
        self,
        llm: BaseLLMClient,
        tool_manager: MCPToolManager,
        span_recorder: SpanRecorder,
        llm_timeout_s: float = 30.0,
        retrieval: KnowledgeBase | None = None,
        skill_manager: SkillManager | None = None,
        subgraph_registry: SubgraphRegistry | None = None,
        business_agent_registry: BusinessAgentRegistry | None = None,
    ):
        self.llm = llm
        self.tool_manager = tool_manager
        self.span_recorder = span_recorder
        self.llm_timeout_s = llm_timeout_s
        self.quality_gate = QualityGate()
        self.answer_claim_verifier = AnswerClaimVerifier(
            llm,
            span_recorder,
            timeout_s=llm_timeout_s,
        )
        self.retrieval = retrieval or KnowledgeBase()
        self.skill_manager = skill_manager
        self.subgraph_registry = subgraph_registry or SubgraphRegistry.default()
        self.route_orchestrator = RouteOrchestrator(self.subgraph_registry)
        self.business_agent_registry = business_agent_registry or BusinessAgentRegistry.default(skill_manager)
        if self.business_agent_registry.skill_manager is None and skill_manager:
            self.business_agent_registry.skill_manager = skill_manager
        if (
            hasattr(self.business_agent_registry, "llm")
            and getattr(self.business_agent_registry, "llm", None) is None
            and _supports_workflow_answer_synthesis(llm)
        ):
            self.business_agent_registry.llm = llm
        if hasattr(self.business_agent_registry, "llm_timeout_s"):
            self.business_agent_registry.llm_timeout_s = llm_timeout_s

    def run(
        self,
        message: str,
        user_id: str,
        session_id: str,
        locale: str = "zh",
        memory_context: MemoryContext | None = None,
        long_term_memory_write_enabled: bool = False,
        profile_write_enabled: bool = False,
    ) -> ChatResponse:
        with self.span_recorder.span("workflow", "workflow"):
            planner = LLMRoutePlanner(
                self.llm,
                self.span_recorder,
                timeout_s=self.llm_timeout_s,
                sop_context="",
            )
            route_plan, route_fallback = planner.plan(message, memory_context=memory_context)
            route_source = planner.last_route_source
            route_error_code = planner.last_route_error_code
            route_signal_sources = route_plan.diagnostics.get("route_signal_sources", {})
            route_signal_scores = route_plan.diagnostics.get("route_signal_scores", {})
            route_signal_breakdown = route_plan.diagnostics.get("route_signal_breakdown", {})
            route_signal_winner = route_plan.diagnostics.get("route_signal_winner")
            route_slot_provenance = route_plan.diagnostics.get("route_slot_provenance", {})
            route_repair_reasons = route_plan.diagnostics.get("route_repair_reasons", [])
            decision = self.route_orchestrator.decide(route_plan)
            slots = dict(decision.slots)
            effective_locale = locale or slots.get("locale", "zh")
            clarification = None
            executed_routes = list(decision.executable_routes)
            retrieved_docs = self._retrieve_for_routes(executed_routes, message)
            retrieval_evidence = self._retrieval_evidence(retrieved_docs)
            retrieval_trace = self._retrieval_trace()
            agent_results_by_route = self._run_business_agents_for_routes(
                executed_routes,
                decision,
                message,
                user_id,
                effective_locale,
                memory_context,
                retrieval_evidence,
            )
            after_sales_review_state = self._after_sales_review_state(
                decision,
                clarification,
                agent_results_by_route,
            )
            tool_results_by_route = {
                route: result.tool_results for route, result in agent_results_by_route.items()
            }
            tool_results = [result for results in tool_results_by_route.values() for result in results]
            if len(executed_routes) > 1:
                answer, handoff = self._synthesize_multi_agent_answer(
                    executed_routes,
                    agent_results_by_route,
                    effective_locale,
                )
            else:
                route = executed_routes[0] if executed_routes else decision.primary_route
                agent_result = agent_results_by_route.get(route)
                answer = agent_result.answer if agent_result else ""
                handoff = agent_result.handoff_required if agent_result else False
                handoff = handoff or decision.handoff_required
            evidence = self._flatten_evidence(tool_results)
            evidence.extend(retrieval_evidence)
            answer_artifact = self._initial_answer_artifact(
                executed_routes=executed_routes,
                decision=decision,
                agent_results_by_route=agent_results_by_route,
                answer=answer,
                handoff_required=handoff,
                locale=effective_locale,
                after_sales_review_state=after_sales_review_state,
                retrieval_evidence=retrieval_evidence,
            )
            self._record_after_sales_intake_event(agent_results_by_route)
            self._record_business_contract_events(agent_results_by_route)
            answer_claims = self._answer_claims(executed_routes, agent_results_by_route)
            claim_review = self._verify_answer_claims(
                answer=answer,
                evidence=evidence,
                claims=answer_claims,
                answer_artifact=answer_artifact,
                decision=decision,
                locale=effective_locale,
            )
            gate = self.quality_gate.check(
                answer,
                evidence,
                effective_locale,
                claims=answer_claims,
                route=answer_artifact.route,
                catalog_resolution=dict(answer_artifact.catalog_resolution),
                review=claim_review,
            )
            gate_trigger_decision = gate.decision
            gate_trigger_reasons = list(gate.blocked_reasons)
            repair_audit: dict[str, object] | None = None
            final_fallback_used = any(result.fallback_used for result in agent_results_by_route.values())
            final_answer_source = (
                "business_agent_exception"
                if final_fallback_used
                else "business_agent"
            )
            handoff_origin = self._handoff_origin(decision, handoff, agent_results_by_route)
            if gate.decision != "allow":
                initial_answer_artifact = answer_artifact
                repair_attempts: list[dict[str, object]] = []
                repair_gate = gate
                repair_review = claim_review
                for repair_attempt in range(1, _MAX_QUALITY_GATE_REPAIR_ATTEMPTS + 1):
                    try:
                        rewritten_answer, rewritten_handoff, rewrite_metadata, rewritten_artifact = (
                            self._rewrite_safe_answer(
                                executed_routes=executed_routes,
                                decision=decision,
                                agent_results_by_route=agent_results_by_route,
                                evidence=evidence,
                                locale=effective_locale,
                                message=message,
                                memory_context=memory_context,
                                # Every attempt starts from the original business artifact.
                                # A failed repair must never widen the next repair's proof scope.
                                answer_artifact=initial_answer_artifact,
                                blocked_reasons=repair_gate.blocked_reasons,
                                review_feedback=repair_review.repair_feedback(),
                                repair_attempt=repair_attempt,
                            )
                        )
                    except LLMServiceUnavailable as exc:
                        raise self._quality_gate_repair_failure(
                            failure=exc,
                            initial_artifact=initial_answer_artifact,
                            initial_claims=answer_claims,
                            initial_reasons=gate_trigger_reasons,
                            repair_attempts=repair_attempts,
                            repair_attempt=repair_attempt,
                            route_diagnostics=self._route_diagnostics(decision, executed_routes),
                        ) from exc
                    rewritten_claims = self._claims_from_metadata(rewrite_metadata)
                    rewritten_claim_review = self._verify_answer_claims(
                        answer=rewritten_answer,
                        evidence=evidence,
                        claims=rewritten_claims,
                        answer_artifact=rewritten_artifact,
                        decision=decision,
                        locale=effective_locale,
                    )
                    rewritten_gate = self.quality_gate.check(
                        rewritten_answer,
                        evidence,
                        effective_locale,
                        claims=rewritten_claims,
                        route=rewritten_artifact.route,
                        catalog_resolution=dict(rewritten_artifact.catalog_resolution),
                        review=rewritten_claim_review,
                    )
                    repair_attempts.append(
                        self._quality_gate_repair_attempt_audit(
                            attempt=repair_attempt,
                            initial_artifact=initial_answer_artifact,
                            repaired_artifact=rewritten_artifact,
                            repaired_claims=rewritten_claims,
                            decision=decision,
                            repair_reasons=list(rewritten_gate.blocked_reasons),
                        )
                    )
                    if rewritten_gate.allowed:
                        answer = rewritten_answer
                        handoff = rewritten_handoff
                        answer_artifact = rewritten_artifact
                        gate = rewritten_gate
                        claim_review = rewritten_claim_review
                        repair_audit = self._quality_gate_repair_audit(
                            initial_artifact=initial_answer_artifact,
                            repaired_artifact=answer_artifact,
                            initial_claims=answer_claims,
                            repaired_claims=rewritten_claims,
                            decision=decision,
                            initial_reasons=gate_trigger_reasons,
                            repair_reasons=list(rewritten_gate.blocked_reasons),
                            repair_attempts=repair_attempts,
                        )
                        break
                    repair_gate = rewritten_gate
                    repair_review = rewritten_claim_review
                else:
                    repair_audit = self._quality_gate_repair_audit(
                        initial_artifact=initial_answer_artifact,
                        repaired_artifact=rewritten_artifact,
                        initial_claims=answer_claims,
                        repaired_claims=rewritten_claims,
                        decision=decision,
                        initial_reasons=gate_trigger_reasons,
                        repair_reasons=list(rewritten_gate.blocked_reasons),
                        repair_attempts=repair_attempts,
                    )
                    raise LLMServiceUnavailable(
                        "quality_gate_repair_failed",
                        metadata={
                            "retryable": False,
                            "failure_kind": "quality_gate_rejected",
                            "quality_gate_reasons": list(rewritten_gate.blocked_reasons),
                            "quality_gate": {
                                "decision": gate_trigger_decision,
                                "reasons": gate_trigger_reasons,
                                "repair": repair_audit,
                            },
                            "quality_gate_repair_audit": repair_audit,
                            "route_diagnostics": self._route_diagnostics(decision, executed_routes),
                        },
                    )
                final_answer_source = "quality_gate_rewrite"
                handoff_origin = self._handoff_origin(decision, handoff, agent_results_by_route)
                final_fallback_used = False
            answer_artifact, locale_contract = self._enforce_final_locale(
                answer_artifact=answer_artifact,
                decision=decision,
                tool_results=tool_results,
                evidence=evidence,
                locale=effective_locale,
                message=message,
            )
            answer = answer_artifact.answer_text
            handoff = answer_artifact.handoff_required
            final_claim_review = claim_review
            locale_claim_review = locale_contract.get("claim_verifier")
            if isinstance(locale_claim_review, dict):
                final_claim_review = AnswerClaimReview(
                    decision=str(locale_claim_review.get("decision") or "allow"),
                    blocked_reasons=list(locale_claim_review.get("blocked_reasons") or []),
                )
            if decision.action == "ask_clarification":
                # The API-level clarification field is user-facing too. Mirror the
                # already validated LLM answer instead of exposing router prose.
                clarification = answer
            if locale_contract["outcome"] == "llm_rewrite":
                final_answer_source = "locale_rewrite"
            elif locale_contract["outcome"] == "localized_fallback":
                final_answer_source = "locale_fallback"
                final_fallback_used = True

        quality_gate_metadata: dict[str, object] = {
            "decision": gate_trigger_decision,
            "final_decision": gate.decision,
            "blocked": gate_trigger_decision != "allow",
            "reasons": gate_trigger_reasons,
            "final_reasons": gate.blocked_reasons,
            "claim_verifier": claim_review.to_dict(),
            "final_claim_verifier": final_claim_review.to_dict(),
        }
        if repair_audit is not None:
            quality_gate_metadata["repair"] = repair_audit
        summary = self.span_recorder.summary()
        latency_budget = latency_budget_report(
            {
                "timings": {"total_ms": summary["total_ms"]},
                "llm_calls": summary["llm_calls"],
                "llm_transport_attempts": summary["llm_transport_attempts"],
                "llm_transport_retry_attempts": summary["llm_transport_retry_attempts"],
            }
        )
        return ChatResponse(
            session_id=session_id,
            answer=answer,
            route=decision.primary_route,
            confidence=decision.confidence,
            clarification=clarification,
            handoff_required=handoff,
            metadata={
                "scope": "tennis_commerce",
                "internal_route": decision.primary_route,
                "quality_gate": quality_gate_metadata,
                "quality_gate_repair_audit": repair_audit,
                "locale_contract": locale_contract,
                "final_answer_source": final_answer_source,
                "final_fallback_used": final_fallback_used,
                "handoff_origin": handoff_origin,
                "timings": {
                    "total_ms": summary["total_ms"],
                    "llm_total_ms": summary["llm_total_ms"],
                    "llm_transport_total_ms": summary["llm_transport_total_ms"],
                    "tool_total_ms": summary["tool_total_ms"],
                },
                "llm_calls": summary["llm_calls"],
                "llm_transport_attempts": summary["llm_transport_attempts"],
                "llm_transport_failed_attempts": summary["llm_transport_failed_attempts"],
                "llm_transport_retry_attempts": summary["llm_transport_retry_attempts"],
                "spans": summary["spans"],
                "latency_budget": latency_budget,
                "slots": slots,
                "slots_by_route": self._slots_by_route(decision),
                "route_fallback": route_fallback,
                "route_source": route_source,
                "route_error_code": route_error_code,
                "route_signal_sources": route_signal_sources,
                "route_signal_scores": route_signal_scores,
                "route_signal_breakdown": route_signal_breakdown,
                "route_signal_winner": route_signal_winner,
                "route_slot_provenance": route_slot_provenance,
                "route_repair_reasons": route_repair_reasons,
                "mixed_intent": decision.mixed_intent,
                "detected_routes": decision.candidate_routes,
                "primary_route": decision.primary_route,
                "executed_routes": executed_routes,
                "route_action": {
                    "action": decision.action,
                    "risk_flags": list(decision.risk_flags or []),
                    "action_proof": dict(decision.action_proof or {}),
                    "blocked_claims": list(decision.blocked_claims or []),
                    "decision_reason": decision.decision_reason,
                    "internal_clarification": decision.internal_clarification,
                    "diagnostics": dict(decision.diagnostics or {}),
                    "execution_contexts": {
                        route: self._execution_context_for_route(decision, route)
                        for route in executed_routes
                    },
                },
                "after_sales_review_state": after_sales_review_state,
                "answer_artifact": answer_artifact.to_dict(),
                "answer_synthesis": self._answer_synthesis_metadata(executed_routes, agent_results_by_route),
                "memory": self._memory_metadata(
                    memory_context,
                    agent_results_by_route,
                    long_term_memory_write_enabled,
                    profile_write_enabled,
                ),
                "skills": self._skill_metadata(agent_results_by_route),
                "retrieval_backend": self.retrieval.backend_name,
                "retrieval": self._retrieval_metadata(
                    retrieved_docs,
                    retrieval_evidence,
                    agent_results_by_route,
                    retrieval_trace,
                ),
                "business_agents": {
                    "executed": [
                        agent_results_by_route[route].metadata()
                        for route in executed_routes
                        if route in agent_results_by_route
                    ]
                },
                "business_agent_stats": self.business_agent_registry.stats_snapshot(),
                "subgraph_stats": self.subgraph_registry.stats_snapshot(),
                "tool_stats": self.tool_manager.get_stats(),
            },
            tool_results=tool_results,
            retrieved_docs=retrieved_docs,
            trace_id=self.span_recorder.trace_id,
        )

    def _run_business_agents_for_routes(
        self,
        routes: list[str],
        decision: RouteDecision,
        message: str,
        user_id: str,
        locale: str,
        memory_context: MemoryContext | None,
        retrieval_evidence: list[Evidence],
    ) -> dict[str, BusinessAgentResult]:
        if not routes:
            return {}

        def run_one(route: str) -> tuple[str, BusinessAgentResult]:
            route_slots = self._slots_for_route(decision, route)
            execution_context = self._execution_context_for_route(decision, route)
            start = time.perf_counter()
            success = True
            try:
                run_kwargs = {
                    "route": route,
                    "slots": route_slots,
                    "tool_manager": self.tool_manager,
                    "message": message,
                    "user_id": user_id,
                    "locale": locale,
                    "memory_context": memory_context,
                }
                if self._registry_accepts_route_action():
                    run_kwargs["action"] = execution_context["action"]
                    run_kwargs["risk_flags"] = execution_context["risk_flags"]
                if self._registry_accepts_action_proof():
                    run_kwargs["action_proof"] = execution_context["action_proof"]
                if self._registry_accepts_retrieval_evidence():
                    run_kwargs["retrieval_evidence"] = retrieval_evidence
                agent_result = self.business_agent_registry.run(**run_kwargs)
                success = agent_result.success
                return route, agent_result
            except LLMServiceUnavailable:
                raise
            except Exception:
                success = False
                raise
            finally:
                latency_ms = int((time.perf_counter() - start) * 1000)
                self.span_recorder.record(
                    "business_agent",
                    "agent",
                    latency_ms,
                    success=success,
                    route=route,
                )

        completed: dict[str, BusinessAgentResult] = {}
        if len(routes) == 1:
            route, result = run_one(routes[0])
            completed[route] = result
        else:
            with ThreadPoolExecutor(max_workers=min(2, len(routes))) as executor:
                futures = {executor.submit(run_one, route): route for route in routes}
                for future in as_completed(futures):
                    route, result = future.result()
                    completed[route] = result

        results: dict[str, BusinessAgentResult] = {}
        for route in routes:
            agent_result = completed[route]
            self.subgraph_registry.record(route, success=agent_result.success, latency_ms=agent_result.latency_ms)
            results[route] = agent_result
        return results

    def _registry_accepts_route_action(self) -> bool:
        try:
            parameters = inspect.signature(self.business_agent_registry.run).parameters
        except (TypeError, ValueError):
            return False
        return "action" in parameters and "risk_flags" in parameters

    def _registry_accepts_retrieval_evidence(self) -> bool:
        try:
            parameters = inspect.signature(self.business_agent_registry.run).parameters
        except (TypeError, ValueError):
            return False
        return "retrieval_evidence" in parameters

    def _registry_accepts_action_proof(self) -> bool:
        try:
            parameters = inspect.signature(self.business_agent_registry.run).parameters
        except (TypeError, ValueError):
            return False
        return "action_proof" in parameters

    @staticmethod
    def _synthesize_multi_agent_answer(
        routes: list[str],
        agent_results_by_route: dict[str, BusinessAgentResult],
        locale: str = "zh",
    ) -> tuple[str, bool]:
        parts: list[str] = []
        handoff_required = False
        for route in routes:
            result = agent_results_by_route.get(route)
            if not result:
                continue
            if TennisWorkflowAgent._is_redundant_product_qa_result(route, result, agent_results_by_route):
                continue
            parts.append(format_route_answer(route, result.answer, locale))
            handoff_required = handoff_required or result.handoff_required
        return "\n".join(parts), handoff_required

    @staticmethod
    def _is_redundant_product_qa_result(
        route: str,
        result: BusinessAgentResult,
        agent_results_by_route: dict[str, BusinessAgentResult],
    ) -> bool:
        if route != "product_qa" or "product_recommendation" not in agent_results_by_route:
            return False
        missing = result.answer_synthesis.get("missing_fields", [])
        if "product_identity" not in missing:
            return False
        recommendation = agent_results_by_route["product_recommendation"]
        return any(
            tool.tool_name == "product_search" and tool.status in {"ok", "not_found"}
            for tool in recommendation.tool_results
        )

    @staticmethod
    def _flatten_evidence(tool_results: list[ToolResult]) -> list[Evidence]:
        return [evidence for result in tool_results for evidence in result.evidence]

    @staticmethod
    def _answer_claims(
        executed_routes: list[str],
        agent_results_by_route: dict[str, BusinessAgentResult],
    ) -> list[AnswerClaim]:
        claims: list[AnswerClaim] = []
        for route in executed_routes:
            result = agent_results_by_route.get(route)
            if not result:
                continue
            claims.extend(TennisWorkflowAgent._claims_from_metadata(result.answer_synthesis))
        return claims

    def _verify_answer_claims(
        self,
        *,
        answer: str,
        evidence: list[Evidence],
        claims: list[AnswerClaim],
        answer_artifact: AnswerArtifact,
        decision: RouteDecision,
        locale: str,
    ) -> AnswerClaimReview:
        try:
            return self.answer_claim_verifier.verify(
                answer=answer,
                evidence=evidence,
                claims=claims,
                route=answer_artifact.route,
                catalog_resolution=dict(answer_artifact.catalog_resolution),
                action=decision.action,
                risk_flags=list(decision.risk_flags or []),
                handoff_required=bool(
                    answer_artifact.handoff_required or decision.handoff_required
                ),
                locale=locale,
                after_sales_review_state=answer_artifact.after_sales_review_state,
                refused_claims=list(answer_artifact.refused_claims),
                missing_fields=list(answer_artifact.missing_fields),
                handoff_reason=answer_artifact.handoff_reason,
            )
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc

    @staticmethod
    def _quality_gate_repair_audit(
        *,
        initial_artifact: AnswerArtifact,
        repaired_artifact: AnswerArtifact,
        initial_claims: list[AnswerClaim],
        repaired_claims: list[AnswerClaim],
        decision: RouteDecision,
        initial_reasons: list[str],
        repair_reasons: list[str],
        repair_attempts: list[dict[str, object]],
    ) -> dict[str, object]:
        latest_attempt = repair_attempts[-1] if repair_attempts else {}
        return {
            "initial_reasons": list(initial_reasons),
            "repair_reasons": list(repair_reasons),
            "initial_claim_digest": TennisWorkflowAgent._claim_proof_digest(
                initial_artifact,
                initial_claims,
            ),
            "repair_claim_digest": TennisWorkflowAgent._claim_proof_digest(
                repaired_artifact,
                repaired_claims,
            ),
            "preserved_evidence_boundary": latest_attempt.get("preserved_evidence_boundary"),
            "preserved_product_boundary": latest_attempt.get("preserved_product_boundary"),
            "preserved_memory_boundary": latest_attempt.get("preserved_memory_boundary"),
            "preserved_action_risk_boundary": latest_attempt.get(
                "preserved_action_risk_boundary"
            ),
            "repair_attempt_count": len(repair_attempts),
            "repair_attempts": [dict(item) for item in repair_attempts],
        }

    @staticmethod
    def _quality_gate_repair_attempt_audit(
        *,
        attempt: int,
        initial_artifact: AnswerArtifact,
        repaired_artifact: AnswerArtifact,
        repaired_claims: list[AnswerClaim],
        decision: RouteDecision,
        repair_reasons: list[str],
    ) -> dict[str, object]:
        allowed_evidence_ids = set(initial_artifact.evidence_ids)
        initial_allowed_product_ids = set(initial_artifact.allowed_product_ids)
        initial_allowed_memory_ids = set(initial_artifact.used_memory_ids)
        repaired_claim_evidence_ids = {
            evidence_id for claim in repaired_claims for evidence_id in claim.evidence_ids
        }
        handoff_floor = bool(decision.handoff_required or initial_artifact.handoff_required)
        return {
            "attempt": attempt,
            "repair_reasons": list(repair_reasons),
            "repair_claim_digest": TennisWorkflowAgent._claim_proof_digest(
                repaired_artifact,
                repaired_claims,
            ),
            "preserved_evidence_boundary": (
                set(repaired_artifact.evidence_ids) <= allowed_evidence_ids
                and repaired_claim_evidence_ids <= allowed_evidence_ids
            ),
            "preserved_product_boundary": (
                set(repaired_artifact.referenced_product_ids)
                <= initial_allowed_product_ids
            ),
            "preserved_memory_boundary": (
                set(repaired_artifact.used_memory_ids)
                <= initial_allowed_memory_ids
            ),
            "preserved_action_risk_boundary": (
                repaired_artifact.route == initial_artifact.route
                and (not handoff_floor or repaired_artifact.handoff_required)
            ),
        }

    @staticmethod
    def _quality_gate_repair_failure(
        *,
        failure: LLMServiceUnavailable,
        initial_artifact: AnswerArtifact,
        initial_claims: list[AnswerClaim],
        initial_reasons: list[str],
        repair_attempts: list[dict[str, object]] | None = None,
        repair_attempt: int = 1,
        route_diagnostics: dict[str, object] | None = None,
    ) -> LLMServiceUnavailable:
        channel_error_code = TennisWorkflowAgent._quality_gate_repair_channel_error_code(failure)
        if channel_error_code is not None:
            return LLMServiceUnavailable(
                channel_error_code,
                metadata={
                    "repair_phase": "quality_gate",
                    "repair_failure_reason": TennisWorkflowAgent._repair_failure_reason(failure),
                    "quality_gate_initial_reasons": list(initial_reasons),
                    "route_diagnostics": dict(route_diagnostics or {}),
                },
            )
        failure_reason = TennisWorkflowAgent._quality_gate_repair_reason(failure)
        repair_proof_digest = TennisWorkflowAgent._repair_proof_digest_from_failure(failure)
        attempts = [dict(item) for item in repair_attempts or []]
        attempts.append(
            {
                "attempt": repair_attempt,
                "repair_reasons": [failure_reason],
                "repair_claim_digest": repair_proof_digest,
                "preserved_evidence_boundary": (
                    False if failure_reason == "quality_gate_repair_evidence_boundary" else None
                ),
                "preserved_product_boundary": (
                    False if failure_reason == "quality_gate_repair_product_boundary" else None
                ),
                "preserved_memory_boundary": (
                    False if failure_reason == "quality_gate_repair_memory_boundary" else None
                ),
                "preserved_action_risk_boundary": (
                    False
                    if failure_reason
                    in {
                        "quality_gate_repair_handoff_escalation",
                        "quality_gate_repair_handoff_downgrade",
                    }
                    else None
                ),
            }
        )
        audit = {
            "initial_reasons": list(initial_reasons),
            "repair_reasons": [failure_reason],
            "initial_claim_digest": TennisWorkflowAgent._claim_proof_digest(
                initial_artifact,
                initial_claims,
            ),
            "repair_claim_digest": repair_proof_digest,
            "repair_proof_digest": repair_proof_digest,
            "preserved_evidence_boundary": (
                False if failure_reason == "quality_gate_repair_evidence_boundary" else None
            ),
            "preserved_product_boundary": (
                False if failure_reason == "quality_gate_repair_product_boundary" else None
            ),
            "preserved_memory_boundary": (
                False if failure_reason == "quality_gate_repair_memory_boundary" else None
            ),
            "preserved_action_risk_boundary": (
                False
                if failure_reason
                in {
                    "quality_gate_repair_handoff_escalation",
                    "quality_gate_repair_handoff_downgrade",
                }
                else None
            ),
            "repair_attempt_count": len(attempts),
            "repair_attempts": attempts,
        }
        return LLMServiceUnavailable(
            "quality_gate_repair_failed",
            metadata={
                "retryable": False,
                "failure_kind": "quality_gate_rejected",
                "quality_gate_reasons": [failure_reason],
                "quality_gate": {
                    "decision": "handoff" if initial_artifact.handoff_required else "rewrite_safe",
                    "reasons": list(initial_reasons),
                    "repair": audit,
                },
                "quality_gate_repair_audit": audit,
                "route_diagnostics": dict(route_diagnostics or {}),
            },
        )

    @staticmethod
    def _route_diagnostics(decision: RouteDecision, executed_routes: list[str]) -> dict[str, object]:
        return {
            "actual_route": decision.primary_route,
            "action": decision.action,
            "executed_routes": list(executed_routes),
            "risk_flags": list(decision.risk_flags or []),
        }

    @staticmethod
    def _quality_gate_repair_reason(failure: LLMServiceUnavailable) -> str:
        raw_reason = TennisWorkflowAgent._repair_failure_reason(failure)
        mapping = {
            "outside_allowed_evidence_ids": "quality_gate_repair_evidence_boundary",
            "quality_gate_repair_evidence_boundary": "quality_gate_repair_evidence_boundary",
            "outside_allowed_product_ids": "quality_gate_repair_product_boundary",
            "quality_gate_repair_product_boundary": "quality_gate_repair_product_boundary",
            "quality_gate_repair_memory_boundary": "quality_gate_repair_memory_boundary",
            "quality_gate_repair_handoff_escalation": "quality_gate_repair_handoff_escalation",
            "quality_gate_repair_handoff_downgrade": "quality_gate_repair_handoff_downgrade",
        }
        return mapping.get(raw_reason, "quality_gate_repair_execution_failed")

    @staticmethod
    def _quality_gate_repair_channel_error_code(failure: LLMServiceUnavailable) -> str | None:
        raw_reason = TennisWorkflowAgent._repair_failure_reason(failure)
        if raw_reason in {
            "quality_gate_repair_evidence_boundary",
            "quality_gate_repair_product_boundary",
            "quality_gate_repair_memory_boundary",
            "quality_gate_repair_handoff_escalation",
        }:
            return None
        channel_codes = {
            "llm_timeout",
            "llm_http_error",
            "llm_api_overloaded",
            "llm_unavailable",
            "llm_circuit_open",
            "llm_schema_invalid",
            "llm_json_parse_failed",
            "llm_structured_tool_call_missing",
            "llm_payload_unsupported",
            "llm_provider_mode_unsupported",
        }
        if raw_reason in channel_codes:
            return raw_reason
        if failure.error_code in channel_codes:
            return failure.error_code
        # A repair response that cannot be parsed into the synthesis contract is
        # provider/model output drift, not evidence-boundary non-compliance.
        if failure.error_code in {
            "quality_gate_rewrite_failed",
            "quality_gate_rewrite_artifact_invalid",
        }:
            return "llm_schema_invalid"
        return None

    @staticmethod
    def _repair_failure_reason(failure: LLMServiceUnavailable) -> str:
        metadata = failure.metadata if isinstance(failure.metadata, dict) else {}
        return str(metadata.get("repair_failure_reason") or failure.error_code or "")

    @staticmethod
    def _repair_proof_digest_from_failure(failure: LLMServiceUnavailable) -> str | None:
        metadata = failure.metadata if isinstance(failure.metadata, dict) else {}
        value = metadata.get("repair_proof_digest")
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
            return value
        return None

    @staticmethod
    def _claim_proof_digest(
        artifact: AnswerArtifact,
        claims: list[AnswerClaim],
    ) -> str:
        claim_rows = sorted(
            {
                (
                    str(claim.claim_type),
                    str(claim.polarity),
                    tuple(sorted({str(item) for item in claim.evidence_ids if item})),
                )
                for claim in claims
            }
        )
        payload = {
            "artifact_evidence_ids": sorted({str(item) for item in artifact.evidence_ids if item}),
            "referenced_product_ids": sorted(
                {str(item) for item in artifact.referenced_product_ids if item}
            ),
            "claims": [
                {
                    "claim_type": claim_type,
                    "polarity": polarity,
                    "evidence_ids": list(evidence_ids),
                }
                for claim_type, polarity, evidence_ids in claim_rows
            ],
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _initial_answer_artifact(
        *,
        executed_routes: list[str],
        decision: RouteDecision,
        agent_results_by_route: dict[str, BusinessAgentResult],
        answer: str,
        handoff_required: bool,
        locale: str,
        after_sales_review_state: str | None,
        retrieval_evidence: list[Evidence] | None = None,
    ) -> AnswerArtifact:
        artifacts: list[AnswerArtifact] = []
        for route in executed_routes:
            result = agent_results_by_route.get(route)
            if not result:
                continue
            if result.answer_artifact:
                artifacts.append(result.answer_artifact)
                continue
            artifacts.append(
                AnswerArtifact.from_business_result(
                    route=route,
                    answer_text=result.answer,
                    handoff_required=result.handoff_required,
                    answer_synthesis=result.answer_synthesis,
                    tool_results=result.tool_results,
                    retrieval_evidence=list(retrieval_evidence or []),
                    catalog_resolution=result.answer_synthesis.get("catalog_resolution", {}),
                    after_sales_review_state=result.after_sales_review_state,
                    locale=locale,
                    source="business_agent_exception" if result.fallback_used else "business_agent",
                )
            )
        if artifacts:
            return AnswerArtifact.compose(
                artifacts,
                route=decision.primary_route,
                answer_text=answer,
                handoff_required=handoff_required,
                locale=locale,
                source="business_agent_exception"
                if any(result.fallback_used for result in agent_results_by_route.values())
                else "business_agent",
                after_sales_review_state=after_sales_review_state,
            )
        return AnswerArtifact(
            route=decision.primary_route,
            answer_text=answer,
            handoff_required=handoff_required,
            source="business_agent",
            after_sales_review_state=after_sales_review_state,
            locale=locale,
        )

    def _record_after_sales_intake_event(
        self,
        agent_results_by_route: dict[str, BusinessAgentResult],
    ) -> None:
        result = agent_results_by_route.get("after_sales")
        if result is None:
            return
        intake = result.answer_synthesis.get("after_sales_intake", {})
        if not isinstance(intake, dict):
            return
        self.span_recorder.record(
            "after_sales_intake",
            "workflow_event",
            0,
            success=result.success,
            review_state=intake.get("review_state"),
            required_next_fields=list(intake.get("required_next_fields") or []),
            handoff_required=bool(intake.get("handoff_required")),
        )

    def _record_business_contract_events(
        self,
        agent_results_by_route: dict[str, BusinessAgentResult],
    ) -> None:
        """Record only contract counts; source content remains outside traces."""
        for route, result in agent_results_by_route.items():
            synthesis = result.answer_synthesis if isinstance(result.answer_synthesis, dict) else {}
            skill_selection = synthesis.get("skill_selection")
            skill_selection = skill_selection if isinstance(skill_selection, dict) else {}
            selections = skill_selection.get("selections")
            injected = skill_selection.get("injected_skill_ids")
            self.span_recorder.record(
                "skill_selection",
                "workflow_event",
                0,
                success=result.success,
                route=route,
                selected_count=len(selections) if isinstance(selections, list) else 0,
                injected_count=len(injected) if isinstance(injected, list) else 0,
            )
            memory_plan = synthesis.get("memory_use_plan")
            memory_plan = memory_plan if isinstance(memory_plan, dict) else {}
            selected_memory_ids = memory_plan.get("selected_memory_ids")
            actual_memory_ids = memory_plan.get("actual_used_memory_ids")
            self.span_recorder.record(
                "memory_use_plan",
                "workflow_event",
                0,
                success=result.success,
                route=route,
                selected_count=len(selected_memory_ids) if isinstance(selected_memory_ids, list) else 0,
                actual_used_count=len(actual_memory_ids) if isinstance(actual_memory_ids, list) else 0,
            )
            obligations = synthesis.get("answer_obligations")
            coverage = synthesis.get("obligation_coverage")
            self.span_recorder.record(
                "answer_obligation_contract",
                "workflow_event",
                0,
                success=result.success,
                route=route,
                required_count=len(obligations) if isinstance(obligations, list) else 0,
                covered_count=len(coverage) if isinstance(coverage, list) else 0,
                repair_used=bool(synthesis.get("repair_used")),
            )

    @staticmethod
    def _claims_from_metadata(metadata: dict[str, object]) -> list[AnswerClaim]:
        raw_claims = metadata.get("claims", []) if isinstance(metadata, dict) else []
        if not isinstance(raw_claims, list):
            return []
        claims: list[AnswerClaim] = []
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            try:
                claims.append(AnswerClaim.model_validate(item))
            except AttributeError:
                claims.append(AnswerClaim.parse_obj(item))
            except Exception:
                continue
        return claims

    def _rewrite_safe_answer(
        self,
        executed_routes: list[str],
        decision: RouteDecision,
        agent_results_by_route: dict[str, BusinessAgentResult],
        evidence: list[Evidence],
        locale: str,
        message: str,
        memory_context: MemoryContext | None,
        answer_artifact: AnswerArtifact,
        blocked_reasons: list[str],
        review_feedback: list[dict[str, str]],
        repair_attempt: int,
    ) -> tuple[str, bool, dict[str, object], AnswerArtifact]:
        del memory_context
        outputs: list[tuple[str, AnswerArtifact, object]] = []
        for route in executed_routes or [decision.primary_route]:
            result = agent_results_by_route.get(route)
            base_artifact = result.answer_artifact if result and result.answer_artifact else answer_artifact
            handoff_decision = self._rewrite_handoff_decision(decision, route, result)
            scoped_evidence = [
                item for item in evidence if item.source_id and item.source_id in set(base_artifact.evidence_ids)
            ]
            synthesis_input = AnswerSynthesisInput(
                user_message=message,
                route=route,
                action=decision.action if route == decision.primary_route else "answer_with_evidence",
                risk_flags=self._rewrite_risk_flags(decision, result),
                slots=self._slots_for_route(decision, route),
                tool_results=result.tool_results if result else [],
                evidence=scoped_evidence,
                memory_items=[
                    {"id": memory_id, "visibility": "safe_to_echo"}
                    for memory_id in base_artifact.used_memory_ids
                ],
                domain_sop=result.sop_context if result else "",
                locale=locale,
                domain_contract={
                    "review_state": base_artifact.after_sales_review_state,
                    "required_slots": list(base_artifact.required_next_fields),
                },
                catalog_resolution=dict(base_artifact.catalog_resolution),
                product_reference_contract=base_artifact.product_reference_contract(),
                handoff_required_floor=handoff_decision.required,
                action_proof=decision.action_proof if route == decision.primary_route else {},
                trusted_risk_flags=result.trusted_tool_risk_flags if result else [],
                recommendation_decision=(
                    dict(result.answer_synthesis.get("recommendation_decision") or {})
                    if result and isinstance(result.answer_synthesis, dict)
                    else {}
                ),
                answer_obligations=base_artifact.answer_obligations,
            )
            try:
                output = LLMAnswerSynthesisAgent(
                    self.llm,
                    timeout_s=self.llm_timeout_s,
                ).rewrite_for_quality_gate(
                    synthesis_input,
                    original_answer=base_artifact.answer_text,
                    blocked_reasons=blocked_reasons,
                    review_feedback=review_feedback,
                    repair_attempt=repair_attempt,
                    repair_artifact=base_artifact,
                )
                validate_quality_gate_repair(
                    base_artifact,
                    output,
                    handoff_required_floor=handoff_decision.required,
                    allowed_memory_ids=base_artifact.used_memory_ids,
                )
                rewritten_artifact = base_artifact.with_synthesis_output(
                    output,
                    source="quality_gate_rewrite",
                    locale=locale,
                    preserve_referenced_product_ids=True,
                    handoff_required=handoff_decision.required,
                    handoff_reason=(
                        handoff_decision.reason
                        if handoff_decision.required
                        else None
                    ),
                )
            except AnswerArtifactViolation as exc:
                failure_metadata: dict[str, object] = {"repair_failure_reason": str(exc)}
                if isinstance(exc, QualityGateRepairViolation):
                    failure_metadata["repair_proof_digest"] = exc.repair_proof_digest
                raise LLMServiceUnavailable(
                    "quality_gate_rewrite_artifact_invalid",
                    metadata=failure_metadata,
                ) from exc
            except (LLMClientError, ValueError, KeyError, TypeError) as exc:
                raise LLMServiceUnavailable(
                    "quality_gate_rewrite_failed",
                    metadata={"repair_failure_reason": str(exc)},
                ) from exc
            outputs.append((route, rewritten_artifact, handoff_decision))
        if len(outputs) == 1:
            _, rewritten_artifact, handoff_decision = outputs[0]
            handoff_required = handoff_decision.required
            rewritten_artifact = rewritten_artifact.with_controlled_answer(
                rewritten_artifact.answer_text,
                source=rewritten_artifact.source,
                handoff_required=handoff_required,
                locale=locale,
            )
            return (
                rewritten_artifact.answer_text,
                handoff_required,
                self._artifact_synthesis_metadata(rewritten_artifact),
                rewritten_artifact,
            )
        answer = "\n".join(
            format_route_answer(route, rewritten_artifact.answer_text, locale)
            for route, rewritten_artifact, _ in outputs
        )
        handoff_decisions = [item[2] for item in outputs]
        handoff_required = any(item.required for item in handoff_decisions)
        handoff_reason = next(
            (item.reason for item in handoff_decisions if item.required),
            None,
        )
        rewritten_artifact = AnswerArtifact.compose(
            [artifact for _, artifact, _ in outputs],
            route=decision.primary_route,
            answer_text=answer,
            handoff_required=handoff_required,
            locale=locale,
            source="quality_gate_rewrite",
            handoff_reason=handoff_reason,
        )
        return (
            rewritten_artifact.answer_text,
            handoff_required,
            self._artifact_synthesis_metadata(rewritten_artifact),
            rewritten_artifact,
        )

    @staticmethod
    def _rewrite_risk_flags(
        decision: RouteDecision,
        result: BusinessAgentResult | None,
    ) -> list[str]:
        risk_flags = list(decision.risk_flags or [])
        if result:
            for flag in result.policy_risk_flags:
                if flag not in risk_flags:
                    risk_flags.append(flag)
        return risk_flags

    @staticmethod
    def _rewrite_handoff_decision(
        decision: RouteDecision,
        route: str,
        result: BusinessAgentResult | None,
    ):
        risk_flags = TennisWorkflowAgent._rewrite_risk_flags(decision, result)
        return HandoffPolicy.decide(
            route=route,
            action=decision.action if route == decision.primary_route else "answer_with_evidence",
            risk_flags=risk_flags,
            handoff_required_floor=bool(result and result.after_sales_review_state == "human_handoff"),
            urgency=decision.urgency,
            action_proof=decision.action_proof if route == decision.primary_route else None,
            trusted_risk_flags=result.trusted_tool_risk_flags if result else [],
        )

    def _enforce_final_locale(
        self,
        *,
        answer_artifact: AnswerArtifact,
        decision: RouteDecision,
        tool_results: list[ToolResult],
        evidence: list[Evidence],
        locale: str,
        message: str,
    ) -> tuple[AnswerArtifact, dict[str, object]]:
        if _answer_matches_locale(answer_artifact.answer_text, locale):
            return answer_artifact, {
                "expected_locale": locale,
                "initial_match": True,
                "outcome": "pass",
            }

        artifact_payload = answer_artifact.to_dict()
        synthesis_input = AnswerSynthesisInput(
            user_message=message,
            route=answer_artifact.route,
            action=decision.action,
            risk_flags=list(decision.risk_flags or []),
            slots=dict(decision.slots),
            tool_results=tool_results,
            evidence=evidence,
            memory_items=[
                {"id": memory_id, "visibility": "safe_to_echo"}
                for memory_id in answer_artifact.used_memory_ids
            ],
            domain_sop="",
            locale=locale,
            domain_contract={
                "review_state": answer_artifact.after_sales_review_state,
                "required_slots": list(answer_artifact.required_next_fields),
            },
            catalog_resolution=artifact_payload["catalog_resolution"],
            product_reference_contract=answer_artifact.product_reference_contract(),
            handoff_required_floor=answer_artifact.handoff_required,
            answer_obligations=answer_artifact.answer_obligations,
        )
        try:
            rewritten = LLMAnswerSynthesisAgent(self.llm, timeout_s=self.llm_timeout_s).rewrite_for_locale(
                synthesis_input,
                answer_artifact.answer_text,
            )
            rewritten_artifact = answer_artifact.with_synthesis_output(
                rewritten,
                source="locale_rewrite",
                locale=locale,
            )
        except (LLMClientError, ValueError, KeyError, TypeError, AnswerArtifactViolation):
            rewritten = None
            rewritten_artifact = None
        if rewritten and rewritten_artifact and _answer_matches_locale(rewritten_artifact.answer_text, locale):
            claim_review = self._verify_answer_claims(
                answer=rewritten_artifact.answer_text,
                evidence=evidence,
                claims=rewritten.claims,
                answer_artifact=rewritten_artifact,
                decision=decision,
                locale=locale,
            )
            gate = self.quality_gate.check(
                rewritten_artifact.answer_text,
                evidence,
                locale,
                claims=rewritten.claims,
                route=rewritten_artifact.route,
                catalog_resolution=dict(rewritten_artifact.catalog_resolution),
                review=claim_review,
            )
            if gate.allowed:
                return rewritten_artifact, {
                    "expected_locale": locale,
                    "initial_match": False,
                    "outcome": "llm_rewrite",
                    "claim_verifier": claim_review.to_dict(),
                }

        raise LLMServiceUnavailable("locale_rewrite_failed")

    @staticmethod
    def _artifact_synthesis_metadata(answer_artifact: AnswerArtifact) -> dict[str, object]:
        payload = answer_artifact.to_dict()
        return {
            "fallback_used": answer_artifact.source == "quality_gate_artifact_fallback",
            "error_code": None,
            "handoff_reason": answer_artifact.handoff_reason,
            "used_evidence_ids": list(answer_artifact.evidence_ids),
            "used_memory_ids": list(answer_artifact.used_memory_ids),
            "refused_claims": list(answer_artifact.refused_claims),
            "missing_fields": list(answer_artifact.missing_fields),
            "referenced_product_ids": list(answer_artifact.referenced_product_ids),
            "claims": payload["claims"],
        }

    @staticmethod
    def _handoff_origin(
        decision: RouteDecision,
        handoff_required: bool,
        agent_results_by_route: dict[str, BusinessAgentResult],
    ) -> str | None:
        after_sales = agent_results_by_route.get("after_sales")
        if after_sales and after_sales.after_sales_review_state == "human_handoff":
            return "after_sales_contract"
        if decision.handoff_required:
            return "route_decision"
        if handoff_required or any(result.handoff_required for result in agent_results_by_route.values()):
            return "answer_synthesis"
        return None

    @staticmethod
    def _after_sales_review_state(
        decision: RouteDecision,
        clarification: str | None,
        agent_results_by_route: dict[str, BusinessAgentResult],
    ) -> str | None:
        result = agent_results_by_route.get("after_sales")
        if result and result.after_sales_review_state:
            return result.after_sales_review_state
        if decision.primary_route != "after_sales":
            return None
        if decision.handoff_required:
            return "human_handoff"
        if clarification:
            return "collecting_details"
        return "policy_response"

    def _retrieve(self, route: str, message: str) -> list[dict]:
        if route in {"product_qa", "product_recommendation"}:
            with self.span_recorder.span("retrieval", "retrieval"):
                return self.retrieval.search(message, filters={"doc_type": "product_fact"}, min_score=0.05)
        if route in {"after_sales", "human_handoff"}:
            with self.span_recorder.span("retrieval", "retrieval"):
                return self.retrieval.search(message, filters={"doc_type": "policy"}, min_score=0.05)
        return []

    def _retrieve_for_routes(self, routes: list[str], message: str) -> list[dict]:
        docs: list[dict] = []
        seen: set[str] = set()
        for route in routes:
            for doc in self._retrieve(route, message):
                doc_id = str(doc.get("doc_id") or doc.get("id") or doc.get("source") or doc)
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                docs.append(doc)
        return docs

    def _retrieval_evidence(self, docs: list[dict]) -> list[Evidence]:
        evidence = []
        for doc in docs:
            item = self.retrieval.to_evidence(doc)
            if item:
                evidence.append(item)
        return evidence

    @staticmethod
    def _retrieval_metadata(
        docs: list[dict],
        evidence: list[Evidence],
        agent_results_by_route: dict[str, BusinessAgentResult],
        trace: dict[str, Any] | None,
    ) -> dict:
        used_evidence_ids: list[str] = []
        for result in agent_results_by_route.values():
            for source_id in result.answer_synthesis.get("used_evidence_ids", []):
                if source_id not in used_evidence_ids:
                    used_evidence_ids.append(source_id)
        retrieval_evidence_ids = [item.source_id for item in evidence]
        return {
            "document_ids": [str(doc.get("doc_id") or doc.get("id") or "") for doc in docs],
            "evidence_ids": retrieval_evidence_ids,
            "synthesis_used_evidence_ids": [
                source_id for source_id in used_evidence_ids if source_id in retrieval_evidence_ids
            ],
            "trace": trace,
        }

    def _retrieval_trace(self) -> dict[str, Any] | None:
        trace = getattr(self.retrieval, "last_trace", None)
        if trace is None or not hasattr(trace, "to_dict"):
            return None
        payload = trace.to_dict()
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _slots_by_route(decision: RouteDecision) -> dict[str, dict]:
        return {
            route: TennisWorkflowAgent._slots_for_route(decision, route)
            for route in decision.candidate_routes
        }

    @staticmethod
    def _slots_for_route(decision: RouteDecision, route: str) -> dict:
        route_slots = decision.slots_by_route.get(route)
        if isinstance(route_slots, dict):
            return dict(route_slots)
        return dict(decision.slots) if route == decision.primary_route else {}

    @staticmethod
    def _execution_context_for_route(decision: RouteDecision, route: str) -> dict[str, object]:
        """Keep a primary intent's control action from contaminating another intent.

        `RoutePlan.action` and `RoutePlan.risk_flags` describe the primary
        business intent. A secondary route is executable only after the LLM has
        supplied an independent intent unit or route-specific structured slot;
        it therefore receives its normal evidence-bound action. Per-intent
        actions/risk flags will require an explicit RoutePlan schema extension
        before they can safely be propagated to secondary routes.
        """
        if route == decision.primary_route:
            return {
                "action": decision.action,
                "risk_flags": list(decision.risk_flags or []),
                "action_proof": dict(decision.action_proof or {}),
            }
        return {
            "action": "answer_with_evidence",
            "risk_flags": [],
            "action_proof": {},
        }

    @staticmethod
    def _memory_metadata(
        memory_context: MemoryContext | None,
        agent_results_by_route: dict[str, BusinessAgentResult],
        long_term_memory_write_enabled: bool,
        profile_write_enabled: bool,
    ) -> dict[str, Any]:
        metadata = (memory_context or MemoryContext()).stats(
            profile_write_enabled=profile_write_enabled,
            long_term_memory_write_enabled=long_term_memory_write_enabled,
        )
        used_memory_ids: list[str] = []
        for result in agent_results_by_route.values():
            for item in result.answer_synthesis.get("used_memory_ids", []):
                if item not in used_memory_ids:
                    used_memory_ids.append(item)
        metadata["synthesis_used"] = any(result.memory_used for result in agent_results_by_route.values()) or bool(used_memory_ids)
        metadata["used_memory_ids_count"] = len(used_memory_ids)
        return metadata

    @staticmethod
    def _skill_metadata(agent_results_by_route: dict[str, BusinessAgentResult]) -> dict[str, Any]:
        matched: list[str] = []
        by_route: dict[str, Any] = {}
        for route, result in agent_results_by_route.items():
            for skill_id in result.matched_skills:
                if skill_id not in matched:
                    matched.append(skill_id)
            by_route[route] = {
                "matched": list(result.matched_skills),
                "selection": dict(result.answer_synthesis.get("skill_selection") or {}),
            }
        return {"matched": matched, "by_route": by_route}

    @staticmethod
    def _answer_synthesis_metadata(
        executed_routes: list[str],
        agent_results_by_route: dict[str, BusinessAgentResult],
    ) -> dict[str, Any]:
        by_route = {
            route: dict(agent_results_by_route[route].answer_synthesis)
            for route in executed_routes
            if route in agent_results_by_route
        }
        used_evidence_ids: list[str] = []
        used_memory_ids: list[str] = []
        refused_claims: list[str] = []
        for metadata in by_route.values():
            for target, key in [
                (used_evidence_ids, "used_evidence_ids"),
                (used_memory_ids, "used_memory_ids"),
                (refused_claims, "refused_claims"),
            ]:
                for item in metadata.get(key, []):
                    if item not in target:
                        target.append(item)
        return {
            "fallback_used": any(metadata.get("fallback_used") for metadata in by_route.values()),
            "by_route": by_route,
            "used_evidence_ids": used_evidence_ids,
            "used_memory_ids": used_memory_ids,
            "refused_claims": refused_claims,
        }


def _supports_workflow_answer_synthesis(llm: BaseLLMClient) -> bool:
    return callable(getattr(llm, "structured_json", None))


def _unique_strings(values):
    return list(dict.fromkeys(str(value) for value in values if value))


def _answer_matches_locale(answer: str, locale: str) -> bool:
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", answer))
    latin_count = len(re.findall(r"[A-Za-z]", answer))
    if locale == "en":
        return cjk_count == 0
    return not (latin_count >= 12 and cjk_count == 0)
