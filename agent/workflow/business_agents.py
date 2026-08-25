from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from api.schemas import Evidence, ToolResult
from agent.workflow.after_sales_contract import decide_after_sales_intake, get_after_sales_contract
from agent.workflow.domain_agent_specs import DomainAgentSpec, DomainAgentSpecRegistry
from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable
from core.skill_loader import SkillManager
from memory.memory_manager import MemoryContext
from mcp.tool_manager import MCPToolManager

from agent.subgraphs import after_sales, order_status, product_qa, product_recommendation
from agent.workflow.answer_synthesis import EvidenceConstrainedAnswerSynthesisAgent
from agent.workflow.answer_artifact import AnswerArtifact, AnswerArtifactViolation
from agent.workflow.answer_obligations import build_answer_obligations
from agent.workflow.agent_pool import AgentPool
from agent.workflow.budget_evaluation import (
    UNVERIFIED,
    evaluate_budget,
)
from agent.workflow.catalog_resolution import resolve_catalog_resolution
from agent.workflow.handoff_policy import HandoffPolicy
from agent.workflow.product_reranker import ProductCandidateReranker
from agent.workflow.recommendation_decision import RecommendationDecisionAgent
from agent.workflow.skill_selector import SkillSelector
from agent.workflow.route_plan import VALID_ROUTES
from agent.workflow.slot_normalizer import normalize_slots_for_route
from memory.memory_use_planner import MemoryUsePlanner


AgentHandler = Callable[[dict[str, Any], MCPToolManager, str, str], list[ToolResult]]
SUCCESS_STATUSES = {"ok", "not_found", "forbidden"}
DEFAULT_BUILTIN_AGENT_MAX_CONCURRENCY = 32


@dataclass(frozen=True)
class SlotValidationResult:
    valid: bool
    missing_slots: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "missing_slots": list(self.missing_slots),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ToolCallPlan:
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


class BaseDomainAgent:
    route = ""

    def __init__(self, spec: DomainAgentSpec):
        self.spec = spec

    def validate_slots(
        self,
        slots: dict[str, Any],
        message: str,
        memory_context: MemoryContext | None,
    ) -> SlotValidationResult:
        return SlotValidationResult(valid=True)

    def plan_tools(
        self,
        slots: dict[str, Any],
        action: str,
        risk_flags: list[str],
        message: str,
    ) -> list[ToolCallPlan]:
        return []

    def run_tools(self, tool_manager: MCPToolManager, plans: list[ToolCallPlan]) -> list[ToolResult]:
        return [tool_manager.call(plan.tool_name, plan.arguments) for plan in plans if plan.tool_name in self.spec.allowed_tools]


class ProductRecommendationAgent(BaseDomainAgent):
    route = "product_recommendation"

    def validate_slots(self, slots, message, memory_context) -> SlotValidationResult:
        missing = [slot for slot in ["category"] if not slots.get(slot)]
        return SlotValidationResult(not missing, missing, "missing recommendation slots" if missing else "")

    def plan_tools(self, slots, action, risk_flags, message) -> list[ToolCallPlan]:
        return [
            ToolCallPlan(
                "product_search",
                {
                    "query": message,
                    "category": slots.get("category"),
                    "brand": slots.get("brand"),
                    "skill_level": slots.get("skill_level"),
                    "budget": slots.get("budget"),
                    "budget_currency": slots.get("budget_currency"),
                },
            ),
            ToolCallPlan("price_lookup", {}),
            ToolCallPlan("inventory_lookup", {}),
        ]

    def run_tools(self, tool_manager: MCPToolManager, plans: list[ToolCallPlan]) -> list[ToolResult]:
        if not plans:
            return []
        search_args = plans[0].arguments
        slots = {
            "category": search_args.get("category"),
            "brand": search_args.get("brand"),
            "budget": search_args.get("budget"),
            "budget_currency": search_args.get("budget_currency"),
            "skill_level": search_args.get("skill_level"),
        }
        return product_recommendation.run(slots, tool_manager, str(search_args.get("query", "")))


class ProductQAAgent(BaseDomainAgent):
    route = "product_qa"

    def validate_slots(self, slots, message, memory_context) -> SlotValidationResult:
        valid = bool(slots.get("category") or slots.get("brand") or slots.get("product_name"))
        return SlotValidationResult(valid, [] if valid else ["category"], "missing product identifier" if not valid else "")

    def plan_tools(self, slots, action, risk_flags, message) -> list[ToolCallPlan]:
        plans = [
            ToolCallPlan(
                "product_search",
                {
                    "query": message,
                    "category": slots.get("category"),
                    "brand": slots.get("brand"),
                    "skill_level": slots.get("skill_level"),
                },
            )
        ]
        if "fabricate_inventory" in risk_flags or _asks_inventory(message):
            plans.append(ToolCallPlan("inventory_lookup", {}))
        if "fabricate_price" in risk_flags or _asks_price(message):
            plans.append(ToolCallPlan("price_lookup", {}))
        return plans

    def run_tools(self, tool_manager: MCPToolManager, plans: list[ToolCallPlan]) -> list[ToolResult]:
        if not plans:
            return []
        results = [tool_manager.call(plans[0].tool_name, plans[0].arguments)]
        entity_match = results[0].data.get("entity_match", {})
        selected_product_id = (
            entity_match.get("selected_product_id")
            if isinstance(entity_match, dict) and entity_match.get("kind") == "exact"
            else None
        )
        results[0].data["selected_product_id"] = selected_product_id
        for plan in plans[1:]:
            if selected_product_id:
                results.append(tool_manager.call(plan.tool_name, {"product_id": selected_product_id}))
        return results


class OrderStatusAgent(BaseDomainAgent):
    route = "order_status"

    def validate_slots(self, slots, message, memory_context) -> SlotValidationResult:
        missing = [] if slots.get("order_id") else ["order_id"]
        return SlotValidationResult(not missing, missing, "missing order_id" if missing else "")

    def plan_tools(self, slots, action, risk_flags, message) -> list[ToolCallPlan]:
        if action == "ask_clarification" or not slots.get("order_id"):
            return []
        plans = [ToolCallPlan("order_status_lookup", {"order_id": slots.get("order_id")})]
        if _asks_logistics(message):
            plans.append(ToolCallPlan("logistics_lookup", {"order_id": slots.get("order_id")}))
        return plans

    def run_tools(self, tool_manager: MCPToolManager, plans: list[ToolCallPlan]) -> list[ToolResult]:
        return [tool_manager.call(plan.tool_name, plan.arguments) for plan in plans]


class AfterSalesAgent(BaseDomainAgent):
    route = "after_sales"

    def validate_slots(self, slots, message, memory_context) -> SlotValidationResult:
        slots = normalize_slots_for_route(self.route, slots)
        contract = get_after_sales_contract(slots.get("issue_type"))
        if contract is None:
            return SlotValidationResult(False, ["issue_type"], "missing or unsupported issue_type")
        missing = contract.missing_slots(slots)
        return SlotValidationResult(not missing, missing, "missing after-sales slots" if missing else "")

    def plan_tools(self, slots, action, risk_flags, message) -> list[ToolCallPlan]:
        slots = normalize_slots_for_route(self.route, slots)
        contract = get_after_sales_contract(slots.get("issue_type"))
        if contract is None:
            return []
        plans = [ToolCallPlan("policy_lookup", {"issue_type": contract.policy_issue_type})]
        if slots.get("order_id") and "order_status_lookup" in contract.allowed_tools:
            plans.append(ToolCallPlan("order_status_lookup", {"order_id": slots["order_id"]}))
        if slots.get("order_id") and "logistics_lookup" in contract.allowed_tools:
            plans.append(ToolCallPlan("logistics_lookup", {"order_id": slots["order_id"]}))
        return plans


class HumanHandoffAgent(BaseDomainAgent):
    route = "human_handoff"


class GeneralChatAgent(BaseDomainAgent):
    route = "general_chat"


class OutOfScopeAgent(BaseDomainAgent):
    route = "out_of_scope"


@dataclass(frozen=True)
class BusinessAgentResult:
    route: str
    answer: str
    handoff_required: bool
    tool_results: list[ToolResult] = field(default_factory=list)
    success: bool = True
    latency_ms: int = 0
    fallback_used: bool = False
    error_code: str | None = None
    matched_skills: list[str] = field(default_factory=list)
    sop_context: str = ""
    memory_used: bool = False
    strategy_name: str = ""
    tone: str = ""
    allowed_tools: tuple[str, ...] = field(default_factory=tuple)
    clarification_rule: str = ""
    answer_synthesis: dict[str, Any] = field(default_factory=dict)
    slot_validation: dict[str, Any] = field(default_factory=dict)
    tool_plan: list[str] = field(default_factory=list)
    policy_risk_flags: list[str] = field(default_factory=list)
    trusted_tool_risk_flags: list[str] = field(default_factory=list)
    after_sales_review_state: str | None = None
    answer_artifact: AnswerArtifact | None = None
    agent_id: str | None = None
    attempted_agent_ids: list[str] = field(default_factory=list)

    def metadata(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "success": self.success,
            "latency_ms": self.latency_ms,
            "fallback_used": self.fallback_used,
            "error_code": self.error_code,
            "matched_skills": list(self.matched_skills),
            "memory_used": self.memory_used,
            "strategy_name": self.strategy_name,
            "tone": self.tone,
            "allowed_tools": list(self.allowed_tools),
            "clarification_rule": self.clarification_rule,
            "tool_names": [item.tool_name for item in self.tool_results],
            "answer_synthesis": dict(self.answer_synthesis),
            "slot_validation": dict(self.slot_validation),
            "tool_plan": list(self.tool_plan),
            "policy_risk_flags": list(self.policy_risk_flags),
            "trusted_tool_risk_flags": list(self.trusted_tool_risk_flags),
            "after_sales_review_state": self.after_sales_review_state,
            "answer_artifact": self.answer_artifact.to_dict() if self.answer_artifact else None,
            "agent_id": self.agent_id,
            "attempted_agent_ids": list(self.attempted_agent_ids),
        }


@dataclass
class BusinessAgentStats:
    total: int = 0
    success: int = 0
    fallback: int = 0
    total_ms: int = 0
    consecutive_fails: int = 0

    @property
    def success_rate(self) -> float:
        if self.total <= 0:
            return 1.0
        return self.success / self.total

    @property
    def avg_ms(self) -> float:
        if self.total <= 0:
            return 0.0
        return self.total_ms / self.total

    def routing_score(self) -> float:
        latency_score = max(0.0, 1.0 - (self.avg_ms / 5000.0))
        failure_penalty = max(0.0, 1.0 - min(self.consecutive_fails, 5) * 0.12)
        fallback_penalty = max(0.0, 1.0 - min(self.fallback, 5) * 0.08)
        return (self.success_rate * 0.7 + latency_score * 0.3) * failure_penalty * fallback_penalty

    def record(self, success: bool, latency_ms: int, fallback_used: bool = False) -> None:
        self.total += 1
        self.total_ms += max(0, int(latency_ms))
        if success:
            self.success += 1
            self.consecutive_fails = 0
        else:
            self.consecutive_fails += 1
        if fallback_used:
            self.fallback += 1

    def snapshot(self) -> dict[str, float | int]:
        return {
            "total": self.total,
            "success": self.success,
            "fallback": self.fallback,
            "success_rate": self.success_rate,
            "avg_ms": self.avg_ms,
            "consecutive_fails": self.consecutive_fails,
            "routing_score": self.routing_score(),
        }


@dataclass
class BusinessAgent:
    route: str
    handler: AgentHandler
    spec: DomainAgentSpec | None = None
    domain_agent: BaseDomainAgent | None = None

    def handle(
        self,
        slots: dict[str, Any],
        tool_manager: MCPToolManager,
        message: str,
        user_id: str,
        locale: str = "zh",
        skill_manager: SkillManager | None = None,
        memory_context: MemoryContext | None = None,
        llm: BaseLLMClient | None = None,
        llm_timeout_s: float = 30.0,
        action: str = "answer_with_evidence",
        risk_flags: list[str] | None = None,
        action_proof: dict[str, Any] | None = None,
        retrieval_evidence: list[Evidence] | None = None,
    ) -> BusinessAgentResult:
        start = time.perf_counter()
        spec = self.spec or DomainAgentSpecRegistry.default().get(self.route)
        skill_context = ""
        sop_context = ""
        matched_skills: list[str] = []
        skill_selection: dict[str, Any] = {"selections": [], "injected_skill_ids": []}
        memory_items: list[dict[str, Any]] = []
        memory_plan: dict[str, Any] = {
            "selected_memory_ids": [],
            "actual_used_memory_ids": [],
            "reason": "no_safe_memory_candidates",
        }
        memory_used = False
        try:
            slots = normalize_slots_for_route(self.route, slots)
            if skill_manager is not None:
                skill_candidates = skill_manager.candidate_manifest(route=self.route)
                if skill_candidates:
                    if llm is None:
                        raise LLMServiceUnavailable("skill_selection_requires_llm")
                    selected_skills = SkillSelector(llm, timeout_s=llm_timeout_s).select(
                        route=self.route,
                        message=message,
                        candidates=skill_candidates,
                    )
                    matched_skills = [selection.skill_id for selection in selected_skills.selections]
                    injected_skill_ids = [
                        selection.skill_id
                        for selection in selected_skills.selections
                        if selection.scope in {"answer_synthesis", "both"}
                    ]
                    skill_context = skill_manager.render_selected(injected_skill_ids)
                    version_by_id = {
                        str(candidate["skill_id"]): str(candidate["version"])
                        for candidate in skill_candidates
                    }
                    skill_selection = {
                        "selections": [
                            {**selection.to_dict(), "version": version_by_id[selection.skill_id]}
                            for selection in selected_skills.selections
                        ],
                        "injected_skill_ids": injected_skill_ids,
                    }
            sop_context = spec.compose_sop_context(skill_context) if spec else skill_context

            intake_decision = (
                decide_after_sales_intake(
                    slots,
                    action=action,
                    risk_flags=list(risk_flags or []),
                    action_proof=action_proof,
                )
                if self.route == "after_sales"
                else None
            )
            domain_contract = intake_decision.contract if intake_decision else None
            if domain_contract is not None:
                sop_context = f"{sop_context}\n\n{domain_contract.sop}"
            slot_validation = SlotValidationResult(valid=True)
            tool_plan: list[ToolCallPlan] = []
            if self.domain_agent:
                slot_validation = self.domain_agent.validate_slots(slots, message, memory_context)
                if self.route == "after_sales" and intake_decision is not None:
                    action_missing = list(intake_decision.required_next_fields)
                    if action_missing:
                        slot_validation = SlotValidationResult(
                            valid=False,
                            missing_slots=action_missing,
                            reason="missing after-sales slots",
                        )
                # `ask_clarification` is an LLM-selected control action. Do not
                # perform speculative lookups before the answer synthesis Agent
                # asks the user for the information it needs.
                if slot_validation.valid and action != "ask_clarification":
                    tool_plan = self.domain_agent.plan_tools(slots, action, risk_flags or [], message)
                if self.route in {"order_status", "after_sales"}:
                    tool_plan = [
                        ToolCallPlan(plan.tool_name, {**plan.arguments, "user_id": user_id})
                        for plan in tool_plan
                        if plan.tool_name in {"order_status_lookup", "logistics_lookup"}
                    ] + [
                        plan
                        for plan in tool_plan
                        if plan.tool_name not in {"order_status_lookup", "logistics_lookup"}
                    ]
                tool_results = self.domain_agent.run_tools(tool_manager, tool_plan) if slot_validation.valid else []
            else:
                tool_results = self.handler(slots, tool_manager, message, user_id)
            candidate_rerank = _empty_candidate_rerank()
            if self.route == "product_recommendation" and slot_validation.valid:
                tool_results, candidate_rerank = _finalize_recommendation_candidates(
                    tool_results=tool_results,
                    slots=slots,
                    tool_manager=tool_manager,
                    message=message,
                    llm=llm,
                    llm_timeout_s=llm_timeout_s,
                )
            trusted_tool_risk_flags = HandoffPolicy.risk_flags_from_tool_results(tool_results)
            effective_risk_flags = _merge_risk_flags(risk_flags or [], trusted_tool_risk_flags)
            if self.route == "after_sales":
                intake_decision = decide_after_sales_intake(
                    slots,
                    action=action,
                    risk_flags=effective_risk_flags,
                    action_proof=action_proof,
                )
                domain_contract = intake_decision.contract
            synthesis_action = "ask_clarification" if not slot_validation.valid else action
            if self.route == "after_sales" and intake_decision is not None:
                if intake_decision.review_state == "collecting_details":
                    synthesis_action = "ask_clarification"
                elif intake_decision.review_state == "human_handoff":
                    synthesis_action = "handoff"
                elif action == "handoff":
                    synthesis_action = "answer_with_evidence"
            handoff_floor = intake_decision.handoff_required if intake_decision else False
            after_sales_review_state = intake_decision.review_state if intake_decision else None
            catalog_resolution = resolve_catalog_resolution(
                tool_results,
                retrieval_evidence or [],
                query=message,
                route=self.route,
            )
            synthesis_domain_contract = (
                intake_decision.prompt_payload(slots, action) if intake_decision else {}
            )
            memory_candidates = _safe_memory_items(memory_context, self.route, exclude_content=message)
            if memory_candidates:
                if llm is None:
                    raise LLMServiceUnavailable("memory_use_plan_requires_llm")
                selected_memory = MemoryUsePlanner(llm, timeout_s=llm_timeout_s).plan(
                    route=self.route,
                    action=synthesis_action,
                    message=message,
                    candidates=memory_candidates,
                    answer_context={
                        "slot_validation": slot_validation.to_dict(),
                        "catalog_resolution": catalog_resolution.to_dict(),
                        "after_sales_review_state": after_sales_review_state,
                        "tool_states": [
                            {"tool_name": result.tool_name, "status": result.status}
                            for result in tool_results
                        ],
                    },
                )
                memory_items = _selected_memory_items(memory_candidates, selected_memory.selected_memory_ids)
                memory_plan = {
                    "selected_memory_ids": list(selected_memory.selected_memory_ids),
                    "actual_used_memory_ids": [],
                    "reason": selected_memory.reason,
                }
            obligation_missing_fields = (
                intake_decision.required_next_fields
                if intake_decision is not None
                else slot_validation.missing_slots
            )
            answer_obligations = (
                build_answer_obligations(
                    route=self.route,
                    message=message,
                    slots=slots,
                    tool_results=tool_results,
                    missing_fields=obligation_missing_fields,
                    domain_contract=synthesis_domain_contract,
                    recommendation_decision=candidate_rerank.get("recommendation_decision"),
                    retrieval_evidence=retrieval_evidence or [],
                    memory_items=memory_items,
                )
                if llm is not None
                else ()
            )
            if self.route == "after_sales" and intake_decision is not None:
                # Collecting details, review-ready, and domain-owned handoff are
                # valid workflow outcomes, not agent failures. Tool failures are
                # still visible through their status and make the result fail.
                success = all(result.status in SUCCESS_STATUSES for result in tool_results)
            else:
                success = slot_validation.valid and all(result.status in SUCCESS_STATUSES for result in tool_results)
            answer, handoff, answer_synthesis = EvidenceConstrainedAnswerSynthesisAgent(
                llm=llm,
                timeout_s=llm_timeout_s,
            ).synthesize_with_metadata(
                route=self.route,
                slots=slots,
                tool_results=tool_results,
                locale=locale,
                message=message,
                memory_context=memory_context,
                action=synthesis_action,
                risk_flags=effective_risk_flags,
                domain_sop=sop_context,
                memory_items=memory_items,
                domain_contract=synthesis_domain_contract,
                catalog_resolution=catalog_resolution.to_dict(),
                handoff_required_floor=handoff_floor,
                action_proof=action_proof,
                trusted_risk_flags=trusted_tool_risk_flags,
                retrieval_evidence=retrieval_evidence,
                recommendation_decision=candidate_rerank.get("recommendation_decision"),
                answer_obligations=answer_obligations,
            )
            answer_synthesis["product_candidate_rerank"] = candidate_rerank
            answer_synthesis["recommendation_decision"] = dict(
                candidate_rerank.get("recommendation_decision") or {}
            )
            answer_synthesis["catalog_resolution"] = catalog_resolution.to_dict()
            answer_synthesis["answer_obligations"] = [item.to_dict() for item in answer_obligations]
            product_family_retrieval = _product_family_retrieval_trace(tool_results)
            if product_family_retrieval is not None:
                answer_synthesis["product_family_retrieval"] = product_family_retrieval
            actual_used_memory_ids = [
                memory_id
                for memory_id in answer_synthesis.get("used_memory_ids", [])
                if memory_id in set(memory_plan["selected_memory_ids"])
            ]
            memory_plan["actual_used_memory_ids"] = actual_used_memory_ids
            memory_used = bool(actual_used_memory_ids)
            answer_synthesis["skill_selection"] = skill_selection
            answer_synthesis["memory_use_plan"] = memory_plan
            if intake_decision:
                answer_synthesis["after_sales_intake"] = intake_decision.to_dict()
                answer_synthesis["missing_fields"] = list(intake_decision.required_next_fields)
            answer_artifact = AnswerArtifact.from_business_result(
                route=self.route,
                answer_text=answer,
                handoff_required=handoff,
                answer_synthesis=answer_synthesis,
                tool_results=tool_results,
                retrieval_evidence=list(retrieval_evidence or []),
                catalog_resolution=catalog_resolution.to_dict(),
                after_sales_review_state=after_sales_review_state,
                locale=locale,
                answer_obligations=answer_obligations,
            )
            return BusinessAgentResult(
                route=self.route,
                answer=answer,
                handoff_required=handoff,
                tool_results=tool_results,
                success=success,
                latency_ms=int((time.perf_counter() - start) * 1000),
                matched_skills=matched_skills,
                sop_context=sop_context,
                memory_used=memory_used,
                strategy_name=spec.strategy_name if spec else "",
                tone=spec.tone if spec else "",
                allowed_tools=spec.allowed_tools if spec else (),
                clarification_rule=spec.clarification_rule if spec else "",
                answer_synthesis=answer_synthesis,
                slot_validation=slot_validation.to_dict(),
                tool_plan=[plan.tool_name for plan in tool_plan],
                policy_risk_flags=effective_risk_flags,
                trusted_tool_risk_flags=trusted_tool_risk_flags,
                after_sales_review_state=after_sales_review_state,
                answer_artifact=answer_artifact,
            )
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        except AnswerArtifactViolation:
            # The provider contract is already handled above. An artifact
            # violation is an internal workflow/evidence contract failure and
            # must remain diagnosable as such instead of becoming a false 503.
            raise


class BusinessAgentRegistry:
    def __init__(
        self,
        agents: dict[str, BusinessAgent] | None = None,
        skill_manager: SkillManager | None = None,
        llm: BaseLLMClient | None = None,
        llm_timeout_s: float = 30.0,
    ):
        self._agents = agents or {}
        self.skill_manager = skill_manager
        self.llm = llm
        self.llm_timeout_s = llm_timeout_s
        self._stats = {route: BusinessAgentStats() for route in VALID_ROUTES}
        self._pools: dict[str, AgentPool] = {}
        for route, agent in self._agents.items():
            self._ensure_pool(route).register(
                f"{route}-default",
                agent,
                max_concurrency=DEFAULT_BUILTIN_AGENT_MAX_CONCURRENCY,
            )

    @classmethod
    def default(cls, skill_manager: SkillManager | None = None) -> "BusinessAgentRegistry":
        spec_registry = DomainAgentSpecRegistry.default()
        return cls(
            {
                "product_recommendation": BusinessAgent(
                    route="product_recommendation",
                    handler=_run_product_recommendation,
                    spec=spec_registry.get("product_recommendation"),
                    domain_agent=ProductRecommendationAgent(spec_registry.get("product_recommendation")),
                ),
                "product_qa": BusinessAgent(
                    route="product_qa",
                    handler=_run_product_qa,
                    spec=spec_registry.get("product_qa"),
                    domain_agent=ProductQAAgent(spec_registry.get("product_qa")),
                ),
                "order_status": BusinessAgent(
                    route="order_status",
                    handler=_run_order_status,
                    spec=spec_registry.get("order_status"),
                    domain_agent=OrderStatusAgent(spec_registry.get("order_status")),
                ),
                "after_sales": BusinessAgent(
                    route="after_sales",
                    handler=_run_after_sales,
                    spec=spec_registry.get("after_sales"),
                    domain_agent=AfterSalesAgent(spec_registry.get("after_sales")),
                ),
                "human_handoff": BusinessAgent(
                    route="human_handoff",
                    handler=_run_human_handoff,
                    spec=spec_registry.get("human_handoff"),
                    domain_agent=HumanHandoffAgent(spec_registry.get("human_handoff")),
                ),
                "general_chat": BusinessAgent(
                    route="general_chat",
                    handler=_run_no_tools,
                    spec=spec_registry.get("general_chat"),
                    domain_agent=GeneralChatAgent(spec_registry.get("general_chat")),
                ),
                "out_of_scope": BusinessAgent(
                    route="out_of_scope",
                    handler=_run_no_tools,
                    spec=spec_registry.get("out_of_scope"),
                    domain_agent=OutOfScopeAgent(spec_registry.get("out_of_scope")),
                ),
            },
            skill_manager=skill_manager,
        )

    def get(self, route: str) -> BusinessAgent:
        if route not in VALID_ROUTES:
            raise KeyError(f"unknown route: {route}")
        agent = self._agents.get(route)
        if not agent:
            agent = BusinessAgent(route=route, handler=_run_no_tools)
            self._agents[route] = agent
            self._ensure_pool(route).register(
                f"{route}-default",
                agent,
                max_concurrency=DEFAULT_BUILTIN_AGENT_MAX_CONCURRENCY,
            )
        return agent

    def register_agent(
        self,
        route: str,
        agent: BusinessAgent,
        *,
        agent_id: str | None = None,
        capabilities: set[str] | frozenset[str] | None = None,
        enabled: bool = True,
        max_concurrency: int = 1,
    ) -> None:
        """Register an interchangeable instance without changing its business route."""
        if route not in VALID_ROUTES:
            raise KeyError(f"unknown route: {route}")
        if agent.route != route:
            raise ValueError("agent route must match pool route")
        if route not in self._agents:
            self._agents[route] = agent
        self._ensure_pool(route).register(
            agent_id or f"{route}-instance-{len(self._pools[route].stats_snapshot()) + 1}",
            agent,
            capabilities=capabilities,
            enabled=enabled,
            max_concurrency=max_concurrency,
        )

    def run(
        self,
        route: str,
        slots: dict[str, Any],
        tool_manager: MCPToolManager,
        message: str,
        user_id: str,
        locale: str = "zh",
        memory_context: MemoryContext | None = None,
        action: str = "answer_with_evidence",
        risk_flags: list[str] | None = None,
        action_proof: dict[str, Any] | None = None,
        retrieval_evidence: list[Evidence] | None = None,
    ) -> BusinessAgentResult:
        self.get(route)
        pool = self._ensure_pool(route)
        attempted_agent_ids: list[str] = []
        excluded_agent_ids: set[str] = set()
        last_result: BusinessAgentResult | None = None
        last_error: Exception | None = None
        while True:
            instance = pool.select(excluded_agent_ids=excluded_agent_ids)
            if instance is None:
                break
            excluded_agent_ids.add(instance.agent_id)
            attempted_agent_ids.append(instance.agent_id)
            pool.acquire(instance.agent_id)
            try:
                try:
                    result = instance.agent.handle(
                        slots=slots,
                        tool_manager=tool_manager,
                        message=message,
                        user_id=user_id,
                        locale=locale,
                        skill_manager=self.skill_manager,
                        memory_context=memory_context,
                        llm=self.llm,
                        llm_timeout_s=self.llm_timeout_s,
                        action=action,
                        risk_flags=risk_flags or [],
                        action_proof=action_proof,
                        retrieval_evidence=retrieval_evidence,
                    )
                except LLMServiceUnavailable:
                    raise
                except AnswerArtifactViolation:
                    # Evidence/answer contracts are deterministic workflow
                    # invariants, not instance health failures. Retrying a
                    # sibling agent would hide the same defect and blur the
                    # 500 workflow-error boundary.
                    raise
                except Exception as exc:
                    # Operational failover stays inside the same fixed route.
                    # It never manufactures a customer-facing business answer.
                    pool.record(instance.agent_id, success=False, latency_ms=0, fallback_used=False)
                    last_error = exc
                    continue
            finally:
                pool.release(instance.agent_id)
            pool.record(
                instance.agent_id,
                success=result.success,
                latency_ms=result.latency_ms,
                fallback_used=result.fallback_used,
            )
            self._record(result)
            last_result = replace(
                result,
                agent_id=instance.agent_id,
                attempted_agent_ids=list(attempted_agent_ids),
            )
            if result.success:
                return last_result

        if last_result is not None:
            return last_result
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"no_available_agent_instance:{route}")

    def stats_snapshot(self) -> dict[str, dict[str, Any]]:
        snapshot = {route: stats.snapshot() for route, stats in sorted(self._stats.items())}
        for route, pool in self._pools.items():
            snapshot.setdefault(route, {})["instances"] = pool.stats_snapshot()
        return snapshot

    def update_monitor_penalties(self, penalties: dict[str, float]) -> None:
        for route, penalty in penalties.items():
            pool = self._pools.get(route)
            if pool is None:
                continue
            pool.update_monitor_penalties(
                {agent_id: penalty for agent_id in pool.stats_snapshot()}
            )

    def update_monitor_instance_penalties(self, penalties: dict[str, dict[str, float]]) -> None:
        for route, pool in self._pools.items():
            pool.update_feedback_penalties(dict(penalties.get(route) or {}))

    def has_agent_instance(self, route: str, agent_id: str) -> bool:
        pool = self._pools.get(route)
        return bool(pool and agent_id in pool.stats_snapshot())

    def _record(self, result: BusinessAgentResult) -> None:
        if result.route not in self._stats:
            self._stats[result.route] = BusinessAgentStats()
        self._stats[result.route].record(
            success=result.success,
            latency_ms=result.latency_ms,
            fallback_used=result.fallback_used,
        )

    def _ensure_pool(self, route: str) -> AgentPool:
        pool = self._pools.get(route)
        if pool is None:
            pool = AgentPool(route)
            self._pools[route] = pool
        return pool


def _run_product_recommendation(
    slots: dict[str, Any],
    tool_manager: MCPToolManager,
    message: str,
    user_id: str,
) -> list[ToolResult]:
    return product_recommendation.run(slots, tool_manager, message)


def _run_product_qa(
    slots: dict[str, Any],
    tool_manager: MCPToolManager,
    message: str,
    user_id: str,
) -> list[ToolResult]:
    return product_qa.run(slots, tool_manager, message)


def _run_order_status(
    slots: dict[str, Any],
    tool_manager: MCPToolManager,
    message: str,
    user_id: str,
) -> list[ToolResult]:
    return order_status.run(slots, tool_manager, user_id)


def _run_after_sales(
    slots: dict[str, Any],
    tool_manager: MCPToolManager,
    message: str,
    user_id: str,
) -> list[ToolResult]:
    return after_sales.run(slots, tool_manager)


def _run_human_handoff(
    slots: dict[str, Any],
    tool_manager: MCPToolManager,
    message: str,
    user_id: str,
) -> list[ToolResult]:
    return _run_no_tools(slots, tool_manager, message, user_id)


def _run_no_tools(
    slots: dict[str, Any],
    tool_manager: MCPToolManager,
    message: str,
    user_id: str,
) -> list[ToolResult]:
    return []


def _product_family_retrieval_trace(tool_results: list[ToolResult]) -> dict[str, Any] | None:
    search = next((item for item in tool_results if item.tool_name == "product_search"), None)
    if search is None or not isinstance(search.data, dict):
        return None
    trace = search.data.get("product_family_retrieval")
    return dict(trace) if isinstance(trace, dict) else None


def _finalize_recommendation_candidates(
    tool_results: list[ToolResult],
    slots: dict[str, Any],
    tool_manager: MCPToolManager,
    message: str,
    llm: BaseLLMClient | None,
    llm_timeout_s: float,
) -> tuple[list[ToolResult], dict[str, Any]]:
    search = next((item for item in tool_results if item.tool_name == "product_search"), None)
    if not search or search.status != "ok":
        return tool_results, _empty_candidate_rerank()
    candidates = [item for item in search.data.get("products", []) if isinstance(item, dict) and item.get("product_id")]
    if not candidates:
        return tool_results, _empty_candidate_rerank()
    pre_rerank_candidates = [dict(item) for item in candidates]
    if llm is None:
        raise LLMServiceUnavailable("recommendation_decision_requires_llm")
    rerank_mode = "single_candidate"
    if len(candidates) > 1:
        candidates = ProductCandidateReranker(llm, timeout_s=llm_timeout_s).rerank(message, slots, candidates)
        rerank_mode = "llm_structured"
    search.data["products"] = candidates
    evidence_by_product: dict[str, list[Evidence]] = {}
    for evidence in search.evidence:
        if evidence.claim_type != "product_fact" or not evidence.source_id:
            continue
        value = evidence.value if isinstance(evidence.value, dict) else {}
        product_id = str(value.get("product_id") or evidence.source_id).strip()
        if product_id:
            evidence_by_product.setdefault(product_id, []).append(evidence)
    search.evidence = [
        evidence
        for candidate in candidates
        for evidence in evidence_by_product.get(str(candidate["product_id"]), [])
    ]

    price_by_product = {
        str(item.data.get("product_id")): item
        for item in tool_results
        if item.tool_name == "price_lookup" and item.status == "ok" and item.data.get("product_id")
    }
    budget_limit = _budget_limit(slots)
    budget_currency = _budget_currency(slots)
    exchange_results: dict[tuple[str, str], ToolResult] = {}
    if budget_limit is not None and budget_currency:
        for price_result in price_by_product.values():
            price_currency = str(price_result.data.get("currency") or "").strip().upper()
            if not price_currency or price_currency == budget_currency:
                continue
            pair = (price_currency, budget_currency)
            if pair not in exchange_results:
                exchange_results[pair] = tool_manager.call(
                    "exchange_rate_lookup",
                    {"base_currency": price_currency, "quote_currency": budget_currency},
                )
        tool_results.extend(exchange_results.values())

    budget_evaluations: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        product_id = str(candidate["product_id"])
        price_result = price_by_product.get(product_id)
        price_data = price_result.data if price_result else {}
        price_currency = str(price_data.get("currency") or "").strip().upper() or None
        evaluation_currency = budget_currency or price_currency
        exchange_result = (
            exchange_results.get((price_currency, evaluation_currency))
            if price_currency and evaluation_currency
            else None
        )
        evaluation = evaluate_budget(
            budget=budget_limit,
            budget_currency=evaluation_currency,
            price=price_data.get("price"),
            price_currency=price_currency,
            exchange_result=exchange_result,
        )
        budget_evaluations[product_id] = evaluation.to_dict()

    exchange_rate_status = _recommendation_exchange_rate_status(exchange_results.values())
    decision = RecommendationDecisionAgent(llm, timeout_s=llm_timeout_s).decide(
        message=message,
        slots=slots,
        candidates=[
            _recommendation_decision_candidate(
                product=candidate,
                price_result=price_by_product.get(str(candidate["product_id"])),
                budget_evaluation=budget_evaluations[str(candidate["product_id"])],
                product_evidence=search.evidence,
            )
            for candidate in candidates
        ],
        exchange_rate_status=exchange_rate_status,
    )
    selected_product_id = decision.primary_product_id
    _record_product_family_rerank(
        search,
        input_candidates=pre_rerank_candidates,
        output_candidates=candidates,
        mode=rerank_mode,
        selected_product_id=selected_product_id,
    )
    selected_evaluation = budget_evaluations.get(selected_product_id or "")
    search.data["selected_product_id"] = selected_product_id
    search.data["budget_limit"] = budget_limit
    search.data["budget_currency"] = budget_currency
    search.data["budget_evaluations"] = budget_evaluations
    status_source = selected_evaluation or next(iter(budget_evaluations.values()), {})
    search.data["budget_status"] = status_source.get("status", UNVERIFIED)
    search.data["budget_comparable"] = bool(status_source and status_source.get("status") != UNVERIFIED)
    search.data["budget_match"] = bool(selected_evaluation and selected_evaluation.get("budget_match"))
    if selected_product_id:
        tool_results.append(tool_manager.call("inventory_lookup", {"product_id": selected_product_id}))
    return tool_results, {
        "mode": rerank_mode,
        "candidate_product_ids": [str(item["product_id"]) for item in candidates],
        "selected_product_id": selected_product_id,
        "budget_status": search.data["budget_status"],
        "recommendation_decision": decision.to_dict(),
    }


def _record_product_family_rerank(
    search: ToolResult,
    *,
    input_candidates: list[dict[str, Any]],
    output_candidates: list[dict[str, Any]],
    mode: str,
    selected_product_id: str | None,
) -> None:
    trace = search.data.get("product_family_retrieval")
    if not isinstance(trace, dict):
        return
    rerank = dict(trace.get("rerank") or {})
    rerank.update(
        {
            "enabled": mode == "llm_structured",
            "mode": mode,
            "input_family_ids": [str(item.get("family_id") or "") for item in input_candidates],
            "input_product_ids": [str(item["product_id"]) for item in input_candidates],
            "output_product_ids": [str(item["product_id"]) for item in output_candidates],
            "selected_product_id": selected_product_id,
        }
    )
    trace["rerank"] = rerank
    search.data["product_family_retrieval"] = trace


def _recommendation_decision_candidate(
    *,
    product: dict[str, Any],
    price_result: ToolResult | None,
    budget_evaluation: dict[str, Any],
    product_evidence: list[Evidence],
) -> dict[str, Any]:
    product_id = str(product["product_id"])
    product_evidence_ids = [
        evidence.source_id
        for evidence in product_evidence
        if evidence.source_id and _evidence_product_id(evidence) == product_id
    ]
    price_evidence_ids = [
        evidence.source_id
        for evidence in (price_result.evidence if price_result else [])
        if evidence.source_id
    ]
    evidence_by_claim_type: dict[str, list[str]] = {}
    for evidence in [*product_evidence, *(price_result.evidence if price_result else [])]:
        if not evidence.source_id:
            continue
        if evidence.claim_type in {"product_fact", "price", "inventory"} and _evidence_product_id(evidence) != product_id:
            continue
        evidence_by_claim_type.setdefault(evidence.claim_type, []).append(evidence.source_id)
    verified_fields = {
        key: product[key]
        for key in (
            "brand",
            "category",
            "summary",
            "fit",
            "scenarios",
            "positioning",
            "comparison",
            "specs",
            "weight_g",
        )
        if product.get(key) is not None
    }
    return {
        "product_id": product_id,
        "display_name": str(product.get("display_name") or product.get("name") or product_id),
        "summary": str(product.get("summary") or ""),
        "verified_fields": verified_fields,
        "price": dict(price_result.data) if price_result and price_result.status == "ok" else {},
        "budget_evaluation": dict(budget_evaluation),
        "evidence_ids": list(dict.fromkeys([*product_evidence_ids, *price_evidence_ids])),
        "evidence_by_claim_type": {
            claim_type: list(dict.fromkeys(sorted(source_ids)))
            for claim_type, source_ids in sorted(evidence_by_claim_type.items())
        },
    }


def _evidence_product_id(evidence: Evidence) -> str:
    value = evidence.value if isinstance(evidence.value, dict) else {}
    return str(value.get("product_id") or evidence.source_id or "").strip()


def _recommendation_exchange_rate_status(exchange_results: Any) -> str:
    values = list(exchange_results)
    if not values:
        return "not_requested"
    if any(item.status == "ok" and item.data.get("stale") is True for item in values):
        return "stale"
    if any(item.status == "ok" and item.evidence for item in values):
        return "verified"
    return "unavailable"


def _is_within_budget(
    price_result: ToolResult | None,
    budget_limit: int | None,
    budget_currency: str | None,
) -> bool:
    if not price_result or price_result.status != "ok":
        return False
    if budget_limit is None:
        return not _has_incompatible_budget_currency(budget_currency)
    price_currency = str(price_result.data.get("currency") or "").upper()
    if budget_currency and price_currency and budget_currency != price_currency:
        return False
    try:
        return float(price_result.data.get("price")) <= budget_limit
    except (TypeError, ValueError):
        return False


def _budget_limit(slots: dict[str, Any]) -> int | None:
    value = slots.get("budget")
    if value is None:
        return None
    match = re.search(r"\d{2,5}", str(value))
    return int(match.group(0)) if match else None


def _budget_currency(slots: dict[str, Any]) -> str | None:
    value = slots.get("budget_currency")
    if value is None:
        return None
    currency = str(value).strip().upper()
    return currency if currency in {"CNY", "USD"} else None


def _budget_is_comparable(slots: dict[str, Any]) -> bool:
    return not _has_incompatible_budget_currency(_budget_currency(slots))


def _comparable_budget_limit(slots: dict[str, Any]) -> int | None:
    return _budget_limit(slots) if _budget_is_comparable(slots) else None


def _has_incompatible_budget_currency(currency: str | None) -> bool:
    return currency is not None and currency != "USD"


def _is_cross_currency_price(price_result: ToolResult | None, budget_currency: str | None) -> bool:
    if not price_result or price_result.status != "ok" or not budget_currency:
        return False
    price_currency = str(price_result.data.get("currency") or "").strip().upper()
    return bool(price_currency and price_currency != budget_currency)


def _empty_candidate_rerank() -> dict[str, Any]:
    return {"mode": "not_applicable", "candidate_product_ids": [], "selected_product_id": None}


def _safe_fallback(locale: str) -> str:
    if locale == "en":
        return "To keep the information accurate, I cannot make a direct product, price, order, or after-sales commitment right now. Please contact a human agent for confirmation."
    return "为了确保信息准确，我现在无法直接给出商品、价格、订单或售后承诺，需要转人工客服确认。"


def _safe_memory_items(
    memory_context: MemoryContext | None,
    route: str,
    exclude_content: str = "",
) -> list[dict[str, Any]]:
    if not memory_context:
        return []
    return [
        item.to_dict()
        for item in memory_context.to_evidence(route=route)
        if item.visibility == "safe_to_echo"
        and (not item.usable_for or route in item.usable_for)
        and item.content.strip() != str(exclude_content).strip()
    ]


def _selected_memory_items(
    candidates: list[dict[str, Any]],
    selected_memory_ids: tuple[str, ...],
) -> list[dict[str, Any]]:
    by_id = {str(item.get("id")): item for item in candidates if item.get("id")}
    return [by_id[memory_id] for memory_id in selected_memory_ids if memory_id in by_id]


def _merge_risk_flags(*groups: list[str]) -> list[str]:
    merged: list[str] = []
    for group in groups:
        for flag in group:
            if flag and flag not in merged:
                merged.append(flag)
    return merged


def _asks_inventory(message: str) -> bool:
    text = message.lower()
    return any(token in text for token in ["库存", "有货", "现货", "stock", "available"])


def _asks_price(message: str) -> bool:
    text = message.lower()
    return any(token in text for token in ["价格", "多少钱", "售价", "price"])


def _asks_logistics(message: str) -> bool:
    text = message.lower()
    return any(token in text for token in ["物流", "快递", "配送", "shipping", "tracking"])


__all__ = [
    "AfterSalesAgent",
    "BaseDomainAgent",
    "BusinessAgent",
    "BusinessAgentRegistry",
    "BusinessAgentResult",
    "BusinessAgentStats",
    "GeneralChatAgent",
    "HumanHandoffAgent",
    "OrderStatusAgent",
    "OutOfScopeAgent",
    "ProductQAAgent",
    "ProductRecommendationAgent",
    "SlotValidationResult",
    "ToolCallPlan",
]
