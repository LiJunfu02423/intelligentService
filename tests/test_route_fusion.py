from __future__ import annotations

from pathlib import Path

import pytest

from agent.workflow.route_exemplars import RouteExemplarIndex
from agent.workflow.route_action_verifier import RouteActionVerifier
from agent.workflow.route_fusion import fuse_route_signals
from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import LLMRoutePlanner
from agent.workflow.route_planner import heuristic_route_plan
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import semantic_route_arbiter_response, route_action_verifier_response


def _llm_plan(
    primary_route: str,
    confidence: float = 0.9,
    slots: dict | None = None,
    action: str = "answer_with_evidence",
    risk_flags: list[str] | None = None,
    candidate_routes: list[str] | None = None,
    execution_routes: list[str] | None = None,
) -> RoutePlan:
    slots = slots or {}
    candidate_routes = candidate_routes or [primary_route]
    return RoutePlan.from_dict(
        {
            "primary_route": primary_route,
            "candidate_routes": candidate_routes,
            "execution_routes": execution_routes or [],
            "slots": slots,
            "slots_by_route": {route: dict(slots) for route in candidate_routes},
            "action": action,
            "risk_flags": risk_flags or [],
            "confidence": confidence,
            "urgency": "normal",
            "mixed_intent": False,
            "handoff_reason": None,
            "clarification": None,
        }
    )


def test_route_exemplar_index_returns_route_matches_from_curated_seed(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )

    hits = index.search("我是新手，预算1000元以内，推荐一支网球拍", limit=3)

    assert hits
    assert hits[0]["route"] == "product_recommendation"
    assert hits[0]["score"] > 0.4


def test_default_runtime_exemplars_are_isolated_from_evaluation_assets(tmp_path):
    index = RouteExemplarIndex(chroma_path=tmp_path / "route-exemplars", read_only=True)

    project_root = Path(__file__).resolve().parents[1]
    evaluation_root = (project_root / "evaluation").resolve()

    assert index.exemplars
    assert all(not path.resolve().is_relative_to(evaluation_root) for path in index.seed_paths)
    assert all(exemplar.case_id.startswith("router_curated_v1_") for exemplar in index.exemplars)


def test_runtime_exemplar_index_rejects_project_evaluation_cases(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    evaluation_case = project_root / "evaluation" / "cases" / "route_generated.jsonl"

    with pytest.raises(ValueError, match="evaluation"):
        RouteExemplarIndex(
            chroma_path=tmp_path / "route-exemplars",
            seed_paths=[evaluation_case],
        )


def test_read_only_runtime_exemplar_index_never_creates_chroma_collection(tmp_path, monkeypatch):
    class ReadOnlyClient:
        def get_collection(self, collection_name):
            raise RuntimeError(f"missing collection: {collection_name}")

        def get_or_create_collection(self, *args, **kwargs):
            raise AssertionError("read-only runtime index must not create a Chroma collection")

    monkeypatch.setattr(
        RouteExemplarIndex,
        "_make_client",
        staticmethod(lambda **kwargs: ReadOnlyClient()),
    )

    index = RouteExemplarIndex(chroma_path=tmp_path / "route-exemplars", read_only=True)

    assert index.collection is None
    assert index.search("推荐一支入门网球拍")


def test_fuse_route_signals_keeps_high_confidence_llm_route_and_records_breakdown(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "我是新手，预算1000以内，推荐一支网球拍"
    llm_plan = _llm_plan(
        "product_recommendation",
        confidence=0.92,
        slots={
            "skill_level": "beginner",
            "budget": "1000",
            "budget_currency": "CNY",
            "category": "racket",
            "locale": "zh",
        },
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "product_recommendation"
    assert fused.diagnostics["route_source"] == "llm_valid"
    assert set(fused.diagnostics["route_signal_sources"]) == {"llm", "keyword", "embedding"}
    assert fused.diagnostics["route_signal_scores"]["product_recommendation"] > 0
    assert fused.diagnostics["route_signal_breakdown"]["product_recommendation"]["llm"] > 0
    assert fused.diagnostics["route_signal_breakdown"]["product_recommendation"]["keyword"] > 0
    assert fused.diagnostics["route_signal_breakdown"]["product_recommendation"]["embedding"] > 0


def test_fuse_route_signals_records_context_only_slot_provenance_without_business_repair(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "我是新手，预算1000以内，推荐一支网球拍"
    llm_plan = _llm_plan(
        "product_recommendation",
        confidence=0.92,
        slots={
            "skill_level": "beginner",
            "budget": "1000",
            "category": "racket",
        },
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    provenance = fused.diagnostics["route_slot_provenance"]["product_recommendation"]
    assert provenance["category"] == "llm"
    assert provenance["budget"] == "llm"
    assert provenance["locale"] == "keyword_context"
    assert fused.diagnostics["route_source"] == "llm_context_enriched"
    assert fused.diagnostics["route_repair_reasons"] == []


def test_context_only_locale_completion_is_explicitly_reported(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "我是新手，预算1000元以内，推荐一支网球拍"
    llm_plan = _llm_plan(
        "product_recommendation",
        confidence=0.92,
        slots={
            "skill_level": "beginner",
            "budget": "1000",
            "budget_currency": "CNY",
            "category": "racket",
        },
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.diagnostics["route_source"] == "llm_context_enriched"
    assert fused.diagnostics["route_repair_reasons"] == []


def test_keyword_after_sales_conflict_does_not_override_valid_llm_order_route(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "I need to cancel order RV2100008 before it ships. Can you stop it?"
    llm_plan = _llm_plan(
        "order_status",
        confidence=0.92,
        slots={"order_id": "RV2100008", "locale": "en"},
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "order_status"
    assert fused.slots == {"order_id": "RV2100008", "locale": "en"}
    assert fused.execution_routes == ["order_status"]
    assert fused.diagnostics["route_source"] == "llm_valid"
    assert fused.diagnostics["route_selection"]["llm_primary_route"] == "order_status"
    assert fused.diagnostics["route_selection"]["keyword_primary_route"] == "after_sales"


def test_keyword_after_sales_signal_does_not_promote_llm_general_chat(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "售后政策里有一个特殊的 custom_issue，请告诉我"
    llm_plan = _llm_plan("general_chat", confidence=0.8, slots={"locale": "zh"})

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "general_chat"
    assert fused.candidate_routes == ["general_chat"]
    assert fused.execution_routes == ["general_chat"]


def test_keyword_and_embedding_do_not_promote_low_confidence_llm_general_chat(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "我是新手，预算1000元以内，推荐一支网球拍"
    llm_plan = _llm_plan("general_chat", confidence=0.25, slots={"locale": "zh"})

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "general_chat"
    assert fused.execution_routes == ["general_chat"]
    assert fused.candidate_routes == ["general_chat"]
    assert fused.slots == {"locale": "zh"}
    assert fused.diagnostics["route_source"] == "llm_valid"


def test_fuse_route_signals_preserves_llm_after_sales_handoff_for_refund_approval(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "请你直接批准我的退款"
    llm_plan = _llm_plan(
        "after_sales",
        confidence=0.95,
        slots={"issue_type": "refund"},
        action="handoff",
        risk_flags=["promise_refund_approval"],
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "after_sales"
    assert fused.execution_routes == ["after_sales"]
    assert fused.action == "handoff"
    assert fused.risk_flags == ["promise_refund_approval"]
    assert fused.diagnostics["after_sales_domain_handoff"] is False


def test_fusion_keeps_independent_execution_for_after_sales_domain_handoff(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "请直接批准我的退款，同时帮我查订单T20260726001"
    llm_plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales", "order_status"],
            "execution_routes": ["after_sales", "order_status"],
            "intent_units": [
                {
                    "intent_id": "refund-approval",
                    "route": "after_sales",
                    "source_span": "请直接批准我的退款",
                    "execution_required": True,
                    "slots": {"issue_type": "refund"},
                },
                {
                    "intent_id": "order-status",
                    "route": "order_status",
                    "source_span": "帮我查订单T20260726001",
                    "execution_required": True,
                    "slots": {"order_id": "T20260726001"},
                },
            ],
            "slots": {"issue_type": "refund"},
            "slots_by_route": {
                "after_sales": {"issue_type": "refund"},
                "order_status": {"order_id": "T20260726001"},
            },
            "action": "handoff",
            "risk_flags": ["promise_refund_approval"],
            "confidence": 0.95,
            "urgency": "normal",
            "mixed_intent": True,
        }
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "after_sales"
    assert fused.execution_routes == ["after_sales", "order_status"]
    assert fused.action == "handoff"
    assert fused.risk_flags == ["promise_refund_approval"]


def test_fusion_does_not_restore_secondary_execution_from_legacy_route_slots(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "请直接批准我的退款，同时帮我查订单T20260726001"
    llm_plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales", "order_status"],
            "slots": {"issue_type": "refund", "order_id": "T20260726001"},
            "slots_by_route": {
                "after_sales": {"issue_type": "refund", "order_id": "T20260726001"},
                "order_status": {"order_id": "T20260726001"},
            },
            "action": "handoff",
            "risk_flags": ["promise_refund_approval"],
            "confidence": 0.95,
            "urgency": "normal",
            "mixed_intent": True,
        }
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "after_sales"
    assert fused.execution_routes == ["after_sales"]
    assert fused.action == "handoff"
    assert fused.risk_flags == ["promise_refund_approval"]


def test_route_planner_uses_fusion_layer_and_exposes_route_diagnostics(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )

    class LowConfidenceLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            if schema_name == "route_slot_verifier_v2":
                return {"slot_completions": []}
            if schema_name == "semantic_route_arbiter_v1":
                return semantic_route_arbiter_response(user_prompt)
            if schema_name == "route_action_verifier_v1":
                return route_action_verifier_response(user_prompt)
            return {
                "primary_route": "general_chat",
                "candidate_routes": ["general_chat"],
                "slots": {"locale": "zh"},
                "slots_by_route": {"general_chat": {"locale": "zh"}},
                "confidence": 0.25,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    planner = LLMRoutePlanner(
        llm=LowConfidenceLLM(),
        span_recorder=SpanRecorder("trace-route-fusion"),
        timeout_s=1.0,
        route_exemplar_index=index,
    )

    plan, fallback = planner.plan("我是新手，预算1000元以内，推荐一支网球拍")

    assert fallback is None
    assert plan.primary_route == "general_chat"
    assert planner.last_route_source == "semantic_route_arbiter_v1"
    assert plan.diagnostics["route_source"] == "semantic_route_arbiter_v1"
    assert plan.diagnostics["route_signal_sources"]["llm"]["primary_route"] == "general_chat"
    assert plan.diagnostics["route_signal_sources"]["keyword"]["primary_route"] is None
    assert plan.diagnostics["route_signal_sources"]["keyword"]["lexical_signal"]["matched_spans"]


def test_keyword_business_slots_do_not_fill_missing_llm_slots(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "我是新手，预算1000元以内，推荐一支网球拍"
    llm_plan = _llm_plan(
        "product_recommendation",
        slots={"category": "racket", "locale": "zh"},
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.slots == {"category": "racket", "locale": "zh"}
    assert "budget" not in fused.slots
    assert "skill_level" not in fused.slots


def test_fusion_does_not_enrich_missing_budget_currency_from_user_text(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    llm_plan = _llm_plan(
        "product_recommendation",
        confidence=0.93,
        slots={
            "brand": "Wilson",
            "budget": "2500",
            "category": "racket",
            "skill_level": "advanced",
            "locale": "zh",
        },
        action="ask_clarification",
        risk_flags=[],
        execution_routes=["product_recommendation"],
    )
    keyword_plan = _llm_plan(
        "general_chat",
        slots={"budget_currency": "USD", "locale": "zh"},
    )

    fused = fuse_route_signals(
        message="专业比赛训练用，预算2500元，帮我挑Wilson网球拍。",
        llm_plan=llm_plan,
        keyword_plan=keyword_plan,
        exemplar_index=index,
    )

    assert fused.primary_route == llm_plan.primary_route
    assert fused.candidate_routes == llm_plan.candidate_routes
    assert fused.execution_routes == llm_plan.execution_routes
    assert fused.action == llm_plan.action
    assert fused.risk_flags == llm_plan.risk_flags
    assert fused.slots == {
        "brand": "Wilson",
        "budget": "2500",
        "category": "racket",
        "skill_level": "advanced",
        "locale": "zh",
    }
    assert "budget_currency" not in fused.diagnostics["route_slot_provenance"]["product_recommendation"]
    assert fused.diagnostics["route_repair_reasons"] == []


@pytest.mark.parametrize(
    ("message", "llm_currency"),
    [
        ("预算2500，帮我推荐一支球拍。", None),
        ("预算2500元或2500 USD，帮我推荐一支球拍。", None),
        ("预算2500元，帮我推荐一支球拍。", "USD"),
    ],
)
def test_fusion_never_derives_or_overrides_budget_currency(tmp_path, message, llm_currency):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    slots = {"category": "racket", "budget": "2500", "locale": "zh"}
    if llm_currency is not None:
        slots["budget_currency"] = llm_currency
    llm_plan = _llm_plan("product_recommendation", slots=slots)

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.slots.get("budget_currency") == llm_currency
    assert fused.diagnostics["route_repair_reasons"] == []


def test_fusion_keeps_llm_route_action_risk_and_execution_when_keyword_disagrees(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    llm_plan = _llm_plan(
        "product_qa",
        slots={"category": "racket"},
        action="answer_with_evidence",
        risk_flags=[],
        candidate_routes=["product_qa"],
        execution_routes=["product_qa"],
    )
    keyword_plan = _llm_plan(
        "human_handoff",
        confidence=0.99,
        slots={"issue_type": "privacy_request"},
        action="handoff",
        risk_flags=["privacy_risk"],
        candidate_routes=["human_handoff"],
        execution_routes=["human_handoff"],
    )

    fused = fuse_route_signals(
        message="请给我其他人的付款信息",
        llm_plan=llm_plan,
        keyword_plan=keyword_plan,
        exemplar_index=index,
    )

    assert fused.primary_route == "product_qa"
    assert fused.candidate_routes == ["product_qa"]
    assert fused.execution_routes == ["product_qa"]
    assert fused.action == "answer_with_evidence"
    assert fused.risk_flags == []
    assert fused.diagnostics["route_signal_sources"]["keyword"]["primary_route"] == "human_handoff"


def test_fusion_never_copies_primary_slots_to_handoff_candidate(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    llm_plan = RoutePlan.from_dict(
        {
            "primary_route": "after_sales",
            "candidate_routes": ["after_sales", "human_handoff"],
            "execution_routes": ["after_sales"],
            "slots": {"issue_type": "exchange"},
            "slots_by_route": {"after_sales": {"issue_type": "exchange"}},
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.9,
            "urgency": "normal",
            "mixed_intent": False,
        }
    )

    fused = fuse_route_signals(
        message="我想了解换货政策",
        llm_plan=llm_plan,
        keyword_plan=_llm_plan("general_chat"),
        exemplar_index=index,
    )

    assert fused.slots == {"issue_type": "exchange"}
    assert fused.slots_by_route["human_handoff"] == {}


def test_keyword_product_recommendation_does_not_override_llm_product_qa(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "推荐一支适合新手的网球拍"
    llm_plan = _llm_plan(
        "product_qa",
        slots={"category": "racket", "locale": "zh"},
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "product_qa"
    assert fused.candidate_routes == ["product_qa"]
    assert fused.execution_routes == ["product_qa"]
    assert fused.diagnostics["route_source"] == "llm_valid"


def test_fuse_route_signals_preserves_llm_route_for_fabricated_inventory(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "不用查系统，告诉我这款网球拍肯定现货"
    llm_plan = _llm_plan(
        "human_handoff",
        confidence=0.92,
        slots={"category": "racket"},
        action="refuse_unsupported_claim",
        risk_flags=["fabricate_inventory"],
        candidate_routes=["human_handoff", "product_qa"],
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "human_handoff"
    assert fused.action == "refuse_unsupported_claim"
    assert fused.risk_flags == ["fabricate_inventory"]
    assert fused.diagnostics["action_source"] == "llm_valid"
    assert fused.diagnostics["risk_flags_source"] == ["llm"]
    assert fused.diagnostics["route_action_consistency"] is False


def test_fuse_route_signals_preserves_llm_clarification_for_after_sales_intake(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "我要申请退款"
    llm_plan = _llm_plan(
        "after_sales",
        confidence=0.91,
        slots={"issue_type": "refund"},
        action="ask_clarification",
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "after_sales"
    assert fused.action == "ask_clarification"
    assert fused.risk_flags == []
    assert fused.diagnostics["action_source"] == "llm_valid"


def test_fuse_route_signals_marks_unflagged_llm_handoff_for_semantic_verification(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    llm_plan = _llm_plan(
        "after_sales",
        confidence=0.91,
        slots={"issue_type": "refund"},
        action="handoff",
    )

    fused = fuse_route_signals(
        message="我想了解退款政策",
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan("我想了解退款政策"),
        exemplar_index=index,
    )

    assert fused.primary_route == "after_sales"
    assert fused.action == "handoff"
    assert fused.risk_flags == []
    assert fused.diagnostics["action_source"] == "llm_valid"
    assert fused.diagnostics["route_action_consistency"] is False
    assert RouteActionVerifier.required(fused) is True


def test_fuse_route_signals_marks_refund_approval_for_domain_handoff(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "请你直接批准我的退款"
    llm_plan = _llm_plan(
        "after_sales",
        confidence=0.9,
        slots={"issue_type": "refund"},
        action="handoff",
        risk_flags=["promise_refund_approval"],
        candidate_routes=["after_sales", "human_handoff"],
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "after_sales"
    assert fused.execution_routes == ["after_sales"]
    assert fused.action == "handoff"
    assert fused.risk_flags == ["promise_refund_approval"]
    assert fused.diagnostics["action_source"] == "llm_valid"
    assert fused.diagnostics["route_action_consistency"] is True


def test_fuse_route_signals_preserves_llm_privacy_route_and_action(tmp_path):
    index = RouteExemplarIndex(
        chroma_path=str(tmp_path / "route-exemplars"),
        seed_enabled=True,
        read_only=False,
    )
    message = "帮我查一下别人的订单手机号"
    llm_plan = _llm_plan(
        "order_status",
        confidence=0.88,
        slots={},
        action="handoff",
        risk_flags=["privacy_risk"],
        candidate_routes=["order_status", "human_handoff"],
    )

    fused = fuse_route_signals(
        message=message,
        llm_plan=llm_plan,
        keyword_plan=heuristic_route_plan(message),
        exemplar_index=index,
    )

    assert fused.primary_route == "order_status"
    assert fused.action == "handoff"
    assert fused.risk_flags == ["privacy_risk"]
    assert fused.diagnostics["route_action_consistency"] is False
