import pytest

from agent.workflow.answer_obligations import (
    AnswerObligationViolation,
    ObligationCoverage,
    build_answer_obligations,
    validate_obligation_coverage,
)
from agent.workflow.route_planner import LLMRoutePlanner
from memory.memory_use_planner import MemoryUsePlanError, MemoryUsePlanner


def test_memory_use_plan_selects_only_safe_candidate_and_creates_usage_obligation():
    candidates = [
        {
            "id": "profile:0",
            "type": "profile_fact",
            "content": "偏好轻量球拍",
            "visibility": "safe_to_echo",
            "usable_for": ["product_recommendation"],
        }
    ]

    class SelectingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "memory_use_plan_v1"
            assert "偏好轻量球拍" in user_prompt
            assert "内部画像" not in user_prompt
            assert '"action": "answer_with_evidence"' in user_prompt
            return {"selected_memory_ids": ["profile:0"], "reason": "与当前选购偏好直接相关"}

    plan = MemoryUsePlanner(SelectingLLM()).plan(
        route="product_recommendation",
        action="answer_with_evidence",
        message="继续推荐轻一点的球拍",
        candidates=candidates,
    )
    assert plan.selected_memory_ids == ("profile:0",)

    obligations = build_answer_obligations(
        route="product_recommendation",
        message="继续推荐轻一点的球拍",
        slots={"category": "racket"},
        tool_results=[],
        memory_items=candidates,
    )
    memory_obligation = next(item for item in obligations if item.kind == "use_memory")
    assert memory_obligation.facts == {"memory_id": "profile:0"}

    coverage = validate_obligation_coverage(
        obligations,
        [
            ObligationCoverage(obligation_id="user:goal", status="addressed"),
            ObligationCoverage(
                obligation_id=memory_obligation.id,
                status="addressed",
                used_memory_ids=("profile:0",),
            ),
        ],
        allowed_evidence_ids=set(),
        allowed_product_ids=set(),
        allowed_memory_ids={"profile:0"},
    )
    assert coverage[-1].used_memory_ids == ("profile:0",)


def test_memory_usage_obligation_rejects_unreferenced_memory():
    obligations = build_answer_obligations(
        route="product_recommendation",
        message="继续推荐",
        slots={"category": "racket"},
        tool_results=[],
        memory_items=[
            {
                "id": "profile:0",
                "type": "profile_fact",
                "content": "偏好轻量球拍",
                "visibility": "safe_to_echo",
            }
        ],
    )

    with pytest.raises(AnswerObligationViolation, match="memory_obligation_unreferenced"):
        validate_obligation_coverage(
            obligations,
            [
                ObligationCoverage(obligation_id="user:goal", status="addressed"),
                ObligationCoverage(
                    obligation_id="memory:profile:0",
                    status="addressed",
                    used_memory_ids=(),
                ),
            ],
            allowed_evidence_ids=set(),
            allowed_product_ids=set(),
            allowed_memory_ids={"profile:0"},
        )


def test_memory_use_plan_rejects_ids_outside_safe_candidate_set():
    class InvalidLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {"selected_memory_ids": ["profile:internal"], "reason": "invalid"}

    with pytest.raises(MemoryUsePlanError, match="memory_use_plan_invalid"):
        MemoryUsePlanner(InvalidLLM()).plan(
            route="product_recommendation",
            action="answer_with_evidence",
            message="继续推荐",
            candidates=[
                {
                    "id": "profile:0",
                    "type": "profile_fact",
                    "content": "偏好轻量球拍",
                    "visibility": "safe_to_echo",
                }
            ],
        )


def test_memory_use_plan_can_skip_memory_when_fixed_action_is_clarification():
    class ClarificationLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert '"action": "ask_clarification"' in user_prompt
            return {"selected_memory_ids": [], "reason": "当前先补充商品信息"}

    plan = MemoryUsePlanner(ClarificationLLM()).plan(
        route="product_recommendation",
        action="ask_clarification",
        message="继续推荐",
        candidates=[
            {
                "id": "recent:0",
                "type": "recent_message",
                "content": "上轮说过偏好轻量球拍",
                "visibility": "safe_to_echo",
            }
        ],
    )

    assert plan.selected_memory_ids == ()


def test_router_prompt_does_not_receive_internal_only_recent_memory():
    from memory.memory_manager import MemoryContext

    prompt = LLMRoutePlanner._build_user_prompt(
        "继续推荐",
        MemoryContext(
            recent_messages=[
                {"role": "user", "content": "偏好轻量球拍"},
                {"role": "user", "content": "内部画像：高消费倾向", "visibility": "internal_only"},
            ]
        ),
    )

    assert "偏好轻量球拍" in prompt
    assert "内部画像" not in prompt
