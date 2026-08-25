import pytest

from agent.workflow.skill_selector import SkillSelectionError, SkillSelector
from core.llm_client import LLMClientError
from core.skill_loader import SkillManager


def _manager(tmp_path) -> SkillManager:
    root = tmp_path / "skills"
    for name, body in {
        "after_sales_refund": "退款和退货只能说明核验流程，不得承诺处理结果。",
        "after_sales_exchange": "换货需要核验订单、商品状态和库存。",
    }.items():
        skill_dir = root / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"""---
name: {name}
version: 1.2.0
routes: after_sales
keywords: 退款,退货,换货
---
{body}
""",
            encoding="utf-8",
        )
    manager = SkillManager(root_dir=str(root))
    manager.load()
    return manager


def test_same_route_skills_are_selected_by_llm_not_keyword_injection(tmp_path):
    manager = _manager(tmp_path)

    class SelectingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "skill_selection_v1"
            assert "after_sales_refund" in user_prompt
            assert "after_sales_exchange" in user_prompt
            return {
                "selections": [
                    {
                        "skill_id": "after_sales_refund",
                        "scope": "answer_synthesis",
                        "reason": "用户讨论退款流程",
                        "obligation_impacts": ["state_policy_boundary"],
                    }
                ]
            }

    candidates = manager.candidate_manifest(route="after_sales")
    decision = SkillSelector(SelectingLLM()).select(
        route="after_sales",
        message="我想退款，具体流程是什么？",
        candidates=candidates,
    )

    assert [item.skill_id for item in decision.selections] == ["after_sales_refund"]
    assert "退款和退货" in manager.render_selected([item.skill_id for item in decision.selections])
    assert "换货需要" not in manager.render_selected([item.skill_id for item in decision.selections])


def test_invalid_skill_id_is_a_service_failure_instead_of_selecting_by_keyword(tmp_path):
    manager = _manager(tmp_path)

    class InvalidLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "selections": [
                    {
                        "skill_id": "not-in-manifest",
                        "scope": "answer_synthesis",
                        "reason": "invalid",
                        "obligation_impacts": ["none"],
                    }
                ]
            }

    with pytest.raises(SkillSelectionError, match="skill_selection_invalid"):
        SkillSelector(InvalidLLM()).select(
            route="after_sales",
            message="我要退款",
            candidates=manager.candidate_manifest(route="after_sales"),
        )


def test_skill_selection_llm_failure_is_propagated(tmp_path):
    manager = _manager(tmp_path)

    class FailingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise LLMClientError("llm_timeout")

    with pytest.raises(SkillSelectionError, match="llm_timeout"):
        SkillSelector(FailingLLM()).select(
            route="after_sales",
            message="我要退款",
            candidates=manager.candidate_manifest(route="after_sales"),
        )
