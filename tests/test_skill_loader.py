from core.skill_loader import SkillManager


def test_skill_manager_exposes_route_compatible_manifest_without_keyword_selection(tmp_path):
    skill_dir = tmp_path / "skills" / "after_sales"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: after_sales_sop
routes: router,after_sales
keywords: 退款,退货
---
# 售后 SOP

不要承诺退款或退货审核通过。
""",
        encoding="utf-8",
    )

    manager = SkillManager(root_dir=str(tmp_path / "skills"))
    manager.load()

    candidates = manager.candidate_manifest("router")

    assert [item["skill_id"] for item in candidates] == ["after_sales_sop"]
    assert candidates[0]["version"] == "1.0.0"
    assert "不要承诺退款" in candidates[0]["content_summary"]
    assert not hasattr(manager, "prompt_for")


def test_skill_manager_limits_selected_prompt_length(tmp_path):
    skill_dir = tmp_path / "skills" / "general"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: general_sop
routes: router
keywords: 网球
---
""" + "规则" * 100,
        encoding="utf-8",
    )

    manager = SkillManager(root_dir=str(tmp_path / "skills"), max_prompt_chars=20)
    manager.load()

    assert len(manager.render_selected(["general_sop"])) <= 20


def test_skill_manager_orders_route_candidates_by_priority(tmp_path):
    skill_root = tmp_path / "skills"
    high_priority = skill_root / "product_recommendation" / "SKILL.md"
    low_priority = skill_root / "product_recommendation_alt" / "SKILL.md"
    high_priority.parent.mkdir(parents=True)
    low_priority.parent.mkdir(parents=True)
    high_priority.write_text(
        """---
name: product_recommendation_core
routes: product_recommendation
priority: 10
keywords: 推荐,预算
---
核心推荐规则。
""",
        encoding="utf-8",
    )
    low_priority.write_text(
        """---
name: product_recommendation_secondary
routes: product_recommendation
priority: 90
keywords: 推荐,预算
---
补充推荐规则。
""",
        encoding="utf-8",
    )

    manager = SkillManager(root_dir=str(skill_root))
    manager.load()

    assert [item["skill_id"] for item in manager.candidate_manifest("product_recommendation")] == [
        "product_recommendation_core",
        "product_recommendation_secondary",
    ]
