import pytest

from agent.workflow.answer_synthesis import synthesize_evidence_constrained_answer
from agent.workflow.business_agents import BusinessAgent, BusinessAgentRegistry
from api.schemas import ToolResult
from core.llm_client import LLMServiceUnavailable
from memory.memory_manager import MemoryContext, MemoryEvidence
from mcp.tool_manager import MCPToolManager


def _product_result() -> list[ToolResult]:
    return [
        ToolResult(
            tool_name="product_search",
            source_system="product_catalog",
            status="ok",
            data={
                "products": [
                    {
                        "product_id": "p-1",
                        "name": "Head Gravity Team",
                        "category": "racket",
                        "brand": "Head",
                        "skill_level": "all",
                    }
                ],
                "selected_product_id": "p-1",
            },
        ),
        ToolResult(
            tool_name="price_lookup",
            source_system="pricing",
            status="ok",
            data={"product_id": "p-1", "price": 699},
        ),
        ToolResult(
            tool_name="inventory_lookup",
            source_system="inventory",
            status="ok",
            data={"product_id": "p-1", "warehouse": "上海仓", "stock": 18},
        ),
    ]


def test_public_synthesis_without_llm_is_unavailable_instead_of_using_memory_template():
    memory = MemoryContext(
        recent_messages=[{"role": "user", "content": "我是新手，预算1000以内，想买网球拍"}],
        relevant_history=[],
        user_profile=[{"content": "偏好 Wilson"}],
        summary="用户是新手，预算1000以内，偏好 Wilson",
    )

    with pytest.raises(LLMServiceUnavailable, match="answer_synthesis_requires_llm"):
        synthesize_evidence_constrained_answer(
            "product_recommendation",
            {"category": "racket"},
            _product_result(),
            locale="zh",
            message="还是按刚才的需求推荐",
            memory_context=memory,
        )


def test_memory_context_to_evidence_marks_safe_and_internal_items():
    memory = MemoryContext(
        recent_messages=[
            {"role": "user", "content": "我预算1000以内，喜欢轻量球拍"},
            {"role": "user", "content": "我的手机号是13800000000"},
        ],
        relevant_history=[{"content": "用户之前说自己是新手"}],
        user_profile=[
            {"content": "偏好 Wilson"},
            {"content": "内部画像：高消费倾向", "visibility": "internal_only"},
        ],
        summary="用户是新手，预算1000以内",
    )

    evidence = memory.to_evidence(route="product_recommendation")

    assert all(isinstance(item, MemoryEvidence) for item in evidence)
    safe_contents = [item.content for item in evidence if item.visibility == "safe_to_echo"]
    internal_contents = [item.content for item in evidence if item.visibility == "internal_only"]
    assert any("轻量球拍" in content for content in safe_contents)
    assert any("手机号" in content for content in internal_contents)
    assert any("内部画像" in content for content in internal_contents)


def test_safe_memory_evidence_is_passed_to_llm_synthesis_and_internal_is_filtered():
    class MemoryAwareLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "memory_use_plan_v1":
                assert "偏好轻量球拍" in user_prompt
                assert "内部画像" not in user_prompt
                return {"selected_memory_ids": ["profile:0"], "reason": "与当前偏好相关"}
            assert schema_name == "answer_synthesis_v3"
            assert "偏好轻量球拍" in user_prompt
            assert "内部画像" not in user_prompt
            return {
                "answer": "结合你偏好轻量球拍，建议继续看入门款。",
                "handoff_required": False,
                "handoff_reason": None,
                "used_evidence_ids": [],
                "used_memory_ids": ["profile:0"],
                "refused_claims": [],
                "missing_fields": [],
                "referenced_product_ids": [],
                "claims": [],
                "obligation_coverage": [
                    {
                        "obligation_id": "user:goal",
                        "status": "addressed",
                        "evidence_ids": [],
                        "referenced_product_ids": [],
                        "used_memory_ids": [],
                    },
                    {
                        "obligation_id": "memory:profile:0",
                        "status": "addressed",
                        "evidence_ids": [],
                        "referenced_product_ids": [],
                        "used_memory_ids": ["profile:0"],
                    },
                ],
            }

    def handler(slots, tool_manager, message, user_id):
        return []

    memory = MemoryContext(
        user_profile=[
            {"content": "偏好轻量球拍"},
            {"content": "内部画像：高消费倾向", "visibility": "internal_only"},
        ]
    )
    registry = BusinessAgentRegistry(
        {"product_recommendation": BusinessAgent(route="product_recommendation", handler=handler)},
        llm=MemoryAwareLLM(),
    )

    result = registry.run(
        "product_recommendation",
        slots={"category": "racket"},
        tool_manager=MCPToolManager.with_default_tools(),
        message="继续推荐",
        user_id="user-123",
        locale="zh",
        memory_context=memory,
    )

    assert "轻量球拍" in result.answer
    assert "内部画像" not in result.answer
    assert result.answer_synthesis["used_memory_ids"] == ["profile:0"]
    assert result.memory_used is True
