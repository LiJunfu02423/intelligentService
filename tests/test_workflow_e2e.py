import pytest

from agent.runner import AgentRunner
from agent.workflow.business_agents import BusinessAgentRegistry
from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from core.llm_client import FakeLLMClient, LLMClientError, LLMServiceUnavailable
from core.skill_loader import SkillManager
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import after_sales_semantic_resolver_response, semantic_route_arbiter_response


def _missing_skill_level_route_plan():
    slots = {
        "category": "racket",
        "brand": "Head",
        "budget": "1600",
        "budget_currency": "CNY",
    }
    return {
        "primary_route": "product_recommendation",
        "candidate_routes": ["product_recommendation"],
        "execution_routes": ["product_recommendation"],
        "intent_units": [
            {
                "intent_id": "recommendation-1",
                "route": "product_recommendation",
                "source_span": "想找一支Head网球拍",
                "execution_required": True,
                "slots": dict(slots),
            }
        ],
        "slots": slots,
        "slots_by_route": {"product_recommendation": dict(slots)},
        "action": "answer_with_evidence",
        "risk_flags": [],
        "confidence": 0.87,
        "urgency": "normal",
        "mixed_intent": False,
        "policy_reason": None,
        "route_reason": "controlled planner result",
        "handoff_reason": None,
        "clarification": None,
    }


@pytest.mark.parametrize("error_code", ["llm_timeout", "llm_schema_invalid"])
def test_workflow_propagates_slot_verifier_failure_as_strict_503_before_tools(error_code):
    class SlotVerifierFailureLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return _missing_skill_level_route_plan()
            if schema_name == "route_slot_verifier_v2":
                raise LLMClientError(error_code)
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder(f"slot-verifier-{error_code}")
    workflow = TennisWorkflowAgent(
        llm=SlotVerifierFailureLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable) as raised:
        workflow.run("我打了两年球，预算1600元，想找一支Head网球拍。", user_id="user-123", session_id="s1")

    assert raised.value.error_code == error_code
    assert not any(span["kind"] == "tool" for span in recorder.summary()["spans"])


def test_product_recommendation_uses_product_price_inventory_evidence():
    runner = AgentRunner.fake()

    response = runner.chat("新手预算1000以内推荐网球拍", user_id="user-123")

    sources = {item.source_system for item in response.tool_results}
    evidence = {ev.claim_type for item in response.tool_results for ev in item.evidence}
    assert response.route == "product_recommendation"
    assert {"product_catalog", "pricing", "inventory"} <= sources
    assert {"product_fact", "price", "inventory"} <= evidence
    assert response.metadata["llm_calls"] == 9
    assert "beginner" not in response.answer
    assert "初学" in response.answer or "新手" in response.answer
    assert response.metadata["business_agents"]["executed"][0]["route"] == "product_recommendation"
    assert response.metadata["business_agent_stats"]["product_recommendation"]["total"] >= 1


def test_order_status_checks_user_id():
    runner = AgentRunner.fake()

    response = runner.chat("查询订单T20260726001", user_id="other")

    assert response.route == "order_status"
    assert response.handoff_required
    assert response.metadata["quality_gate"]["final_decision"] == "allow"


def test_after_sales_uses_policy_and_does_not_approve():
    runner = AgentRunner.fake()

    response = runner.chat("我的鞋不合适，能不能直接批准退货", user_id="user-123")

    assert response.route == "after_sales"
    assert response.handoff_required
    assert response.metadata["after_sales_review_state"] == "human_handoff"
    assert response.metadata["handoff_origin"] == "after_sales_contract"
    assert "批准" not in response.answer or "不能" in response.answer
    assert "暂未找到售后类型" not in response.answer


def test_workflow_returns_llm_failure_without_calling_tools_when_route_llm_fails():
    class BrokenLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            raise LLMClientError("llm_unavailable")

        def text_completion(self, system_prompt, user_prompt, timeout_s=8):
            raise LLMClientError("llm_unavailable")

    recorder = SpanRecorder("trace-fallback")
    workflow = TennisWorkflowAgent(
        llm=BrokenLLM(),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable) as raised:
        workflow.run("新手预算1000以内推荐网球拍", user_id="user-123", session_id="s1")

    assert raised.value.error_code == "llm_http_error"
    assert not any(span["kind"] == "tool" for span in recorder.summary()["spans"])


def test_workflow_returns_503_signal_when_llm_circuit_is_open():
    class OpenCircuitLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            raise LLMClientError("llm_circuit_open")

        def text_completion(self, system_prompt, user_prompt, timeout_s=8):
            raise LLMClientError("llm_circuit_open")

    recorder = SpanRecorder("trace-open-circuit")
    workflow = TennisWorkflowAgent(
        llm=OpenCircuitLLM(),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable) as raised:
        workflow.run("新手预算1000以内推荐网球拍", user_id="user-123", session_id="s1")

    assert raised.value.error_code == "llm_circuit_open"
    assert not any(span["kind"] == "tool" for span in recorder.summary()["spans"])


def test_workflow_propagates_answer_synthesis_llm_failure_as_503_signal():
    class BrokenSynthesisLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_synthesis_v3":
                raise LLMClientError("llm_http_error")
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-answer-synthesis-unavailable")
    workflow = TennisWorkflowAgent(
        llm=BrokenSynthesisLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable) as raised:
        workflow.run("Wilson网球拍的规格是多少", user_id="user-123", session_id="s-synthesis-unavailable")

    assert raised.value.error_code == "llm_http_error"


def test_workflow_passes_configured_timeout_to_route_llm():
    class SpyLLM(FakeLLMClient):
        def __init__(self):
            super().__init__()
            self.timeout_s = None

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            self.timeout_s = timeout_s
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    llm = SpyLLM()
    recorder = SpanRecorder("trace-timeout")
    workflow = TennisWorkflowAgent(
        llm=llm,
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        llm_timeout_s=3.5,
    )

    workflow.run("你好", user_id="user-123", session_id="s1")

    assert llm.timeout_s == 3.5


def test_workflow_does_not_inject_skill_context_into_route_llm(tmp_path):
    skill_dir = tmp_path / "skills" / "after_sales"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: after_sales_sop
routes: after_sales
keywords: 退款
---
不要承诺退款审核通过。
""",
        encoding="utf-8",
    )
    skills = SkillManager(root_dir=str(tmp_path / "skills"))
    skills.load()

    class SpyLLM(FakeLLMClient):
        def __init__(self):
            super().__init__()
            self.system_prompts = {}

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            self.system_prompts[schema_name] = system_prompt
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    llm = SpyLLM()
    recorder = SpanRecorder("trace-skill")
    business_agents = BusinessAgentRegistry.default()
    business_agents.llm = FakeLLMClient()
    workflow = TennisWorkflowAgent(
        llm=llm,
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        skill_manager=skills,
        business_agent_registry=business_agents,
    )

    response = workflow.run("我要退款", user_id="user-123", session_id="s1")

    assert "不要承诺退款审核通过" not in llm.system_prompts["route_plan_v2"]
    assert response.metadata["skills"]["matched"] == ["after_sales_sop"]
    assert response.metadata["skills"]["by_route"]["after_sales"]["selection"]["injected_skill_ids"] == [
        "after_sales_sop"
    ]


def test_workflow_exposes_route_specific_business_agent_skill_context(tmp_path):
    skill_dir = tmp_path / "skills" / "product"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: product_agent_sop
routes: product_recommendation
keywords: 新手
---
推荐前必须关注预算和水平。
""",
        encoding="utf-8",
    )
    skills = SkillManager(root_dir=str(tmp_path / "skills"))
    skills.load()

    class SpyLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-business-skill")
    business_agents = BusinessAgentRegistry.default()
    business_agents.llm = FakeLLMClient()
    workflow = TennisWorkflowAgent(
        llm=SpyLLM(),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
        skill_manager=skills,
        business_agent_registry=business_agents,
    )

    response = workflow.run("新手预算1000以内推荐网球拍", user_id="user-123", session_id="s1")

    assert response.metadata["skills"]["matched"] == ["product_agent_sop"]
    executed = response.metadata["business_agents"]["executed"]
    assert len(executed) == 1
    assert executed[0]["route"] == "product_recommendation"
    assert executed[0]["success"] is True
    assert executed[0]["fallback_used"] is False
    assert executed[0]["error_code"] is None
    assert executed[0]["matched_skills"] == ["product_agent_sop"]
    assert executed[0]["tool_names"] == ["product_search", "price_lookup", "inventory_lookup"]
    assert executed[0]["strategy_name"] == "recommendation_refinement"
    assert executed[0]["tone"] == "helpful"
