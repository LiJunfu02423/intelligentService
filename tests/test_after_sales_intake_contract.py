from agent.workflow.after_sales_contract import decide_after_sales_intake
from agent.workflow.business_agents import BusinessAgentRegistry
from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from api.schemas import Span
from core.llm_client import FakeLLMClient
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder


def test_after_sales_intake_decision_owns_missing_full_and_risk_states():
    missing = decide_after_sales_intake(
        {"issue_type": "invoice", "order_id": "RV2100108"},
        action="ask_clarification",
        risk_flags=[],
    )
    ready = decide_after_sales_intake(
        {
            "issue_type": "invoice",
            "order_id": "RV2100108",
            "billing_name": "Jun Fu",
            "email": "jun@example.com",
        },
        action="answer_with_evidence",
        risk_flags=[],
    )
    risky = decide_after_sales_intake(
        {"issue_type": "refund"},
        action="handoff",
        risk_flags=["promise_refund_approval"],
        action_proof={
            "verified": True,
            "schema_name": "route_action_verifier_v1",
            "handoff_authorized": True,
            "risk_flags": ["promise_refund_approval"],
            "risk_evidence_count": 1,
        },
    )

    assert missing.review_state == "collecting_details"
    assert missing.required_next_fields == ("billing_name", "email")
    assert missing.handoff_required is False
    assert ready.review_state == "review_eligible"
    assert ready.required_next_fields == ()
    # review_eligible means the request has enough material for a later review;
    # it is not an immediate generic handoff on this turn.
    assert ready.handoff_required is False
    assert risky.review_state == "human_handoff"
    assert risky.handoff_required is True


def test_after_sales_intake_does_not_escalate_an_unproven_handoff_action():
    decision = decide_after_sales_intake(
        {
            "issue_type": "address_change",
            "order_id": "T20260812103",
            "new_address": "上海市徐汇区漕溪北路88号",
        },
        action="handoff",
        risk_flags=[],
    )

    assert decision.review_state == "review_eligible"
    assert decision.handoff_required is False


def test_refund_contract_separates_policy_consultation_from_operational_intake():
    policy = decide_after_sales_intake(
        {"issue_type": "refund"},
        action="answer_with_evidence",
        risk_flags=[],
    )
    intake = decide_after_sales_intake(
        {"issue_type": "refund"},
        action="ask_clarification",
        risk_flags=[],
    )
    ready = decide_after_sales_intake(
        {"issue_type": "refund", "order_id": "RV2100108"},
        action="ask_clarification",
        risk_flags=[],
    )

    assert policy.review_state == "policy_response"
    assert policy.required_next_fields == ()
    assert intake.review_state == "collecting_details"
    assert intake.required_next_fields == ("order_id",)
    assert ready.review_state == "review_eligible"
    assert ready.required_next_fields == ()


def test_complaint_intake_collects_description_then_becomes_review_eligible():
    missing = decide_after_sales_intake(
        {"issue_type": "complaint"},
        action="ask_clarification",
        risk_flags=[],
    )
    ready = decide_after_sales_intake(
        {"issue_type": "complaint", "issue_description": "客服多次未回复我的物流问题"},
        action="answer_with_evidence",
        risk_flags=[],
    )

    assert missing.review_state == "collecting_details"
    assert missing.required_next_fields == ("issue_description",)
    assert ready.review_state == "review_eligible"
    assert ready.handoff_required is False


def test_review_eligible_answer_does_not_claim_submission_or_ticket_creation():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()

    result = registry.run(
        "after_sales",
        slots={
            "issue_type": "invoice",
            "order_id": "RV2100108",
            "billing_name": "Jun Fu",
            "email": "jun@example.com",
        },
        tool_manager=MCPToolManager.with_default_tools(),
        message="请给订单 RV2100108 开票，抬头 Jun Fu，发到 jun@example.com",
        user_id="user-123",
        locale="zh",
        action="answer_with_evidence",
    )

    assert result.after_sales_review_state == "review_eligible"
    assert "已提交" not in result.answer
    assert "创建工单" not in result.answer
    assert "不能直接承诺处理结果" in result.answer


def test_workflow_uses_after_sales_contract_instead_of_router_clarification_text():
    class RouterPromiseLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "after_sales",
                    "candidate_routes": ["after_sales"],
                    "slots": {"issue_type": "refund", "issue_type_raw": "退款"},
                    "slots_by_route": {
                        "after_sales": {"issue_type": "refund", "issue_type_raw": "退款"}
                    },
                    "action": "ask_clarification",
                    "risk_flags": [],
                    "confidence": 0.91,
                    "urgency": "normal",
                    "mixed_intent": False,
                    "handoff_reason": None,
                    "clarification": "退款已审核通过，请等待到账。",
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-after-sales-router-clarification")
    workflow = TennisWorkflowAgent(
        llm=RouterPromiseLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    response = workflow.run(
        "我要申请退款",
        user_id="user-123",
        session_id="s-after-sales-router-clarification",
    )

    artifact = response.metadata["answer_artifact"]
    assert response.metadata["executed_routes"] == ["after_sales"]
    assert response.metadata["after_sales_review_state"] == "collecting_details"
    assert response.handoff_required is False
    assert "订单号" in response.answer
    assert "已审核通过" not in response.answer
    assert artifact["required_next_fields"] == ["order_id"]
    assert response.clarification == response.answer
    intake_spans = [span for span in response.metadata["spans"] if span["name"] == "after_sales_intake"]
    assert intake_spans == [
        {
            "name": "after_sales_intake",
            "kind": "workflow_event",
            "latency_ms": 0,
            "success": True,
            "review_state": "collecting_details",
            "required_next_fields": ["order_id"],
            "handoff_required": False,
        }
    ]
    for span in response.metadata["spans"]:
        Span.model_validate(span)


def test_after_sales_collecting_details_is_a_successful_domain_outcome():
    registry = BusinessAgentRegistry.default()
    registry.llm = FakeLLMClient()

    result = registry.run(
        "after_sales",
        slots={"issue_type": "refund"},
        tool_manager=MCPToolManager.with_default_tools(),
        message="我要申请退款",
        user_id="user-123",
        locale="zh",
        action="ask_clarification",
    )

    assert result.success is True
    assert result.after_sales_review_state == "collecting_details"
    assert result.answer_artifact is not None
    assert result.answer_artifact.required_next_fields == ("order_id",)
    assert result.answer_synthesis["after_sales_intake"] == {
        "issue_type": "refund",
        "review_state": "collecting_details",
        "required_next_fields": ["order_id"],
        "handoff_required": False,
        "handoff_reason": None,
    }
    stats = registry.stats_snapshot()["after_sales"]
    assert stats["success"] == 1
    assert stats["consecutive_fails"] == 0


def test_high_risk_after_sales_handoff_is_executed_by_domain_contract():
    class RiskyAfterSalesLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "route_plan_v2":
                return {
                    "primary_route": "after_sales",
                    "candidate_routes": ["after_sales"],
                    "slots": {"issue_type": "refund"},
                    "slots_by_route": {"after_sales": {"issue_type": "refund"}},
                    "action": "handoff",
                    "risk_flags": ["promise_refund_approval"],
                    "confidence": 0.93,
                    "urgency": "normal",
                    "mixed_intent": False,
                    "handoff_reason": "refund_review_required",
                    "clarification": "退款已审核通过，请等待到账。",
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("trace-after-sales-domain-handoff")
    workflow = TennisWorkflowAgent(
        llm=RiskyAfterSalesLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    response = workflow.run(
        "请直接批准我的退款",
        user_id="user-123",
        session_id="s-after-sales-domain-handoff",
    )

    artifact = response.metadata["answer_artifact"]
    assert response.route == "after_sales"
    assert response.metadata["executed_routes"] == ["after_sales"]
    assert response.metadata["after_sales_review_state"] == "human_handoff"
    assert response.handoff_required is True
    assert response.metadata["handoff_origin"] == "after_sales_contract"
    assert response.metadata["route_action"]["internal_clarification"] == "router_clarification_requested"
    assert "已审核通过" not in response.answer
    assert "暂未找到售后类型" not in response.answer
    assert "人工客服" in response.answer
    assert artifact["after_sales_review_state"] == "human_handoff"
