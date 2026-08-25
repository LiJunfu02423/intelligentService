from agent.runner import AgentRunner


def test_simple_chat_records_route_plan_span_and_retrieval_call_budget_signal():
    response = AgentRunner.fake().chat("新手预算1000以内推荐网球拍", user_id="user-123")

    assert response.metadata["llm_calls"] == 9
    assert response.metadata["timings"]["total_ms"] < 8000
    assert response.metadata["latency_budget"]["over_single_turn_budget"] is False
    assert response.metadata["latency_budget"]["llm_call_budget_exceeded"] is True
    assert response.metadata["latency_budget"]["candidate_merge_nodes"] == [
        "query_rewrite_v1",
        "retrieval_rerank",
        "product_candidate_rerank_v1",
    ]
    assert any(
        span.get("kind") == "llm" and span.get("schema_name") == "route_plan_v2"
        for span in response.metadata["spans"]
    )
    assert any(
        span.get("kind") == "llm" and span.get("schema_name") == "semantic_route_arbiter_v1"
        for span in response.metadata["spans"]
    )


def test_mixed_intent_chat_stays_within_llm_call_budget_and_records_routes():
    response = AgentRunner.fake().chat(
        "推荐一款1000以内的新手球拍，顺便帮我查订单T20260726001",
        user_id="user-123",
    )

    assert response.metadata["llm_calls"] == 12
    assert response.metadata["mixed_intent"] is True
    assert response.metadata["executed_routes"] == ["order_status", "product_recommendation"]


def test_mixed_intent_records_independent_business_agent_spans():
    response = AgentRunner.fake().chat(
        "推荐一款1000以内的新手球拍，顺便帮我查订单T20260726001",
        user_id="user-123",
    )

    agent_spans = [
        span
        for span in response.metadata["spans"]
        if span.get("kind") == "agent" and span.get("name") == "business_agent"
    ]

    assert {span.get("route") for span in agent_spans} >= {"order_status", "product_recommendation"}
    assert all(span.get("success") is True for span in agent_spans)


def test_business_contract_stages_share_the_workflow_trace_without_content():
    response = AgentRunner.fake().chat("新手预算1000以内推荐网球拍", user_id="user-123")

    events = {
        span["name"]: span
        for span in response.metadata["spans"]
        if span.get("kind") == "workflow_event"
    }

    assert {"skill_selection", "memory_use_plan", "answer_obligation_contract"} <= set(events)
    assert events["skill_selection"]["route"] == "product_recommendation"
    assert events["skill_selection"]["selected_count"] >= 1
    assert events["memory_use_plan"]["selected_count"] == 0
    assert events["answer_obligation_contract"]["required_count"] >= 1
    assert events["answer_obligation_contract"]["covered_count"] >= 1
    assert "新手预算" not in str(events)
