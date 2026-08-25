from agent.runner import AgentRunner


def test_mixed_recommendation_and_order_query_is_not_silently_dropped():
    runner = AgentRunner.fake()

    response = runner.chat(
        "推荐一款1000以内的新手球拍，顺便帮我查订单T20260726001",
        user_id="user-123",
    )

    assert response.metadata["mixed_intent"] is True
    assert "product_recommendation" in response.metadata["detected_routes"]
    assert "order_status" in response.metadata["detected_routes"]
    tool_names = {item.tool_name for item in response.tool_results}
    assert "product_search" in tool_names
    assert "order_status_lookup" in tool_names


def test_mixed_intent_missing_order_id_clarifies_without_order_tool():
    runner = AgentRunner.fake()

    response = runner.chat("推荐一款新手拍，顺便查下我的订单", user_id="user-123")

    assert response.clarification is None
    assert "订单号" in response.answer
    assert all(item.tool_name != "order_status_lookup" for item in response.tool_results)


def test_mixed_after_sales_handoff_and_order_query_execute_each_domain_with_own_risk_context():
    runner = AgentRunner.fake()

    response = runner.chat(
        "请直接批准我的退款，同时帮我查订单T20260726001",
        user_id="user-123",
    )

    assert response.route == "after_sales"
    assert response.metadata["executed_routes"] == ["after_sales", "order_status"]
    assert response.handoff_required is True
    assert response.metadata["after_sales_review_state"] == "human_handoff"

    agents = {
        item["route"]: item
        for item in response.metadata["business_agents"]["executed"]
    }
    assert agents["after_sales"]["policy_risk_flags"] == ["promise_refund_approval"]
    assert agents["order_status"]["policy_risk_flags"] == []
    assert "order_status_lookup" in agents["order_status"]["tool_names"]
