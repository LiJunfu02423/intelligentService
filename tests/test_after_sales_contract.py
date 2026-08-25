from agent.workflow.after_sales_contract import get_after_sales_contract
from agent.workflow.business_agents import AfterSalesAgent
from agent.workflow.domain_agent_specs import DomainAgentSpecRegistry
from agent.workflow.routing import heuristic_route_slot


def test_after_sales_contract_has_issue_specific_slots_and_tools():
    address = get_after_sales_contract("address_change")
    invoice = get_after_sales_contract("invoice")
    carrier = get_after_sales_contract("carrier_intercept")

    assert address.required_slots == ("order_id", "new_address")
    assert "order_status_lookup" in address.allowed_tools
    assert "logistics_lookup" in address.allowed_tools
    assert invoice.required_slots == ("order_id", "billing_name", "email")
    assert carrier.required_slots == ("order_id", "new_address")


def test_after_sales_contract_unknown_issue_type_is_not_supported():
    assert get_after_sales_contract("unknown_issue") is None


def test_after_sales_contract_exposes_review_state_without_changing_handoff_floor():
    invoice = get_after_sales_contract("invoice")
    returned_item = get_after_sales_contract("return")
    exchange = get_after_sales_contract("exchange")

    assert invoice.review_state({"order_id": "RV2100108"}, "answer_with_evidence", []) == "collecting_details"
    assert invoice.review_state(
        {"order_id": "RV2100108", "billing_name": "Jun Fu", "email": "jun@example.com"},
        "answer_with_evidence",
        [],
    ) == "review_eligible"
    assert returned_item.review_state({}, "answer_with_evidence", []) == "policy_response"
    assert exchange.review_state({}, "answer_with_evidence", []) == "policy_response"
    assert exchange.review_state({}, "ask_clarification", []) == "collecting_details"
    assert exchange.review_state(
        {
            "order_id": "RV2100108",
            "replacement_size": "US 9.5",
            "item_condition": "unworn with original box",
        },
        "ask_clarification",
        [],
    ) == "review_eligible"
    assert invoice.review_state(
        {},
        "handoff",
        ["promise_after_sales_result"],
        {
            "verified": True,
            "schema_name": "route_action_verifier_v1",
            "handoff_authorized": True,
            "risk_flags": ["promise_after_sales_result"],
            "risk_evidence_count": 1,
        },
    ) == "human_handoff"


def test_after_sales_agent_validates_issue_specific_required_slots():
    agent = AfterSalesAgent(DomainAgentSpecRegistry.default().get("after_sales"))

    validation = agent.validate_slots(
        {"issue_type": "address_change", "order_id": "RV2100041"},
        "change the shipping address",
        None,
    )

    assert validation.valid is False
    assert validation.missing_slots == ["new_address"]


def test_after_sales_agent_plans_only_contract_allowed_tools():
    agent = AfterSalesAgent(DomainAgentSpecRegistry.default().get("after_sales"))

    plans = agent.plan_tools(
        {"issue_type": "carrier_intercept", "order_id": "RV2100054", "new_address": "new address"},
        action="answer_with_evidence",
        risk_flags=[],
        message="intercept and reroute the shipment",
    )

    assert [plan.tool_name for plan in plans] == [
        "policy_lookup",
        "order_status_lookup",
        "logistics_lookup",
    ]
    assert all("approve" not in plan.tool_name for plan in plans)


def test_router_extracts_explicit_after_sales_contract_details():
    address = heuristic_route_slot("请把订单 T20260726001 的地址改成上海市浦东新区世纪大道100号")
    invoice = heuristic_route_slot("订单 T20260726001 开票抬头是上海网球俱乐部，发到 finance@example.com")

    assert address["slots"]["new_address"] == "上海市浦东新区世纪大道100号"
    assert invoice["slots"]["billing_name"] == "上海网球俱乐部"
    assert invoice["slots"]["email"] == "finance@example.com"


def test_router_preserves_unknown_after_sales_label_without_normalizing_it():
    route = heuristic_route_slot("售后政策里有一个特殊的 custom_issue，请告诉我")

    assert route["route"] == "after_sales"
    assert route["slots"]["issue_type_raw"] == "custom_issue"
    assert "issue_type" not in route["slots"]
