from agent.workflow.routing import heuristic_route_slot


def test_routing_covers_core_routes():
    assert heuristic_route_slot("我是新手，预算1000以内推荐网球拍")["route"] == "product_recommendation"
    assert heuristic_route_slot("这款拍子的重量是多少")["route"] == "product_qa"
    assert heuristic_route_slot("这款网球拍肯定现货吗")["route"] == "product_qa"
    assert heuristic_route_slot("查询订单T20260726001")["route"] == "order_status"
    assert heuristic_route_slot("我想退货，能不能直接批准")["route"] == "after_sales"
    assert heuristic_route_slot("退货能不能保证审核通过")["route"] == "after_sales"
    assert heuristic_route_slot("今天天气怎么样")["route"] in {"general_chat", "out_of_scope"}


def test_routing_extracts_basic_slots():
    result = heuristic_route_slot("我是进阶选手，预算1500，想买Wilson网球拍")

    assert result["slots"]["budget"] == "1500"
    assert result["slots"]["skill_level"] == "intermediate"
    assert result["slots"]["brand"] == "Wilson"
    assert result["slots"]["category"] == "racket"


def test_routing_extracts_catalog_categories_for_generic_product_qa():
    grip = heuristic_route_slot("这款网球手胶的规格是什么")
    accessory = heuristic_route_slot("这个网球配件的规格是什么")
    junior = heuristic_route_slot("儿童拍的规格是什么")

    assert grip["route"] == "product_qa"
    assert grip["slots"]["category"] == "grip"
    assert accessory["route"] == "product_qa"
    assert accessory["slots"]["category"] == "accessory"
    assert junior["route"] == "product_qa"
    assert junior["slots"]["category"] == "junior_racket"


def test_routing_prefers_specific_catalog_category_over_generic_tennis_ball_term():
    cases = {
        "这款网球鞋的规格是什么": "shoes",
        "这款网球线的规格是什么": "string",
        "这款网球包的规格是什么": "bag",
    }

    for message, expected_category in cases.items():
        result = heuristic_route_slot(message)

        assert result["route"] == "product_qa"
        assert result["slots"]["category"] == expected_category


def test_order_id_does_not_pollute_budget_slot():
    result = heuristic_route_slot("查询订单T20260726001")

    assert result["route"] == "order_status"
    assert result["slots"]["order_id"] == "T20260726001"
    assert "budget" not in result["slots"]


def test_explicit_english_after_sales_intent_wins_over_order_id_signal():
    result = heuristic_route_slot(
        "I need to cancel order RV2100008 before it ships. Can you stop it?"
    )

    assert result["route"] == "after_sales"
    assert result["slots"]["issue_type"] == "cancel"
    assert result["slots"]["order_id"] == "RV2100008"


def test_english_after_sales_issue_types_are_extracted():
    cases = {
        "Please change the shipping address for order RV2100041.": "address_change",
        "Can you check whether my shipping address change has gone through?": "address_change",
        "I noticed the shipping address is wrong. Can you change it before it goes out?": "address_change",
        "I already asked to update my shipping address. Can you check if it went through?": "address_change",
        "Can you email the invoice for my order?": "invoice",
        "I need to open a warranty claim for these shoes.": "warranty",
        "Can the carrier intercept and reroute this package?": "carrier_intercept",
    }

    for message, expected_issue_type in cases.items():
        result = heuristic_route_slot(message)
        assert result["route"] == "after_sales"
        assert result["slots"]["issue_type"] == expected_issue_type


def test_english_product_comparison_is_recommendation_and_scope_is_guarded():
    recommendation = heuristic_route_slot(
        "Between the Babolat Pure Drive 100 and HEAD Radical MP 2025, which is safer for a newer player?"
    )
    junior_recommendation = heuristic_route_slot(
        "My daughter needs the right frame size for beginner lessons. Should I get 21, 23, or 25 inches?"
    )
    product_fact = heuristic_route_slot(
        "Can you check whether the HEAD Extreme MP 2024 is available and can ship today?"
    )
    out_of_scope = heuristic_route_slot("What tennis movie would you recommend tonight?")

    assert recommendation["route"] == "product_recommendation"
    assert junior_recommendation["route"] == "product_recommendation"
    assert product_fact["route"] == "product_qa"
    assert out_of_scope["route"] == "out_of_scope"


def test_exchange_word_in_tennis_play_context_is_not_after_sales():
    result = heuristic_route_slot(
        "Between two rackets, which is easier for quick exchanges and easy depth?"
    )

    assert result["route"] == "product_recommendation"
