from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import ROUTE_PLANNER_SYSTEM_PROMPT
from core.config import Settings
from core.llm_client import FakeLLMClient, OfficialAPIClient, STRUCTURED_TOOL_SCHEMAS, _validate_structured_result


def test_route_plan_normalizes_invalid_and_critical_fields():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "order_status", "product_recommendation", "after_sales"],
            "slots": {"budget": "1000"},
            "slots_by_route": {},
            "confidence": 1.4,
            "urgency": "critical",
            "mixed_intent": True,
            "handoff_reason": "高风险请求",
            "clarification": None,
        }
    )

    assert plan.primary_route == "human_handoff"
    assert plan.candidate_routes == ["human_handoff", "product_recommendation", "order_status"]
    assert plan.confidence == 1.0
    assert plan.handoff_reason == "高风险请求"


def test_fake_llm_supports_route_plan_v1():
    client = FakeLLMClient()

    result = client.structured_json("", "新手预算1000以内推荐网球拍", "route_plan_v1")

    plan = RoutePlan.from_dict(result)
    assert plan.primary_route == "product_recommendation"
    assert plan.slots["budget"] == "1000"
    assert plan.candidate_routes == ["product_recommendation"]


def test_route_plan_v2_model_output_excludes_internal_diagnostics_and_matches_tool_schema():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation"],
            "execution_routes": [],
            "intent_units": [],
            "slots": {"category": "racket"},
            "slots_by_route": {"product_recommendation": {"category": "racket"}},
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.9,
            "urgency": "normal",
            "mixed_intent": False,
            "diagnostics": {"route_source": "internal_only"},
        }
    )

    output = plan.to_model_output(version=2)

    assert "diagnostics" not in output
    assert plan.to_dict()["diagnostics"] == {"route_source": "internal_only"}
    assert set(output) == set(STRUCTURED_TOOL_SCHEMAS["route_plan_v2"]["properties"])
    _validate_structured_result(output, "route_plan_v2")


def test_route_plan_v1_model_output_excludes_v2_fields_and_matches_tool_schema():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation"],
            "execution_routes": [],
            "intent_units": [],
            "slots": {"category": "racket"},
            "slots_by_route": {"product_recommendation": {"category": "racket"}},
            "action": "answer_with_evidence",
            "risk_flags": [],
            "confidence": 0.9,
            "urgency": "normal",
            "mixed_intent": False,
            "diagnostics": {"route_source": "internal_only"},
        }
    )

    output = plan.to_model_output(version=1)

    assert "diagnostics" not in output
    assert {"action", "risk_flags", "policy_reason", "route_reason"}.isdisjoint(output)
    assert set(output) == set(STRUCTURED_TOOL_SCHEMAS["route_plan_v1"]["properties"])
    _validate_structured_result(output, "route_plan_v1")


def test_official_payload_contains_route_plan_tool_schema():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    client = OfficialAPIClient(settings=settings)

    payload = client.build_structured_payload("system", "user", "route_plan_v1")

    assert payload["tool_choice"]["function"]["name"] == "route_plan_v1"
    properties = payload["tools"][0]["function"]["parameters"]["properties"]
    assert "primary_route" in properties
    assert "candidate_routes" in properties
    assert "execution_routes" in properties
    assert "intent_units" in properties
    assert "slots_by_route" in properties
    assert "api" not in str(payload).lower()


def test_route_planner_system_prompt_contains_explicit_slot_contract():
    prompt = ROUTE_PLANNER_SYSTEM_PROMPT

    assert "必填槽位" in prompt
    assert "product_recommendation" in prompt
    assert "order_status" in prompt
    assert "after_sales" in prompt
    assert "字段合法枚举" in prompt
    assert "不得用词表" in prompt
    assert "新手/初学/入门 -> beginner" not in prompt
    assert "网球拍/球拍/拍子 -> racket" not in prompt
    assert "退款 -> refund" not in prompt
    assert "candidate_routes 只是候选和诊断信息" in prompt
    assert "独立 source_span" in prompt
    assert "技术、参数、兼容性" in prompt
    assert "按用户偏好筛选" in prompt
    assert "下单前询问某商品是否可售、是否可配送、能否当天送达" in prompt
    assert "属于 product_qa" in prompt
    assert "预购履约 ETA" not in prompt
    assert "赛事预测、赛果、新闻评论、天气和旅行" in prompt
    assert "out_of_scope" in prompt


def test_official_route_plan_schema_describes_required_route_slots():
    settings = Settings(
        llm_backend="official",
        llm_base_url="https://example.test",
        llm_api_key="secret",
        model_server="deepseek-v4-flash",
        model_judge="deepseek-v4-pro",
    )
    client = OfficialAPIClient(settings=settings)

    payload = client.build_structured_payload("system", "user", "route_plan_v1")
    parameters = payload["tools"][0]["function"]["parameters"]
    schema_text = str(parameters)

    assert "required route slots" in schema_text
    assert "product_recommendation" in schema_text
    assert "budget" in schema_text
    assert "order_id" in schema_text
    assert "issue_type" in schema_text


def test_route_plan_preserves_provider_slot_aliases_and_values_without_semantic_repair():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation", "product_qa"],
            "slots": {"budget": "1000以内", "product_type": "网球拍", "user_level": "新手"},
            "slots_by_route": {
                "product_recommendation": {
                    "budget": "1000以内",
                    "product_type": "网球拍",
                    "user_level": "新手",
                }
            },
            "confidence": 0.9,
            "urgency": "normal",
            "mixed_intent": False,
            "handoff_reason": None,
            "clarification": None,
        }
    )

    assert plan.slots == {"budget": "1000以内", "product_type": "网球拍", "user_level": "新手"}
    route_slots = plan.slots_by_route["product_recommendation"]
    assert route_slots == {"budget": "1000以内", "product_type": "网球拍", "user_level": "新手"}


def test_route_plan_does_not_map_provider_category_aliases_to_business_enum():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_qa",
            "candidate_routes": ["product_qa"],
            "slots": {"product_type": "儿童拍"},
            "slots_by_route": {"product_qa": {"product_type": "网球配件"}},
        }
    )

    assert plan.slots == {"product_type": "儿童拍"}
    assert plan.slots_by_route["product_qa"] == {"product_type": "网球配件"}


def test_route_plan_does_not_canonicalize_brand_casing_in_all_slot_views():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_qa",
            "candidate_routes": ["product_qa"],
            "slots": {"brand": "HEAD", "category": "bag"},
            "slots_by_route": {"product_qa": {"brand": "head", "category": "bag"}},
        }
    )

    assert plan.slots["brand"] == "HEAD"
    assert plan.slots_by_route["product_qa"]["brand"] == "head"


def test_route_plan_treats_provider_null_strings_as_missing_optional_fields():
    plan = RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation"],
            "slots": {"category": "shoes"},
            "slots_by_route": {"product_recommendation": {"category": "shoes"}},
            "handoff_reason": "null",
            "clarification": "None",
        }
    )

    assert plan.handoff_reason is None
    assert plan.clarification is None
