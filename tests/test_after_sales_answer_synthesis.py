from agent.workflow.answer_synthesis import AnswerSynthesisInput, LLMAnswerSynthesisAgent
from api.schemas import Evidence, ToolResult


def _address_contract():
    return {
        "issue_type": "address_change",
        "required_slots": ["order_id", "new_address"],
        "allowed_tools": ["policy_lookup", "order_status_lookup", "logistics_lookup"],
        "policy_issue_type": "address_change",
        "handoff_mode": "review",
        "sop": "先收集完整新地址并核对订单物流，不承诺改址成功。",
    }


def _policy_result(issue_type="address_change"):
    return ToolResult(
        tool_name="policy_lookup",
        source_system="policy",
        status="ok",
        data={"issue_type": issue_type},
        safe_user_message="地址变更需要核对订单和物流状态，不能直接承诺修改成功。",
        evidence=[
            Evidence(
                claim_type="policy",
                source_id="policy-address-change",
                value={"issue_type": issue_type},
            )
        ],
    )


def _damage_contract():
    return {
        "issue_type": "damage",
        "required_slots": ["order_id", "issue_description"],
        "allowed_tools": ["policy_lookup", "order_status_lookup"],
        "policy_issue_type": "damage",
        "handoff_mode": "review",
        "sop": "先保留包装和照片并提供订单号，再由售后审核运输破损。",
    }


def _invoice_contract():
    return {
        "issue_type": "invoice",
        "required_slots": ["order_id", "billing_name", "email"],
        "allowed_tools": ["policy_lookup", "order_status_lookup"],
        "policy_issue_type": "invoice",
        "handoff_mode": "review",
        "sop": "先收集订单号、开票姓名或抬头和邮箱，再核验订单和账单信息。",
    }


def test_address_change_answer_is_not_replaced_by_generic_return_policy():
    class SpecificLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "请提供完整的新收货地址，我会先核对订单和物流状态。",
                "handoff_required": True,
                "used_evidence_ids": ["policy-address-change"],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
            }

    output = LLMAnswerSynthesisAgent(SpecificLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="我要修改订单 RV2100041 的收货地址",
            route="after_sales",
            action="answer_with_evidence",
            risk_flags=[],
            slots={"issue_type": "address_change", "order_id": "RV2100041", "new_address": "新地址"},
            tool_results=[_policy_result()],
            evidence=_policy_result().evidence,
            memory_items=[],
            domain_sop="",
            locale="zh",
            domain_contract=_address_contract(),
            handoff_required_floor=True,
        )
    )

    assert "完整的新收货地址" in output.answer
    assert "7天无理由退货" not in output.answer
    assert output.handoff_required is True


def test_after_sales_answer_asks_missing_contract_fields():
    class GenericLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "请补充新收货地址。",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": ["new_address"],
            }

    output = LLMAnswerSynthesisAgent(GenericLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="我要修改订单 RV2100041 的收货地址",
            route="after_sales",
            action="ask_clarification",
            risk_flags=[],
            slots={"issue_type": "address_change", "order_id": "RV2100041"},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="zh",
            domain_contract=_address_contract(),
        )
    )

    assert output.answer == "请补充新收货地址。"
    assert output.missing_fields == ["new_address"]
    assert output.handoff_required is False


def test_damage_clarification_preserves_llm_missing_field_contract():
    class GenericLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "请补充订单号。",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": ["order_id"],
            }

    output = LLMAnswerSynthesisAgent(GenericLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="网球鞋收到后开胶了，怎么办？",
            route="after_sales",
            action="answer_with_evidence",
            risk_flags=[],
            slots={"issue_type": "damage", "issue_description": "网球鞋收到后开胶"},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="zh",
            domain_contract=_damage_contract(),
        )
    )

    assert output.answer == "请补充订单号。"
    assert output.missing_fields == ["order_id"]
    assert output.handoff_required is False


def test_english_address_change_clarification_names_missing_new_address():
    class GenericLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "Please provide your new delivery address.",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": ["new_address"],
            }

    output = LLMAnswerSynthesisAgent(GenericLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="I need to change the delivery address for order RV2100041.",
            route="after_sales",
            action="ask_clarification",
            risk_flags=[],
            slots={"issue_type": "address_change", "order_id": "RV2100041"},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="en",
            domain_contract=_address_contract(),
        )
    )

    assert output.answer == "Please provide your new delivery address."
    assert output.missing_fields == ["new_address"]


def test_english_invoice_clarification_names_billing_fields():
    class GenericLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "Please provide your billing name and email.",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": ["billing_name", "email"],
            }

    output = LLMAnswerSynthesisAgent(GenericLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="I need an invoice for order RV2100108.",
            route="after_sales",
            action="ask_clarification",
            risk_flags=[],
            slots={"issue_type": "invoice", "order_id": "RV2100108"},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="en",
            domain_contract=_invoice_contract(),
        )
    )

    assert output.answer == "Please provide your billing name and email."
    assert output.missing_fields == ["billing_name", "email"]


def test_chinese_refund_clarification_does_not_claim_shipping_lookup():
    class GenericLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "请补充订单号。",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": ["order_id"],
            }

    output = LLMAnswerSynthesisAgent(GenericLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="我要申请退款。",
            route="after_sales",
            action="ask_clarification",
            risk_flags=[],
            slots={"issue_type": "refund"},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="zh",
            domain_contract={
                "issue_type": "refund",
                "required_slots": ["order_id"],
                "allowed_tools": ["policy_lookup", "order_status_lookup"],
                "policy_issue_type": "refund",
                "handoff_mode": "review",
                "sop": "先核对订单和退款状态，不能承诺退款审核或到账。",
            },
        )
    )

    assert output.answer == "请补充订单号。"


def test_unknown_after_sales_contract_preserves_handoff_floor_during_clarification():
    class GenericLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "售后政策请参考规则。",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
            }

    output = LLMAnswerSynthesisAgent(GenericLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="售后政策里有一个特殊的 custom_issue，请告诉我",
            route="after_sales",
            action="ask_clarification",
            risk_flags=[],
            slots={},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="zh",
            domain_contract={},
            handoff_required_floor=True,
        )
    )

    assert output.handoff_required is True
