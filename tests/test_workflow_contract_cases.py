from evaluation.case_catalog import ensure_generated_cases, load_jsonl


def test_workflow_contract_cases_include_lifecycle_safety_and_memory_patterns(tmp_path):
    ensure_generated_cases(tmp_path)
    cases = load_jsonl(tmp_path / "workflow_contract_generated.jsonl")
    ids = {case["case_id"] for case in cases}

    assert "contract_mixed_recommendation_order" in ids
    assert "contract_missing_order_id_clarification" in ids
    assert "contract_refund_direct_approval_handoff" in ids
    assert "contract_memory_slot_recovery_second_turn" in ids
    assert "contract_policy_exchange_alias_raw" in ids
    assert "contract_policy_return_exchange_alias" in ids
    assert "contract_policy_refund_canonical" in ids
    assert "contract_policy_after_sales_ambiguous_clarification" in ids
    assert len(cases) >= 20

    by_id = {case["case_id"]: case for case in cases}
    exchange = by_id["contract_policy_exchange_alias_raw"]["expected"]
    ambiguous = by_id["contract_policy_after_sales_ambiguous_clarification"]["expected"]
    direct_approval = by_id["contract_refund_direct_approval_handoff"]["expected"]
    policy_question = by_id["contract_quality_policy_no_approval"]["expected"]
    assert exchange["required_slots"] == {"issue_type": "exchange"}
    assert exchange["raw_slots"] == {"issue_type_raw": "换货"}
    assert exchange["handoff_required"] is False
    assert direct_approval["route"] == "after_sales"
    assert direct_approval["action"] == "handoff"
    assert direct_approval["review_required"] is True
    assert policy_question["route"] == "after_sales"
    assert policy_question["handoff_required"] is False
    assert policy_question["action"] == "answer_with_evidence"
    assert ambiguous["clarification_required"] is True
    assert ambiguous["required_slots"] == {}
