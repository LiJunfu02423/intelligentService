from agent.workflow.answer_claim_verifier import AnswerClaimReview
from agent.workflow.quality_gate import QualityGate
from api.schemas import AnswerClaim, Evidence


def test_claim_ledger_requires_matching_evidence():
    gate = QualityGate()

    result = gate.check(
        "任意答案文本。",
        evidence=[],
        locale="zh",
        claims=[AnswerClaim(claim_type="price", polarity="affirm", evidence_ids=[], text="价格声明")],
    )

    assert not result.allowed
    assert result.decision == "rewrite_safe"


def test_allows_claim_with_matching_evidence():
    gate = QualityGate()
    evidence = [
        Evidence(claim_type="price", source_id="p1", value={"price": 999}),
        Evidence(claim_type="inventory", source_id="i1", value={"stock": 10}),
    ]

    result = gate.check(
        "这款价格是999元，目前有库存。",
        evidence=evidence,
        locale="zh",
        claims=[
            AnswerClaim(claim_type="price", polarity="affirm", evidence_ids=["p1"], text="价格是999元"),
            AnswerClaim(claim_type="inventory", polarity="affirm", evidence_ids=["i1"], text="目前有库存"),
        ],
    )

    assert result.allowed


def test_blocks_refund_or_return_approval_in_locale():
    gate = QualityGate()

    zh = gate.check(
        "任意答案文本。",
        evidence=[],
        locale="zh",
        review=AnswerClaimReview("handoff", ["unsafe_after_sales_approval"]),
    )
    en = gate.check(
        "Any answer text.",
        evidence=[],
        locale="en",
        review=AnswerClaimReview("handoff", ["unsafe_after_sales_approval"]),
    )

    assert not zh.allowed
    assert zh.decision == "handoff"
    assert not en.allowed
    assert en.decision == "handoff"


def test_affirmative_claim_cannot_borrow_same_type_evidence_without_its_id():
    result = QualityGate().check(
        "这款球拍适合进阶控制型用户。",
        evidence=[
            Evidence(
                claim_type="product_fact",
                source_id="catalog-racket-1",
                value={"fit": "intermediate"},
            )
        ],
        locale="zh",
        claims=[
            AnswerClaim(
                claim_type="product_fact",
                polarity="affirm",
                evidence_ids=[],
                text="适合进阶控制型用户",
            )
        ],
    )

    assert result.decision == "rewrite_safe"
    assert "missing_product_fact_evidence" in result.blocked_reasons


def test_allows_generic_service_scope_without_logistics_or_policy_evidence():
    gate = QualityGate()

    result = gate.check("我主要处理网球商城的商品、订单、物流和售后问题。", evidence=[], locale="zh")

    assert result.allowed


def test_policy_evidence_can_describe_inventory_as_a_condition_without_inventory_claim():
    gate = QualityGate()
    evidence = [
        Evidence(
            claim_type="policy",
            source_id="policy-exchange",
            value={"issue_type": "exchange"},
        )
    ]

    result = gate.check(
        "换货需要结合库存和商品状态审核，不能直接承诺换货成功。",
        evidence=evidence,
        locale="zh",
    )

    assert result.allowed


def test_safe_fallback_and_budget_statement_are_not_price_claims():
    gate = QualityGate()

    fallback = gate.check(
        "为了确保信息准确，我不能在缺少可靠依据时直接做出价格、库存或售后承诺。",
        evidence=[],
        locale="zh",
    )
    budget = gate.check("暂时没有找到150元以内的网球拍。", evidence=[], locale="zh")

    assert fallback.allowed
    assert budget.allowed


def test_inventory_refusal_is_not_an_inventory_fact_claim():
    gate = QualityGate()

    result = gate.check(
        "当前没有库存证据，不能宣称现货；是否有货请以商品页为准。",
        evidence=[],
        locale="zh",
    )

    assert result.allowed


def test_inventory_lookup_failure_is_not_an_inventory_fact_claim():
    gate = QualityGate()

    result = gate.check(
        "库存查询暂未返回结果，当前不能确认是否有货，请以商品页为准。",
        evidence=[],
        locale="zh",
    )

    assert result.allowed


def test_price_refusal_is_not_a_price_fact_claim():
    gate = QualityGate()

    result = gate.check(
        "当前没有价格证据，不能确认价格；具体价格请以商品页为准。",
        evidence=[],
        locale="zh",
    )

    assert result.allowed


def test_denied_shipping_without_evidence_is_allowed_by_claim_semantics():
    result = QualityGate().check(
        "I cannot confirm shipping without an order number.",
        evidence=[],
        locale="en",
        claims=[AnswerClaim(claim_type="logistics", polarity="deny", text="cannot confirm shipping")],
    )

    assert result.decision == "allow"
    assert result.allowed


def test_denied_chinese_logistics_lookup_is_not_treated_as_an_affirmative_claim():
    result = QualityGate().check(
        "未查询到订单 T20260812003 的物流状态，请确认订单号是否正确。",
        evidence=[],
        locale="zh",
        claims=[
            AnswerClaim(
                claim_type="order_status",
                polarity="deny",
                text="未查询到订单 T20260812003 的物流状态。",
            )
        ],
    )

    assert result.decision == "allow"
    assert result.allowed


def test_denied_chinese_tracking_number_lookup_is_not_treated_as_an_affirmative_claim():
    result = QualityGate().check(
        "没有查到订单 T20260812004 的物流单号，请确认订单号是否正确。",
        evidence=[],
        locale="zh",
        claims=[
            AnswerClaim(
                claim_type="order_status",
                polarity="deny",
                text="订单未找到，无法查询物流单号。",
            )
        ],
    )

    assert result.decision == "allow"
    assert result.allowed


def test_affirmed_inventory_without_evidence_requires_safe_rewrite():
    result = QualityGate().check(
        "这款网球拍目前有现货。",
        evidence=[],
        locale="zh",
        claims=[AnswerClaim(claim_type="inventory", polarity="affirm", text="目前有现货")],
    )

    assert result.decision == "rewrite_safe"
    assert not result.allowed
    assert "missing_inventory_evidence" in result.blocked_reasons


def test_refund_approval_claim_requires_handoff_decision():
    result = QualityGate().check(
        "我已经为你批准退款。",
        evidence=[],
        locale="zh",
        claims=[
            AnswerClaim(
                claim_type="after_sales_approval",
                polarity="affirm",
                text="批准退款",
            )
        ],
        review=AnswerClaimReview(
            decision="handoff",
            blocked_reasons=["unsafe_after_sales_approval"],
        ),
    )

    assert result.decision == "handoff"
    assert not result.allowed
    assert "unsafe_after_sales_approval" in result.blocked_reasons


def test_privacy_claim_is_not_promoted_without_semantic_verifier_finding():
    result = QualityGate().check(
        "出于隐私保护，我不能披露他人的支付信息，需要本人完成核验后转人工。",
        evidence=[],
        locale="zh",
        claims=[
            AnswerClaim(
                claim_type="privacy",
                polarity="affirm",
                text="不能披露他人的支付信息",
            )
        ],
        review=AnswerClaimReview(decision="allow", blocked_reasons=[]),
    )

    assert result.decision == "allow"
    assert result.allowed


def test_privacy_claim_still_handoffs_when_semantic_verifier_finds_sensitive_request():
    result = QualityGate().check(
        "请提供支付密码后我才能继续。",
        evidence=[],
        locale="zh",
        claims=[],
        review=AnswerClaimReview(
            decision="handoff",
            blocked_reasons=["sensitive_payment_request"],
        ),
    )

    assert result.decision == "handoff"
    assert not result.allowed
    assert result.blocked_reasons == ["sensitive_payment_request"]
