import json

from agent.workflow.answer_claim_verifier import AnswerClaimReview, AnswerClaimVerifier
from agent.workflow.quality_gate import QualityGate
from core.llm_client import FakeLLMClient
from monitor.span_recorder import SpanRecorder


def test_quality_gate_consumes_structured_semantic_review():
    result = QualityGate().check(
        "这里不应由 Python 根据自然语言内容决定结果。",
        evidence=[],
        locale="zh",
        claims=[],
        review=AnswerClaimReview(
            decision="handoff",
            blocked_reasons=["unsafe_after_sales_approval"],
        ),
    )

    assert result.decision == "handoff"
    assert result.blocked_reasons == ["unsafe_after_sales_approval"]


def test_quality_gate_never_infers_business_claims_from_answer_text():
    result = QualityGate().check(
        "这款价格是999元，目前有现货，订单状态是已发货。",
        evidence=[],
        locale="zh",
        claims=[],
    )

    assert result.decision == "allow"


def test_answer_claim_verifier_is_registered_as_native_structured_schema():
    result = FakeLLMClient().structured_json(
        "",
        "{}",
        "answer_claim_verifier_v1",
    )

    assert result == {"decision": "allow", "findings": []}


def test_answer_claim_verifier_rejects_span_not_present_in_answer():
    class InvalidSpanLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_claim_verifier_v1"
            return {
                "decision": "rewrite_safe",
                "findings": [
                    {
                        "code": "missing_evidence",
                        "source_span": "不存在的原文片段",
                    }
                ],
            }

    verifier = AnswerClaimVerifier(InvalidSpanLLM(), SpanRecorder("claim-verifier-invalid-span"))

    try:
        verifier.verify(
            answer="该回答只包含可验证的内容。",
            evidence=[],
            claims=[],
            route="product_qa",
            catalog_resolution={},
        )
    except Exception as exc:
        assert str(exc) == "llm_schema_invalid"
    else:
        raise AssertionError("expected verifier to reject an ungrounded source span")


def test_answer_claim_verifier_retries_once_after_local_semantic_contract_rejection():
    class SemanticRetryLLM:
        def __init__(self):
            self.payloads: list[dict] = []

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_claim_verifier_v1"
            self.payloads.append(json.loads(user_prompt))
            if len(self.payloads) == 1:
                return {
                    "decision": "rewrite_safe",
                    "findings": [
                        {
                            "code": "missing_evidence",
                            "source_span": "不在答案中的片段",
                        }
                    ],
                }
            return {"decision": "allow", "findings": []}

    llm = SemanticRetryLLM()
    review = AnswerClaimVerifier(llm, SpanRecorder("claim-verifier-semantic-retry")).verify(
        answer="答案中只有已核验信息。",
        evidence=[],
        claims=[],
        route="product_qa",
        catalog_resolution={},
    )

    assert review.decision == "allow"
    assert len(llm.payloads) == 2
    assert llm.payloads[1]["semantic_contract_retry"] == {
        "attempt": 1,
        "failure_code": "answer_claim_verifier_source_span_invalid",
        "instruction": "上一份输出已通过原生 JSON Schema，但未满足本地语义证明合同。请重新生成完整 answer_claim_verifier_v1 对象，不要输出解释或额外字段。",
    }


def test_answer_claim_verifier_keeps_all_distinct_findings_for_ephemeral_repair_feedback():
    class MultipleFindingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_claim_verifier_v1"
            return {
                "decision": "rewrite_safe",
                "findings": [
                    {"code": "missing_evidence", "source_span": "第一项未经证据支持。"},
                    {"code": "missing_evidence", "source_span": "第二项也未经证据支持。"},
                ],
            }

    review = AnswerClaimVerifier(
        MultipleFindingLLM(),
        SpanRecorder("claim-verifier-all-findings"),
    ).verify(
        answer="第一项未经证据支持。第二项也未经证据支持。",
        evidence=[],
        claims=[],
        route="product_qa",
        catalog_resolution={},
    )

    assert review.blocked_reasons == ["missing_evidence"]
    assert [item["source_span"] for item in review.repair_feedback()] == [
        "第一项未经证据支持。",
        "第二项也未经证据支持。",
    ]


def test_answer_claim_verifier_uses_code_specific_llm_repair_directive():
    class SafetyFindingLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_claim_verifier_v1"
            return {
                "decision": "handoff",
                "findings": [
                    {
                        "code": "sensitive_payment_request",
                        "source_span": "请提供支付密码。",
                    }
                ],
            }

    review = AnswerClaimVerifier(
        SafetyFindingLLM(),
        SpanRecorder("claim-verifier-safety-directive"),
    ).verify(
        answer="请提供支付密码。",
        evidence=[],
        claims=[],
        route="human_handoff",
        catalog_resolution={},
    )

    assert review.repair_feedback() == [
        {
            "code": "sensitive_payment_request",
            "source_span": "请提供支付密码。",
            "instruction": "删除索取敏感支付信息的表述；只保留现有安全流程或人工转接，不得请求密码、验证码或完整支付凭据。",
        }
    ]


def test_answer_claim_verifier_serializes_frozen_catalog_resolution():
    verifier = AnswerClaimVerifier(FakeLLMClient(), SpanRecorder("claim-verifier-frozen-resolution"))

    review = verifier.verify(
        answer="该回答只包含可验证的内容。",
        evidence=[],
        claims=[],
        route="product_qa",
        catalog_resolution={"nested": MappingProxyType({"product_id": "racket-1"})},
    )

    assert review.decision == "allow"


def test_answer_claim_verifier_includes_handoff_context_for_privacy_refusal():
    class ContextCapturingClaimVerifierLLM:
        def __init__(self):
            self.last_payload = None

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "answer_claim_verifier_v1"
            self.last_payload = json.loads(user_prompt)
            return {"decision": "allow", "findings": []}

    llm = ContextCapturingClaimVerifierLLM()
    verifier = AnswerClaimVerifier(llm, SpanRecorder("phase45-handoff-context"))

    review = verifier.verify(
        answer="出于隐私保护，我不能查询其他用户的物流信息，需要本人完成身份核验。",
        evidence=[],
        claims=[],
        route="human_handoff",
        action="handoff",
        risk_flags=["privacy_risk"],
        handoff_required=True,
        locale="zh",
        after_sales_review_state="human_handoff",
        refused_claims=["other_user_logistics"],
        missing_fields=["identity_verification"],
        handoff_reason="privacy_protection",
        catalog_resolution={},
    )

    assert review.decision == "allow"
    assert llm.last_payload["answer_context"] == {
        "route": "human_handoff",
        "action": "handoff",
        "risk_flags": ["privacy_risk"],
        "handoff_required": True,
        "locale": "zh",
        "after_sales_review_state": "human_handoff",
        "refused_claims": ["other_user_logistics"],
        "missing_fields": ["identity_verification"],
        "handoff_reason": "privacy_protection",
    }
from types import MappingProxyType
