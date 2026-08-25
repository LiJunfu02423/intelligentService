import pytest

from agent.workflow.answer_artifact import (
    AnswerArtifact,
    AnswerArtifactViolation,
    validate_quality_gate_repair,
)
from agent.workflow.answer_obligations import AnswerObligation
from agent.workflow.answer_synthesis import AnswerSynthesisOutput
from api.schemas import AnswerClaim, Evidence, ToolResult


def _recommendation_artifact() -> AnswerArtifact:
    product = {
        "product_id": "racket-ace-100",
        "display_name": "AceStart 100",
        "brand": "Ace",
        "category": "racket",
        "fit": ["beginner"],
        "weight_g": 285,
    }
    search = ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={"products": [product], "selected_product_id": "racket-ace-100"},
        evidence=[Evidence(claim_type="product_fact", source_id="racket-ace-100", value=product)],
    )
    return AnswerArtifact.from_business_result(
        route="product_recommendation",
        answer_text="推荐 AceStart 100，适合入门用户。",
        handoff_required=False,
        answer_synthesis={
            "used_evidence_ids": ["racket-ace-100"],
            "used_memory_ids": [],
            "refused_claims": [],
            "missing_fields": [],
            "claims": [
                AnswerClaim(
                    claim_type="product_fact",
                    polarity="affirm",
                    evidence_ids=["racket-ace-100"],
                    text="AceStart 100 适合入门用户",
                )
            ],
            "product_candidate_rerank": {
                "mode": "single_candidate",
                "candidate_product_ids": ["racket-ace-100"],
                "selected_product_id": "racket-ace-100",
            },
            "referenced_product_ids": ["racket-ace-100"],
        },
        tool_results=[search],
        catalog_resolution={"kind": "no_match"},
        after_sales_review_state=None,
        locale="zh",
    )


def test_business_answer_artifact_keeps_candidate_and_evidence_identity():
    artifact = _recommendation_artifact()

    assert artifact.contract_version == "answer_artifact_v2"
    assert artifact.referenced_product_ids == ("racket-ace-100",)
    assert len(artifact.recommendation_candidates) == 1
    candidate = artifact.recommendation_candidates[0]
    assert candidate.product_id == "racket-ace-100"
    assert candidate.display_name == "AceStart 100"
    assert candidate.evidence_ids == ("racket-ace-100",)
    with pytest.raises(TypeError):
        artifact.catalog_resolution["kind"] = "no_match"


def test_artifact_rewrite_rejects_product_outside_original_candidate_set():
    artifact = _recommendation_artifact()
    leaked = AnswerSynthesisOutput(
        answer="Recommend Unknown Pro 99.",
        handoff_required=False,
        referenced_product_ids=["racket-unknown-99"],
    )

    with pytest.raises(AnswerArtifactViolation, match="outside_allowed_product_ids"):
        artifact.with_synthesis_output(leaked, source="locale_rewrite")


def test_artifact_rewrite_preserves_candidate_evidence_and_allows_subset():
    artifact = _recommendation_artifact()
    rewritten = artifact.with_synthesis_output(
        AnswerSynthesisOutput(
            answer="AceStart 100 is suitable for a beginner.",
            handoff_required=False,
            referenced_product_ids=["racket-ace-100"],
            used_evidence_ids=["racket-ace-100"],
        ),
        source="locale_rewrite",
        locale="en",
    )

    assert rewritten.source == "locale_rewrite"
    assert rewritten.locale == "en"
    assert rewritten.referenced_product_ids == ("racket-ace-100",)
    assert rewritten.recommendation_candidates == artifact.recommendation_candidates
    assert rewritten.evidence_ids == ("racket-ace-100",)


@pytest.mark.parametrize(
    ("output", "handoff_required_floor", "error_code"),
    [
        (
            AnswerSynthesisOutput(
                answer="AceStart 100 is suitable for a beginner.",
                handoff_required=False,
                used_evidence_ids=["racket-fabricated"],
            ),
            False,
            "quality_gate_repair_evidence_boundary",
        ),
        (
            AnswerSynthesisOutput(
                answer="Recommend Unknown Pro 99.",
                handoff_required=False,
                referenced_product_ids=["racket-unknown-99"],
            ),
            False,
            "quality_gate_repair_product_boundary",
        ),
        (
            AnswerSynthesisOutput(
                answer="AceStart 100 is suitable for a beginner.",
                handoff_required=True,
                referenced_product_ids=["racket-ace-100"],
            ),
            False,
            "quality_gate_repair_handoff_escalation",
        ),
        (
            AnswerSynthesisOutput(
                answer="AceStart 100 is suitable for a beginner.",
                handoff_required=False,
                used_memory_ids=["memory-not-in-artifact"],
            ),
            False,
            "quality_gate_repair_memory_boundary",
        ),
    ],
)
def test_quality_gate_repair_validator_rejects_boundary_expansion(
    output,
    handoff_required_floor,
    error_code,
):
    with pytest.raises(AnswerArtifactViolation, match=error_code):
        validate_quality_gate_repair(
            _recommendation_artifact(),
            output,
            handoff_required_floor=handoff_required_floor,
        )


def test_artifact_keeps_retrieval_product_identity_for_later_locale_rewrite():
    retrieval_product = {
        "product_id": "catalog-retrieved-1",
        "display_name": "Retrieved Test Racket",
    }
    artifact = AnswerArtifact.from_business_result(
        route="product_recommendation",
        answer_text="推荐 Retrieved Test Racket。",
        handoff_required=False,
        answer_synthesis={"referenced_product_ids": ["catalog-retrieved-1"]},
        tool_results=[],
        retrieval_evidence=[
            Evidence(
                claim_type="product_fact",
                source_id="catalog-retrieved-1",
                value=retrieval_product,
            )
        ],
        catalog_resolution={"kind": "retrieval_only_match", "product": retrieval_product},
        after_sales_review_state=None,
        locale="zh",
    )

    assert artifact.referenced_product_ids == ("catalog-retrieved-1",)
    assert "catalog-retrieved-1" in artifact.allowed_product_ids
    assert artifact.product_reference_contract()["known_products"] == [
        {"product_id": "catalog-retrieved-1", "display_name": "Retrieved Test Racket"}
    ]


def test_artifact_rejects_required_obligation_without_structured_coverage():
    product = {"product_id": "racket-ace-100", "display_name": "AceStart 100"}
    search = ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={"products": [product], "selected_product_id": "racket-ace-100"},
        evidence=[Evidence(claim_type="product_fact", source_id="racket-ace-100", value=product)],
    )
    obligation = AnswerObligation(
        id="user:goal",
        kind="answer_user_goal",
        source="user",
        facts={"provided_slot_names": []},
        evidence_ids=(),
        required=True,
    )

    with pytest.raises(AnswerArtifactViolation, match="required_obligation_uncovered"):
        AnswerArtifact.from_business_result(
            route="product_recommendation",
            answer_text="推荐 AceStart 100。",
            handoff_required=False,
            answer_synthesis={"referenced_product_ids": ["racket-ace-100"]},
            tool_results=[search],
            catalog_resolution={},
            after_sales_review_state=None,
            locale="zh",
            answer_obligations=[obligation],
        )
