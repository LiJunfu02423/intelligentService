import json

import pytest

from agent.workflow.recommendation_decision import (
    RecommendationDecisionAgent,
    RecommendationDecisionValidationError,
)


def _candidates():
    return [
        {
            "product_id": "racket-control",
            "display_name": "Control 100",
            "summary": "Control-oriented frame.",
            "evidence_ids": ["racket-control", "price-control"],
            "budget_evaluation": {"status": "within_estimated_budget", "budget_match": True},
        },
        {
            "product_id": "racket-comfort",
            "display_name": "Comfort 100",
            "summary": "Comfort-oriented frame.",
            "evidence_ids": ["racket-comfort", "price-comfort"],
            "budget_evaluation": {"status": "within_estimated_budget", "budget_match": True},
        },
    ]


def test_recommendation_decision_is_llm_selected_and_evidence_bounded():
    class DecisionLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "recommendation_decision_v2"
            payload = json.loads(user_prompt)
            assert [item["product_id"] for item in payload["candidates"]] == [
                "racket-control",
                "racket-comfort",
            ]
            return {
                "user_constraints": [
                    {
                        "constraint_id": "control_preference",
                        "name": "控制取向",
                        "source_span": "偏控制",
                        "priority": "preference",
                    }
                ],
                "candidate_evaluations": [
                    {
                        "product_id": "racket-control",
                        "satisfies": ["control_preference"],
                        "tradeoffs": ["控制取向"],
                        "evidence_ids": ["racket-control", "price-control"],
                    },
                    {
                        "product_id": "racket-comfort",
                        "satisfies": [],
                        "tradeoffs": ["舒适取向"],
                        "evidence_ids": ["racket-comfort"],
                    },
                ],
                "primary_product_id": "racket-control",
                "alternative_product_ids": ["racket-comfort"],
                "clarification_needed": [],
                "decision_reason": "控制取向与候选资料一致。",
            }

    decision = RecommendationDecisionAgent(DecisionLLM()).decide(
        message="预算 200 美元，想要偏控制的球拍",
        slots={"category": "racket", "budget": "200", "budget_currency": "USD"},
        candidates=_candidates(),
        exchange_rate_status="not_requested",
    )

    assert decision.primary_product_id == "racket-control"
    assert decision.alternative_product_ids == ("racket-comfort",)
    assert decision.user_constraints[0].source_span == "偏控制"
    assert decision.to_dict()["candidate_evaluations"][0]["evidence_ids"] == [
        "racket-control",
        "price-control",
    ]


@pytest.mark.parametrize(
    "override",
    [
        {"primary_product_id": "catalog-invented"},
        {
            "candidate_evaluations": [
                {
                    "product_id": "racket-control",
                    "satisfies": ["invented"],
                    "tradeoffs": [],
                    "evidence_ids": ["invented-evidence"],
                },
                {
                    "product_id": "racket-comfort",
                        "satisfies": [],
                    "tradeoffs": [],
                    "evidence_ids": ["racket-comfort"],
                },
            ]
        },
        {
            "user_constraints": [
                {
                    "constraint_id": "invented",
                    "name": "不存在的需求",
                    "source_span": "不存在的原文",
                    "priority": "required",
                }
            ]
        },
    ],
)
def test_recommendation_decision_rejects_unverified_candidate_evidence_or_constraint(override):
    class InvalidDecisionLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            result = {
                "user_constraints": [],
                "candidate_evaluations": [
                    {
                        "product_id": "racket-control",
                        "satisfies": [],
                        "tradeoffs": [],
                        "evidence_ids": ["racket-control"],
                    },
                    {
                        "product_id": "racket-comfort",
                        "satisfies": [],
                        "tradeoffs": [],
                        "evidence_ids": ["racket-comfort"],
                    },
                ],
                "primary_product_id": "racket-control",
                "alternative_product_ids": ["racket-comfort"],
                    "clarification_needed": [],
                "decision_reason": "test",
            }
            result.update(override)
            return result

    with pytest.raises(RecommendationDecisionValidationError):
        RecommendationDecisionAgent(InvalidDecisionLLM()).decide(
            message="想要偏控制的球拍",
            slots={"category": "racket"},
            candidates=_candidates(),
            exchange_rate_status="not_requested",
        )
