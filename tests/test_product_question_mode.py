import pytest

from agent.workflow.answer_synthesis import (
    AnswerSynthesisInput,
    EvidenceConstrainedAnswerSynthesisAgent,
    LLMAnswerSynthesisAgent,
)
from agent.workflow.catalog_resolution import resolve_catalog_resolution
from api.schemas import ToolResult
from core.llm_client import LLMServiceUnavailable


def _product_search(*, entity_kind: str, products: list[dict]) -> ToolResult:
    return ToolResult(
        tool_name="product_search",
        source_system="product_catalog",
        status="ok",
        data={
            "products": products,
            "entity_match": {"kind": entity_kind, "selected_product_id": None},
        },
    )


def test_catalog_resolution_does_not_make_a_textual_product_question_decision():
    resolution = resolve_catalog_resolution([], [], query="Nike 网球鞋现在有货吗？", route="product_qa")

    assert resolution.kind == "no_match"
    assert "product_question_mode" not in resolution.to_dict()


def test_category_advice_does_not_force_sku_when_llm_has_a_safe_general_answer():
    class GeneralAdviceLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "不同 Babolat 鞋款的楦型会有差异；试穿时建议预留半个拇指宽度，并优先以商品页尺码表为准。",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "claims": [],
            }

    output = LLMAnswerSynthesisAgent(GeneralAdviceLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="Babolat 网球鞋尺码偏大还是偏小？",
            route="product_qa",
            action="answer_with_evidence",
            risk_flags=[],
            slots={"brand": "Babolat", "category": "shoes"},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="zh",
            catalog_resolution={"kind": "no_match"},
        )
    )

    assert "尺码表" in output.answer
    assert "SKU" not in output.answer
    assert output.missing_fields == []


def test_category_advice_without_llm_is_unavailable_instead_of_using_catalog_template():
    products = [
        {
            "product_id": "wilson-blade-98",
            "display_name": "Wilson Blade 98",
            "brand": "Wilson",
            "category": "racket",
            "summary": "偏控制取向的成人网球拍。",
        }
    ]

    with pytest.raises(LLMServiceUnavailable, match="answer_synthesis_requires_llm"):
        EvidenceConstrainedAnswerSynthesisAgent().synthesize(
            route="product_qa",
            slots={"brand": "Wilson", "category": "racket"},
            tool_results=[_product_search(entity_kind="ambiguous", products=products)],
            locale="zh",
            message="Wilson 网球拍的重量和规格是多少？",
        )


def test_catalog_no_match_does_not_replace_llm_output_with_a_keyword_template():
    class IncorrectEntityLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "answer": "Nike 网球鞋目前有货。",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": [],
                "refused_claims": [],
                "missing_fields": [],
                "claims": [],
            }

    output = LLMAnswerSynthesisAgent(IncorrectEntityLLM()).synthesize(
        AnswerSynthesisInput(
            user_message="Nike 网球鞋现在有货吗？",
            route="product_qa",
            action="answer_with_evidence",
            risk_flags=[],
            slots={"brand": "Nike", "category": "shoes"},
            tool_results=[],
            evidence=[],
            memory_items=[],
            domain_sop="",
            locale="zh",
            catalog_resolution={"kind": "no_match"},
        )
    )

    assert output.answer == "Nike 网球鞋目前有货。"
    assert output.missing_fields == []
