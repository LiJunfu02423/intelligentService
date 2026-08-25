from agent.workflow.catalog_resolution import resolve_catalog_resolution, resolve_product_entity
from api.schemas import Evidence, ToolResult
from mcp.catalog_repository import CatalogRepository
from mcp.tools.product_tools import search_products


def _tour_xt_evidence() -> Evidence:
    return Evidence(
        claim_type="product_fact",
        source_id="bag_head_tour_xt_12_can",
        value={
            "product_id": "bag_head_tour_xt_12_can",
            "display_name": "HEAD Tour XT - 12-Can Case",
            "brand": "HEAD",
            "category": "bag",
            "summary": "可容纳 12 罐网球的训练用球包。",
            "fit": ["适合团队训练和高频补给场景。"],
        },
    )


def test_retrieval_only_match_allows_product_facts_but_not_live_facts():
    resolution = resolve_catalog_resolution(
        tool_results=[
            ToolResult(
                tool_name="product_search",
                source_system="product_catalog",
                status="not_found",
                safe_user_message="暂时没有找到匹配商品。",
            )
        ],
        retrieval_evidence=[_tour_xt_evidence()],
        query="HEAD Tour XT 12 Can 的规格和库存",
    )

    assert resolution.kind == "retrieval_only_match"
    assert resolution.product_id == "bag_head_tour_xt_12_can"
    assert resolution.allowed_claim_types == frozenset({"product_fact"})


def test_static_retrieval_only_quality_gate_rewrite_path_is_removed():
    from agent.workflow.answer_synthesis import EvidenceConstrainedAnswerSynthesisAgent

    assert not hasattr(EvidenceConstrainedAnswerSynthesisAgent, "rewrite_safe")


def test_selected_candidate_with_different_model_is_not_an_exact_entity_match():
    resolution = resolve_catalog_resolution(
        tool_results=[
            ToolResult(
                tool_name="product_search",
                source_system="product_catalog",
                status="ok",
                data={
                    "products": [
                        {
                            "product_id": "racket_wilson_blade_100l_v9_g4",
                            "display_name": "Wilson Blade 100L V9 - 4 1/2 Grip",
                            "brand": "Wilson",
                            "category": "racket",
                            "aliases": ["Wilson Blade 100L V9", "Blade 100L"],
                        }
                    ],
                    "selected_product_id": "racket_wilson_blade_100l_v9_g4",
                },
            )
        ],
        retrieval_evidence=[],
        query="Wilson Blade 98 网球拍现在有货吗？",
    )

    assert resolution.kind == "no_match"


def test_product_search_prefers_exact_entity_over_conflicting_category_slot():
    result = search_products(
        query="HEAD Tour XT 12 Can 网球包的规格",
        category="bag",
        catalog_repository=CatalogRepository(),
    )

    assert result.status == "ok"
    assert result.data["entity_match"]["kind"] == "exact"
    assert result.data["entity_match"]["category_conflict"] is True
    assert result.data["products"][0]["product_id"] == "ball_head_tour_xt_case12"
    assert result.data["products"][0]["category"] == "ball"


def test_brand_only_product_reference_is_ambiguous_not_no_match():
    result = resolve_product_entity(
        "Wilson网球拍的重量和规格是多少？",
        [
            {"product_id": "wilson_blade_98", "display_name": "Wilson Blade 98"},
            {"product_id": "wilson_blade_100l", "display_name": "Wilson Blade 100L"},
        ],
        requested_category="racket",
    )

    assert result["kind"] == "ambiguous"


def test_product_entity_resolution_ignores_conversational_noise_and_keeps_grip_variant():
    result = resolve_product_entity(
        "HEAD Speed MP 2024 - 4 1/2 Grip is not a junior racquet. I need to confirm the adult frame before I order.",
        [
            {
                "product_id": "racket_head_speed_mp_2024_g4",
                "display_name": "HEAD Speed MP 2024 - 4 1/2 Grip",
                "aliases": ["HEAD Speed MP 2024", "Speed MP 2024"],
                "category": "racket",
            },
            {
                "product_id": "racket_head_speed_mp_2024_g2",
                "display_name": "HEAD Speed MP 2024 - 4 1/4 Grip",
                "aliases": ["HEAD Speed MP 2024", "Speed MP 2024"],
                "category": "racket",
            },
        ],
        requested_category="racket",
    )

    assert result["kind"] == "exact"
    assert result["selected_product_id"] == "racket_head_speed_mp_2024_g4"


def test_named_comparison_products_remain_verified_references_when_candidate_filters_exclude_them():
    result = search_products(
        query=(
            "I am a beginner choosing between the Babolat Pure Aero 100 and the "
            "HEAD Extreme MP 2024. Which is easier to use?"
        ),
        category="racket",
        brand="Head",
        skill_level="beginner",
        catalog_repository=CatalogRepository(),
    )

    assert result.status == "not_found"
    assert result.data["products"] == []
    assert {
        item["product_id"] for item in result.data["referenced_products"]
    } == {
        "racket_babolat_pure_aero_100_g4",
        "racket_head_extreme_mp_2024_g4",
    }
    assert {item.source_id for item in result.evidence} == {
        "racket_babolat_pure_aero_100_g4",
        "racket_head_extreme_mp_2024_g4",
    }


def test_catalog_resolution_keeps_multi_product_references_as_product_fact_only():
    first = {
        "product_id": "racket_babolat_pure_aero_100_g4",
        "display_name": "Babolat Pure Aero 100 - 4 1/2 Grip",
        "brand": "Babolat",
        "category": "racket",
    }
    second = {
        "product_id": "racket_head_extreme_mp_2024_g4",
        "display_name": "HEAD Extreme MP 2024 - 4 1/2 Grip",
        "brand": "Head",
        "category": "racket",
    }
    resolution = resolve_catalog_resolution(
        tool_results=[
            ToolResult(
                tool_name="product_search",
                source_system="product_catalog",
                status="not_found",
                data={"products": [], "referenced_products": [first, second]},
                evidence=[
                    Evidence(claim_type="product_fact", source_id=first["product_id"], value=first),
                    Evidence(claim_type="product_fact", source_id=second["product_id"], value=second),
                ],
            )
        ],
        retrieval_evidence=[],
        query="Compare the Babolat Pure Aero 100 and HEAD Extreme MP 2024",
    )

    assert resolution.kind == "referenced_tool_matches"
    assert resolution.referenced_product_ids == [first["product_id"], second["product_id"]]
    assert resolution.allowed_claim_types == frozenset({"product_fact"})


def test_recommendation_catalog_resolution_keeps_reranked_candidate_identity():
    first = {
        "product_id": "racket_recommendation_first",
        "display_name": "First Candidate 100",
        "category": "racket",
    }
    second = {
        "product_id": "racket_recommendation_second",
        "display_name": "Second Candidate 98",
        "category": "racket",
    }
    resolution = resolve_catalog_resolution(
        tool_results=[
            ToolResult(
                tool_name="product_search",
                source_system="product_catalog",
                status="ok",
                data={
                    "products": [first, second],
                    "selected_product_id": first["product_id"],
                },
                evidence=[
                    Evidence(claim_type="product_fact", source_id=first["product_id"], value=first),
                    Evidence(claim_type="product_fact", source_id=second["product_id"], value=second),
                ],
            )
        ],
        retrieval_evidence=[],
        query="推荐一支适合新手的网球拍",
        route="product_recommendation",
    )

    assert resolution.kind == "recommendation_candidates"
    assert resolution.product_id == first["product_id"]
    assert resolution.recommendation_candidate_ids == [first["product_id"], second["product_id"]]
    assert resolution.evidence_ids == [first["product_id"], second["product_id"]]
