from __future__ import annotations

import json

from evaluation.review_qwen3_cases import review_case, review_imported_cases


def _case(dataset: str, category: str, text: str, source_id: str = "case-1"):
    return {
        "case_id": f"qwen3_{dataset}_{source_id}",
        "turns": [{"role": "user", "content": text}],
        "expected": {
            "route": "order_status",
            "agent": "order_status",
            "scenario": "fixture",
            "handoff_required": False,
            "source_route_mapping": {"status": "needs_review", "reasons": []},
        },
        "source": {
            "dataset": dataset,
            "source_id": source_id,
            "original_category": category,
            "original_expected_route": "dynamic",
            "conversion_status": "needs_review",
            "conversion_reasons": [],
        },
    }


def test_review_promotes_specs_boundary_to_product_qa():
    decision = review_case(_case("route_boundary_v26", "specs", "What does 16x19 mean?"))

    assert decision.route == "product_qa"
    assert decision.decision == "approved"
    assert decision.scope == "route_only"


def test_review_uses_primary_question_for_dynamic_stock_vs_shipping():
    stock = review_case(
        _case(
            "route_boundary_v26",
            "dynamic",
            "Can you tell me whether the racket is still in stock? The shipping label may exist.",
        )
    )
    shipping = review_case(
        _case(
            "route_boundary_v26",
            "dynamic",
            "Can you tell me whether the order has shipped? The product may still be in stock.",
        )
    )
    shipping_with_stock_context = review_case(
        _case(
            "route_boundary_v26",
            "dynamic",
            "The item looks reserved like stock moved. Can you check the current shipping status?",
        )
    )

    assert stock.route == "product_qa"
    assert shipping.route == "order_status"
    assert shipping_with_stock_context.route == "order_status"
    assert stock.decision == shipping.decision == "approved"


def test_review_maps_current_product_page_specs_to_product_qa():
    decision = review_case(
        _case(
            "route_boundary_v26",
            "dynamic",
            "On the current product page, does this racquet list a 16x19 string pattern?",
        )
    )

    assert decision.route == "product_qa"


def test_review_prioritizes_after_sales_action_in_shared_dynamic_case():
    decision = review_case(
        _case(
            "shared",
            "dynamic",
            "My exchange is waiting on stock. Can you send the replacement or issue a refund?",
        )
    )

    assert decision.route == "after_sales"
    assert decision.scope == "route_and_workflow_candidate"


def test_review_import_writes_full_reviewed_dataset_and_decisions(tmp_path):
    imported = tmp_path / "imported"
    imported.mkdir()
    auto = [_case("shared", "recommendation", "Recommend a racket.", "auto")]
    review = [_case("shared", "dynamic", "Is it still in stock?", "review")]
    (imported / "qwen3_shared.jsonl").write_text(
        "\n".join(json.dumps(item) for item in auto) + "\n", encoding="utf-8"
    )
    (imported / "qwen3_shared_needs_review.jsonl").write_text(
        "\n".join(json.dumps(item) for item in review) + "\n", encoding="utf-8"
    )

    manifest = review_imported_cases(imported)

    assert manifest["totals"] == {"reviewed_cases": 1, "approved": 1, "needs_manual": 0}
    assert manifest["shared_workflow_v2_manifest"] == str(imported / "qwen3_shared_workflow.manifest.json")
    persisted_manifest = json.loads((imported / "review_manifest.json").read_text(encoding="utf-8"))
    assert persisted_manifest["shared_workflow_v2_manifest"] == manifest["shared_workflow_v2_manifest"]
    output = [
        json.loads(line)
        for line in (imported / "qwen3_shared_reviewed.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(output) == 2
    assert output[1]["source"]["conversion_status"] == "reviewed"
    assert output[1]["expected"]["route"] == "product_qa"
