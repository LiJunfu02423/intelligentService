from __future__ import annotations

import json

from evaluation.import_qwen3_benchmark import (
    convert_case,
    convert_all,
    convert_dataset,
    map_route,
)
from evaluation.migrate_qwen3_handoff_contract import migrate_case
from evaluation.benchmark_adapter import load_cases
import evaluation.import_qwen3_benchmark as importer


def _row(**overrides):
    row = {
        "id": "V3CASE_TEST_0001",
        "category": "recommendation",
        "messages": [{"role": "user", "content": "Recommend a beginner tennis racket."}],
        "reference_answers": ["Choose a forgiving racket."],
        "rubric": {"intent_units": [{"intent_id": "fit", "must_cover": ["fit reasons"]}]},
        "hard_forbidden_patterns": ["As an AI"],
        "target_max_chars": 170,
        "scene_family": "adult_first_frame_playable",
        "edge_tags": ["recommendation"],
        "entities": {"persona": {"level": "beginner"}},
        "weight": 1.0,
        "expected_route": "product_recommendation",
        "expected_secondary_routes": [],
        "expected_policy_tags": [],
        "expected_trigger_rag": True,
        "expected_retrieval_title_keywords": ["racket"],
        "expected_retrieval_source_keywords": ["product_catalog"],
        "expected_route_legacy": "product_recommendation",
        "expected_secondary_routes_legacy": [],
        "route_contract_version": "v2_4class",
        "route_relabel_reasons": [],
        "expected_handoff": False,
    }
    row.update(overrides)
    return row


def test_convert_case_uses_current_case_contract_and_preserves_quality_metadata():
    case = convert_case(_row(), dataset="shared", source_path="cases/shared.jsonl")

    assert case["case_id"] == "qwen3_shared_V3CASE_TEST_0001"
    assert case["turns"] == [{"role": "user", "content": "Recommend a beginner tennis racket."}]
    assert case["expected"]["route"] == "product_recommendation"
    assert case["expected"]["required_slots"] == {}
    assert "handoff_required" not in case["expected"]
    assert "review_required" not in case["expected"]
    assert case["expected"]["reference_answers"] == ["Choose a forgiving racket."]
    assert case["expected"]["rubric"]["intent_units"][0]["intent_id"] == "fit"
    assert case["source"] == {
        "dataset": "shared",
        "source_path": "cases/shared.jsonl",
        "source_id": "V3CASE_TEST_0001",
        "original_category": "recommendation",
        "original_expected_route": "product_recommendation",
        "conversion_status": "auto",
        "conversion_reasons": [],
        "legacy": {
            "expected_route": "product_recommendation",
            "expected_route_legacy": "product_recommendation",
            "expected_secondary_routes": [],
            "expected_secondary_routes_legacy": [],
            "route_contract_version": "v2_4class",
            "route_relabel_reasons": [],
            "expected_handoff": False,
        },
    }


def test_convert_case_maps_legacy_handoff_to_eventual_review_not_immediate_handoff():
    row = _row(expected_handoff=True)

    case = convert_case(row, dataset="shared", source_path="cases/shared.jsonl")

    assert "handoff_required" not in case["expected"]
    assert case["expected"]["review_required"] is True


def test_migrate_case_replaces_legacy_immediate_handoff_with_review_requirement():
    case = convert_case(_row(expected_handoff=True), dataset="shared", source_path="cases/shared.jsonl")
    case["expected"]["handoff_required"] = True
    case["expected"].pop("review_required")

    migrated, changed = migrate_case(case)

    assert changed is True
    assert "handoff_required" not in migrated["expected"]
    assert migrated["expected"]["review_required"] is True


def test_convert_case_keeps_deterministic_route_remap_active():
    case = convert_case(
        _row(
            category="specs",
            expected_route="knowledge_qa",
            expected_route_legacy="knowledge_qa",
            messages=[{"role": "user", "content": "What does a 16x19 string pattern mean?"}],
        ),
        dataset="shared",
        source_path="cases/shared.jsonl",
    )

    assert case["expected"]["route"] == "product_qa"
    assert case["expected"]["source_route_mapping"]["status"] == "auto"
    assert case["source"]["conversion_status"] == "auto"


def test_map_route_uses_current_product_route_for_legacy_knowledge_specs():
    row = _row(
        category="specs",
        expected_route="knowledge_qa",
        expected_route_legacy="knowledge_qa",
        messages=[{"role": "user", "content": "What does a 16x19 string pattern mean?"}],
    )

    mapping = map_route(row)

    assert mapping.route == "product_qa"
    assert mapping.status == "auto"
    assert mapping.reasons == ["category_specs_to_product_qa"]


def test_map_route_marks_mixed_dynamic_case_for_manual_review():
    row = _row(
        category="dynamic",
        expected_route="live_status_query",
        messages=[
            {
                "role": "user",
                "content": "Check whether my order has shipped and whether the racket is still in stock.",
            }
        ],
    )

    mapping = map_route(row)

    assert mapping.route == "order_status"
    assert mapping.status == "needs_review"
    assert "dynamic_mixed_order_and_inventory_signals" in mapping.reasons


def test_convert_dataset_reports_auto_and_review_cases_without_losing_source_ids():
    rows = [
        _row(id="V3CASE_AUTO", category="recommendation"),
        _row(
            id="V3CASE_REVIEW",
            category="dynamic",
            expected_route="live_status_query",
            messages=[{"role": "user", "content": "Check my order and product availability."}],
        ),
    ]

    converted, summary = convert_dataset(rows, dataset="shared", source_path="shared.jsonl")

    assert [item["source"]["source_id"] for item in converted] == ["V3CASE_AUTO", "V3CASE_REVIEW"]
    assert summary == {"total": 2, "auto": 1, "needs_review": 1}


def test_convert_all_writes_cases_loadable_by_benchmark_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(importer, "DATASET_SPECS", (("fixture", "fixture.jsonl"),))
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / "fixture.jsonl").write_text(
        json.dumps(_row(), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest = convert_all(source_root, tmp_path / "output")
    cases = load_cases(tmp_path / "output" / "qwen3_fixture.jsonl")

    assert manifest["totals"] == {"total": 1, "auto": 1, "needs_review": 0}
    assert len(cases) == 1
    assert cases[0].expected["route"] == "product_recommendation"
    raw = json.loads((tmp_path / "output" / "qwen3_fixture.jsonl").read_text(encoding="utf-8"))
    assert raw["source"]["source_id"] == "V3CASE_TEST_0001"
