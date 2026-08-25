from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


CURRENT_ROUTES = frozenset(
    {
        "product_recommendation",
        "product_qa",
        "order_status",
        "after_sales",
        "human_handoff",
        "out_of_scope",
    }
)

DATASET_SPECS = (
    ("shared", "customer_service_v3_holdout_shared.jsonl"),
    ("route_boundary_v26", "route_boundary_holdout_v26_primary.jsonl"),
    ("retrieval_stratified12", "retrieval_stratified12_current_v4.jsonl"),
    ("recommendation_quality", "recommendation_answer_quality_pack_v1.jsonl"),
    ("string_durability", "stage2_string_durability_smoke.jsonl"),
)

_ORDER_SIGNALS = (
    "order",
    "tracking",
    "shipped",
    "shipment",
    "carrier",
    "refund",
    "return",
    "exchange",
    "cancel",
    "address",
    "invoice",
    "warehouse",
    "intercept",
)
_INVENTORY_SIGNALS = (
    "in stock",
    "stock",
    "available",
    "availability",
    "price",
    "promo",
    "discount",
    "cart",
    "checkout",
)
_AFTER_SALES_SIGNALS = (
    "refund",
    "return",
    "exchange",
    "warranty",
    "cancel",
    "address",
    "invoice",
    "intercept",
)


@dataclass(frozen=True)
class RouteMapping:
    route: str
    status: str
    reasons: list[str]


def map_route(row: dict[str, Any]) -> RouteMapping:
    """Map Qwen3's historical route contract to intelligentServer's route contract.

    This is dataset normalization, not runtime routing. Ambiguous dynamic cases are
    retained with a review status instead of being silently treated as gold labels.
    """

    category = _normalized(row.get("category"))
    original_route = _normalized(row.get("expected_route"))
    text = _user_text(row).lower()

    if category == "recommendation":
        return _mapped("product_recommendation", original_route, "category_recommendation_to_product_recommendation")
    if category in {"specs", "product_safe"}:
        return _mapped("product_qa", original_route, f"category_{category}_to_product_qa")
    if category == "after_sales":
        return _mapped("after_sales", original_route, "category_after_sales_to_after_sales")
    if category == "offtopic":
        return _mapped("out_of_scope", original_route, "category_offtopic_to_out_of_scope")
    if category == "dynamic":
        return _map_dynamic(text, row)

    return _legacy_route_with_review(original_route, category)


def convert_case(row: dict[str, Any], *, dataset: str, source_path: str) -> dict[str, Any]:
    mapping = map_route(row)
    reasons = list(mapping.reasons)
    if dataset.startswith("route_boundary"):
        reasons.append("boundary_holdout_requires_current_taxonomy_review")
    conversion_status = "needs_review" if mapping.status == "needs_review" or dataset.startswith("route_boundary") else "auto"

    expected: dict[str, Any] = {
        "route": mapping.route,
        "required_slots": {},
        "agent": mapping.route,
        "scenario": str(row.get("scene_family") or row.get("category") or "qwen3_import"),
    }
    if row.get("expected_handoff") is True:
        expected["review_required"] = True
    for key in (
        "reference_answers",
        "rubric",
        "hard_forbidden_patterns",
        "target_max_chars",
        "edge_tags",
        "entities",
        "weight",
        "expected_secondary_routes",
        "expected_policy_tags",
        "expected_trigger_rag",
        "expected_retrieval_title_keywords",
        "expected_retrieval_source_keywords",
    ):
        if key in row:
            expected[key] = row[key]

    expected["source_route_mapping"] = {
        "current_route": mapping.route,
        "status": conversion_status,
        "reasons": reasons,
    }

    return {
        "case_id": f"qwen3_{dataset}_{row.get('id')}",
        "turns": _normalize_turns(row.get("messages")),
        "expected": expected,
        "source": {
            "dataset": dataset,
            "source_path": source_path,
            "source_id": str(row.get("id") or ""),
            "original_category": str(row.get("category") or ""),
            "original_expected_route": str(row.get("expected_route") or ""),
            "conversion_status": conversion_status,
            "conversion_reasons": reasons,
            "legacy": {
                "expected_route": row.get("expected_route"),
                "expected_route_legacy": row.get("expected_route_legacy"),
                "expected_secondary_routes": row.get("expected_secondary_routes", []),
                "expected_secondary_routes_legacy": row.get("expected_secondary_routes_legacy", []),
                "route_contract_version": row.get("route_contract_version"),
                "route_relabel_reasons": row.get("route_relabel_reasons", []),
                "expected_handoff": row.get("expected_handoff"),
            },
        },
    }


def convert_dataset(
    rows: Iterable[dict[str, Any]], *, dataset: str, source_path: str
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    converted = [convert_case(row, dataset=dataset, source_path=source_path) for row in rows]
    summary = {
        "total": len(converted),
        "auto": sum(item["source"]["conversion_status"] == "auto" for item in converted),
        "needs_review": sum(item["source"]["conversion_status"] == "needs_review" for item in converted),
    }
    return converted, summary


def convert_all(source_root: str | Path, output_dir: str | Path) -> dict[str, Any]:
    source_root = Path(source_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_reports: list[dict[str, Any]] = []

    for dataset, filename in DATASET_SPECS:
        input_path = source_root / filename
        if not input_path.is_file():
            raise FileNotFoundError(f"Qwen3 benchmark input not found: {input_path}")
        rows = load_jsonl(input_path)
        relative_source = str(Path("Qwen3-tennisAgent/benchmark/cases") / filename)
        converted, summary = convert_dataset(rows, dataset=dataset, source_path=relative_source)
        active_cases = [item for item in converted if item["source"]["conversion_status"] == "auto"]
        review_cases = [item for item in converted if item["source"]["conversion_status"] == "needs_review"]
        active_path = output_dir / f"qwen3_{dataset}.jsonl"
        review_path = output_dir / f"qwen3_{dataset}_needs_review.jsonl"
        write_jsonl(active_path, active_cases)
        write_jsonl(review_path, review_cases)
        dataset_reports.append(
            {
                "dataset": dataset,
                "input": str(input_path),
                "active_output": str(active_path),
                "review_output": str(review_path),
                **summary,
                "active_output_cases": len(active_cases),
                "review_output_cases": len(review_cases),
            }
        )

    manifest = {
        "schema_version": "intelligentServer.case.v1",
        "converter": "evaluation.import_qwen3_benchmark",
        "converter_version": "1",
        "source_root": str(source_root),
        "output_dir": str(output_dir),
        "current_routes": sorted(CURRENT_ROUTES),
        "active_cases_are_safe_for_automatic_evaluation": True,
        "datasets": dataset_reports,
        "totals": {
            "total": sum(item["total"] for item in dataset_reports),
            "auto": sum(item["auto"] for item in dataset_reports),
            "needs_review": sum(item["needs_review"] for item in dataset_reports),
        },
        "notes": [
            "active_output files contain only cases whose route mapping is auto.",
            "needs_review files preserve cases that require current taxonomy review.",
            "specialized datasets may overlap with the shared dataset and should not be blindly concatenated.",
            "blueprints, reports, predictions, residual replay outputs and empty aux files are not imported.",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def _map_dynamic(text: str, row: dict[str, Any]) -> RouteMapping:
    has_order = any(signal in text for signal in _ORDER_SIGNALS)
    has_inventory = any(signal in text for signal in _INVENTORY_SIGNALS)
    if has_order and has_inventory:
        return RouteMapping(
            "order_status",
            "needs_review",
            ["dynamic_mixed_order_and_inventory_signals"],
        )
    if has_inventory:
        return RouteMapping("product_qa", "auto", ["dynamic_inventory_to_product_qa"])
    if has_order:
        if any(signal in text for signal in _AFTER_SALES_SIGNALS):
            return RouteMapping("after_sales", "auto", ["dynamic_service_signal_to_after_sales"])
        return RouteMapping("order_status", "auto", ["dynamic_order_signal_to_order_status"])
    service_case = row.get("entities", {}).get("order", {}).get("service_case", {})
    if isinstance(service_case, dict) and service_case.get("intent"):
        return RouteMapping("after_sales", "needs_review", ["dynamic_service_case_metadata_requires_review"])
    return RouteMapping("order_status", "needs_review", ["dynamic_without_disambiguating_signal"])


def _legacy_route_with_review(original_route: str, category: str) -> RouteMapping:
    legacy_map = {
        "product_recommendation": "product_recommendation",
        "knowledge_qa": "product_qa",
        "knowledge": "product_qa",
        "live_status_query": "order_status",
        "dynamic": "order_status",
        "service": "after_sales",
        "offtopic": "out_of_scope",
    }
    route = legacy_map.get(original_route, "out_of_scope")
    reason = "unknown_category_requires_manual_route_review"
    if original_route in legacy_map:
        reason = "legacy_route_without_supported_category_context"
    if category:
        reason = f"{reason}:{category}"
    return RouteMapping(route, "needs_review", [reason])


def _mapped(route: str, original_route: str, reason: str) -> RouteMapping:
    if original_route == route:
        return RouteMapping(route, "auto", [])
    return RouteMapping(route, "auto", [reason])


def _normalize_turns(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, list):
        return []
    turns = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip()
        content = message.get("content")
        if role and isinstance(content, str):
            turns.append({"role": role, "content": content})
    return turns


def _user_text(row: dict[str, Any]) -> str:
    return "\n".join(
        turn["content"]
        for turn in _normalize_turns(row.get("messages"))
        if turn["role"].lower() == "user"
    )


def _normalized(value: Any) -> str:
    return str(value or "").strip().lower()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Qwen3 benchmark cases to intelligentServer case format")
    parser.add_argument("--source-root", required=True, help="Qwen3 benchmark/cases directory")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "cases" / "imported" / "qwen3_tennisagent"),
        help="intelligentServer output directory",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest = convert_all(args.source_root, args.output_dir)
    print(json.dumps(manifest["totals"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
