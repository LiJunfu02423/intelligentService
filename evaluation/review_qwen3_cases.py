from __future__ import annotations

import argparse
import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.import_qwen3_benchmark import load_jsonl, write_jsonl
from evaluation.qwen3_workflow_benchmark import build_shared_workflow_v2


SERVICE_TERMS = (
    "refund",
    "return",
    "exchange",
    "exchang",
    "warranty",
    "cancel",
    "address",
    "invoice",
    "intercept",
)
SPEC_TERMS = (
    "string pattern",
    "balance point",
    "weight",
    "frame weight",
    "strung weight",
    "grip size",
    "pre-strung",
    "head size",
    "beam width",
    "stiffness",
)
PRODUCT_TERMS = (
    "in stock",
    "stock",
    "available",
    "availability",
    "price",
    "promo",
    "discount",
    "cart",
    "checkout",
    "back in stock",
    "ship out today",
    "ship today",
    "same-day",
    "same day",
    "eta",
)
STATUS_TERMS = (
    "tracking",
    "shipped",
    "shipping status",
    "shipment",
    "package",
    "carrier",
    "warehouse",
    "pending",
    "where is",
    "where my",
)


@dataclass(frozen=True)
class ReviewDecision:
    route: str
    decision: str
    scope: str
    confidence: float
    rationale: str


def review_case(case: dict[str, Any]) -> ReviewDecision:
    source = case.get("source") if isinstance(case.get("source"), dict) else {}
    dataset = str(source.get("dataset") or "")
    category = str(source.get("original_category") or "").lower()
    text = _user_text(case).lower()

    if dataset.startswith("route_boundary"):
        route = _review_boundary_route(category, text)
        if route is None:
            return ReviewDecision("general_chat", "needs_manual", "route_only", 0.0, "unsupported_boundary_category")
        return ReviewDecision(
            route,
            "approved",
            "route_only",
            _boundary_confidence(category, text),
            f"boundary_category_and_primary_question_to_{route}",
        )

    if dataset == "shared" and category == "dynamic":
        route = _review_shared_dynamic(text)
        return ReviewDecision(
            route,
            "approved",
            "route_and_workflow_candidate",
            0.9,
            f"shared_dynamic_primary_intent_to_{route}",
        )

    return ReviewDecision(
        str(case.get("expected", {}).get("route") or "general_chat"),
        "needs_manual",
        "route_only",
        0.0,
        "no_review_policy_for_dataset",
    )


def review_imported_cases(imported_dir: str | Path) -> dict[str, Any]:
    imported_dir = Path(imported_dir)
    review_paths = sorted(imported_dir.glob("qwen3_*_needs_review.jsonl"))
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    decisions: list[dict[str, Any]] = []
    dataset_reports: list[dict[str, Any]] = []

    for review_path in review_paths:
        review_rows = load_jsonl(review_path)
        if not review_rows:
            continue
        dataset = str(review_rows[0].get("source", {}).get("dataset") or "")
        if not dataset:
            raise ValueError(f"review case has no source.dataset: {review_path}")
        auto_path = imported_dir / f"qwen3_{dataset}.jsonl"
        auto_rows = load_jsonl(auto_path) if auto_path.is_file() else []
        reviewed_rows: list[dict[str, Any]] = []
        approved = 0
        needs_manual = 0
        for case in review_rows:
            decision = review_case(case)
            source_id = str(case.get("source", {}).get("source_id") or case.get("case_id") or "")
            decisions.append(
                {
                    "dataset": dataset,
                    "source_id": source_id,
                    "case_id": case.get("case_id"),
                    "decision": decision.decision,
                    "reviewed_route": decision.route,
                    "scope": decision.scope,
                    "confidence": decision.confidence,
                    "rationale": decision.rationale,
                    "original_route": case.get("source", {}).get("original_expected_route"),
                    "original_category": case.get("source", {}).get("original_category"),
                }
            )
            if decision.decision == "approved":
                approved += 1
                reviewed_rows.append(_apply_review_decision(case, decision))
            else:
                needs_manual += 1
                reviewed_rows.append(copy.deepcopy(case))

        all_rows = sorted(auto_rows + reviewed_rows, key=lambda item: str(item.get("case_id") or ""))
        output_path = imported_dir / f"qwen3_{dataset}_reviewed.jsonl"
        write_jsonl(output_path, all_rows)
        by_dataset[dataset] = reviewed_rows
        dataset_reports.append(
            {
                "dataset": dataset,
                "review_input": str(review_path),
                "reviewed_output": str(output_path),
                "reviewed_cases": len(review_rows),
                "approved": approved,
                "needs_manual": needs_manual,
                "reviewed_total_output_cases": len(all_rows),
            }
        )

    manifest = {
        "schema_version": "intelligentServer.qwen3_review.v1",
        "reviewer": "evaluation.review_qwen3_cases",
        "policy_version": "primary_intent_route_review_v1",
        "reviewed_datasets": dataset_reports,
        "totals": {
            "reviewed_cases": sum(item["reviewed_cases"] for item in dataset_reports),
            "approved": sum(item["approved"] for item in dataset_reports),
            "needs_manual": sum(item["needs_manual"] for item in dataset_reports),
        },
        "notes": [
            "route_boundary cases are approved for route-only evaluation, not answer-quality scoring by default.",
            "shared dynamic cases are workflow candidates, but service operations still depend on policy/tool capability.",
            "reviewed outputs retain source and original conversion metadata.",
        ],
    }
    if any(item["dataset"] == "shared" for item in dataset_reports):
        manifest["shared_workflow_v2_manifest"] = str(build_shared_workflow_v2(imported_dir))
    write_jsonl(imported_dir / "review_decisions.jsonl", decisions)
    (imported_dir / "review_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _review_boundary_route(category: str, text: str) -> str | None:
    if category == "offtopic":
        return "out_of_scope"
    if category == "specs":
        return "product_qa"
    if category == "after_sales":
        return "after_sales"
    if category != "dynamic":
        return None

    if _has_any(text, SPEC_TERMS):
        return "product_qa"
    if _has_shipping_status_intent(text):
        return "order_status"
    primary_question = _primary_question(text)
    if _has_any(text, SERVICE_TERMS):
        return "after_sales"
    if _has_any(primary_question, PRODUCT_TERMS):
        return "product_qa"
    if _has_any(primary_question, STATUS_TERMS) or "order" in primary_question:
        return "order_status"
    if _has_any(text, PRODUCT_TERMS):
        return "product_qa"
    return "order_status"


def _review_shared_dynamic(text: str) -> str:
    if _has_any(text, SERVICE_TERMS):
        return "after_sales"
    if _has_any(text, PRODUCT_TERMS):
        return "product_qa"
    if "back" in text:
        return "product_qa"
    return "order_status"


def _has_shipping_status_intent(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "shipping status",
            "has shipped",
            "actually shipped",
            "where is my order",
            "where my order",
            "where my package",
            "where the package",
        )
    )


def _apply_review_decision(case: dict[str, Any], decision: ReviewDecision) -> dict[str, Any]:
    reviewed = copy.deepcopy(case)
    expected = reviewed.setdefault("expected", {})
    source = reviewed.setdefault("source", {})
    expected["route"] = decision.route
    expected["agent"] = decision.route
    mapping = expected.setdefault("source_route_mapping", {})
    mapping["current_route"] = decision.route
    mapping["status"] = "reviewed"
    mapping["review_decision"] = decision.decision
    mapping["review_scope"] = decision.scope
    mapping["review_confidence"] = decision.confidence
    mapping["review_rationale"] = decision.rationale
    source["conversion_status"] = "reviewed"
    source["review"] = {
        "decision": decision.decision,
        "scope": decision.scope,
        "confidence": decision.confidence,
        "rationale": decision.rationale,
    }
    return reviewed


def _primary_question(text: str) -> str:
    parts = re.split(r"[?!.]", text, maxsplit=1)
    return parts[0].strip()


def _boundary_confidence(category: str, text: str) -> float:
    if category in {"offtopic", "specs", "after_sales"}:
        return 1.0
    primary = _primary_question(text)
    if _has_any(primary, PRODUCT_TERMS) or _has_any(primary, STATUS_TERMS):
        return 0.95
    return 0.85


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _user_text(case: dict[str, Any]) -> str:
    turns = case.get("turns") if isinstance(case.get("turns"), list) else []
    return "\n".join(
        str(turn.get("content") or "")
        for turn in turns
        if isinstance(turn, dict) and str(turn.get("role") or "").lower() == "user"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review Qwen3 imported needs_review cases")
    parser.add_argument(
        "--imported-dir",
        default=str(Path(__file__).resolve().parent / "cases" / "imported" / "qwen3_tennisagent"),
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest = review_imported_cases(args.imported_dir)
    print(json.dumps(manifest["totals"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
