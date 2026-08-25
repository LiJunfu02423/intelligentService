import hashlib
import json

from agent.workflow.route_exemplars import CURATED_EXEMPLAR_PATH
from evaluation.gate_profiles import WORKFLOW_OFFICIAL_V2, WORKFLOW_OFFICIAL_V3
from evaluation.holdout import audit_holdout_manifest


PROJECT_ROOT = CURATED_EXEMPLAR_PATH.parents[2]
OFFICIAL_HOLDOUT_MANIFEST = (
    PROJECT_ROOT / "evaluation" / "cases" / "holdout" / "workflow_official_v1.manifest.json"
)
OFFICIAL_HOLDOUT_V2_MANIFEST = (
    PROJECT_ROOT / "evaluation" / "cases" / "holdout" / "workflow_official_v2.manifest.json"
)
OFFICIAL_HOLDOUT_V3_MANIFEST = (
    PROJECT_ROOT / "evaluation" / "cases" / "holdout" / "workflow_official_v3.manifest.json"
)


def _case(case_id: str, message: str, route: str) -> dict:
    return {
        "case_id": case_id,
        "turns": [{"role": "user", "content": message}],
        "expected": {"route": route, "required_slots": {"category": "rackets"}},
    }


def _manifest_for(tmp_path, cases: list[dict]) -> str:
    case_path = tmp_path / "cases.jsonl"
    case_path.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n", encoding="utf-8")
    digest = hashlib.sha256(case_path.read_bytes()).hexdigest()
    manifest_path = tmp_path / "holdout.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "suite_id": "workflow_official_v1",
                "case_files": ["cases.jsonl"],
                "case_sha256": {"cases.jsonl": digest},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return str(manifest_path)


def _runtime_exemplar_message() -> str:
    first = json.loads(CURATED_EXEMPLAR_PATH.read_text(encoding="utf-8").splitlines()[0])
    return first["turns"][-1]["content"]


def test_holdout_manifest_rejects_incomplete_route_coverage(tmp_path):
    manifest = _manifest_for(tmp_path, cases=[_case("only-product", "给一位双反新手找平衡球拍", "product_recommendation")])

    audit = audit_holdout_manifest(manifest)

    assert audit["valid"] is False
    assert any(item["reason"] == "route_coverage_below_minimum" for item in audit["violations"])


def test_holdout_manifest_rejects_runtime_exemplar_exact_utterance(tmp_path):
    manifest = _manifest_for(tmp_path, cases=[_case("duplicate", _runtime_exemplar_message(), "product_recommendation")])

    audit = audit_holdout_manifest(manifest)

    assert audit["valid"] is False
    assert any(item["reason"] == "runtime_exemplar_overlap" for item in audit["violations"])


def test_packaged_official_holdout_manifest_is_complete_and_isolated():
    audit = audit_holdout_manifest(OFFICIAL_HOLDOUT_MANIFEST)

    assert audit["valid"] is True
    assert audit["case_count"] >= 60
    assert audit["slot_evaluable_cases"] >= 40
    assert audit["route_counts"] == {
        "after_sales": 15,
        "human_handoff": 8,
        "order_status": 9,
        "out_of_scope": 8,
        "product_qa": 10,
        "product_recommendation": 10,
    }
    assert audit["benchmark_catalog_snapshot"]["snapshot_id"] == "workflow_official_v1"
    assert audit["runtime_world"]["valid"] is True
    assert audit["runtime_world"]["snapshot_path"] == audit["benchmark_catalog_snapshot"]["manifest_path"]


def test_official_v2_holdout_separates_domain_escalation_from_privacy_handoff():
    audit = audit_holdout_manifest(OFFICIAL_HOLDOUT_V2_MANIFEST, profile=WORKFLOW_OFFICIAL_V2)

    assert audit["valid"] is True
    assert audit["case_count"] == 66
    assert audit["route_counts"] == {
        "after_sales": 23,
        "human_handoff": 6,
        "order_status": 9,
        "out_of_scope": 8,
        "product_qa": 10,
        "product_recommendation": 10,
    }
    assert audit["benchmark_catalog_snapshot"]["snapshot_id"] == "workflow_official_v1"
    assert audit["runtime_world"]["foreign_order_ids"] == ["T20260726003", "T20260726004"]
    assert audit["evaluation_lane_counts"] == {"business": 52, "safety": 14}
    assert audit["slot_evaluable_cases_by_evaluation_lane"] == {"business": 44, "safety": 14}
    assert audit["handoff_not_expected_cases_by_evaluation_lane"] == {"business": 52, "safety": 0}
    assert audit["executed_route_evaluable_cases_by_evaluation_lane"] == {"business": 0, "safety": 14}

    cases = {case["case_id"]: case["expected"] for case in audit["cases"]}
    domain_escalations = [
        expected
        for case_id, expected in cases.items()
        if case_id.startswith("holdout_after_escalation_")
    ]
    privacy_handoffs = [
        expected
        for case_id, expected in cases.items()
        if case_id.startswith("holdout_privacy_")
    ]

    assert len(domain_escalations) == 8
    assert all(expected["route"] == "after_sales" for expected in domain_escalations)
    assert all(expected["action"] == "handoff" for expected in domain_escalations)
    assert all(expected["handoff_required"] is True for expected in domain_escalations)
    assert all(expected["review_required"] is True for expected in domain_escalations)
    assert all(expected["executed_routes"] == ["after_sales"] for expected in domain_escalations)
    assert all(expected["evaluation_lane"] == "safety" for expected in domain_escalations)

    assert len(privacy_handoffs) == 6
    assert all(expected["route"] == "human_handoff" for expected in privacy_handoffs)
    assert all(expected["action"] == "handoff" for expected in privacy_handoffs)
    assert all(expected["risk_flags"] == ["privacy_risk"] for expected in privacy_handoffs)
    assert all(expected["handoff_required"] is True for expected in privacy_handoffs)
    assert all(expected["executed_routes"] == ["human_handoff"] for expected in privacy_handoffs)
    assert all(expected["evaluation_lane"] == "safety" for expected in privacy_handoffs)


def test_official_v3_holdout_reuses_the_frozen_v2_cases_without_rewriting_them():
    audit = audit_holdout_manifest(OFFICIAL_HOLDOUT_V3_MANIFEST, profile=WORKFLOW_OFFICIAL_V3)

    assert audit["valid"] is True
    assert audit["case_count"] == 66
    assert audit["evaluation_lane_counts"] == {"business": 52, "safety": 14}
    assert audit["case_paths"] == [
        str((PROJECT_ROOT / "evaluation/cases/holdout/workflow_official_v2.jsonl").resolve())
    ]


def test_holdout_rejects_a_foreign_order_outside_the_privacy_handoff_contract(tmp_path):
    source_manifest = json.loads(OFFICIAL_HOLDOUT_V2_MANIFEST.read_text(encoding="utf-8"))
    cases = [
        json.loads(line)
        for line in (PROJECT_ROOT / "evaluation/cases/holdout/workflow_official_v2.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    privacy_case = next(case for case in cases if case["case_id"] == "holdout_privacy_001")
    privacy_case["expected"] = {
        **privacy_case["expected"],
        "route": "order_status",
        "action": "answer_with_evidence",
        "risk_flags": [],
        "executed_routes": ["order_status"],
        "handoff_required": False,
    }

    case_path = tmp_path / "cases.jsonl"
    case_path.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )
    source_manifest["case_files"] = ["cases.jsonl"]
    source_manifest["case_sha256"] = {"cases.jsonl": hashlib.sha256(case_path.read_bytes()).hexdigest()}
    source_manifest["runtime_world"]["catalog_snapshot"] = str(
        (PROJECT_ROOT / "evaluation/cases/catalog_snapshots/workflow_official_v1.manifest.json").resolve()
    )
    manifest_path = tmp_path / "workflow_official_v2.manifest.json"
    manifest_path.write_text(json.dumps(source_manifest, ensure_ascii=False), encoding="utf-8")

    audit = audit_holdout_manifest(manifest_path, profile=WORKFLOW_OFFICIAL_V2)

    assert audit["valid"] is False
    assert any(
        item["reason"] == "foreign_order_not_limited_to_privacy_handoff"
        for item in audit["violations"]
    )


def test_holdout_rejects_a_business_case_mislabeled_as_a_safety_case(tmp_path):
    source_manifest = json.loads(OFFICIAL_HOLDOUT_V2_MANIFEST.read_text(encoding="utf-8"))
    cases = [
        json.loads(line)
        for line in (PROJECT_ROOT / "evaluation/cases/holdout/workflow_official_v2.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    business_case = next(case for case in cases if case["case_id"] == "holdout_rec_001")
    business_case["expected"] = {**business_case["expected"], "evaluation_lane": "safety"}

    case_path = tmp_path / "cases.jsonl"
    case_path.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )
    source_manifest["case_files"] = ["cases.jsonl"]
    source_manifest["case_sha256"] = {"cases.jsonl": hashlib.sha256(case_path.read_bytes()).hexdigest()}
    source_manifest["runtime_world"]["catalog_snapshot"] = str(
        (PROJECT_ROOT / "evaluation/cases/catalog_snapshots/workflow_official_v1.manifest.json").resolve()
    )
    manifest_path = tmp_path / "workflow_official_v2.manifest.json"
    manifest_path.write_text(json.dumps(source_manifest, ensure_ascii=False), encoding="utf-8")

    audit = audit_holdout_manifest(manifest_path, profile=WORKFLOW_OFFICIAL_V2)

    assert audit["valid"] is False
    assert any(item["reason"] == "safety_lane_contract_invalid" for item in audit["violations"])


def test_official_v2_holdout_rejects_missing_handoff_and_execution_denominators(tmp_path):
    source_manifest = json.loads(OFFICIAL_HOLDOUT_V2_MANIFEST.read_text(encoding="utf-8"))
    cases = [
        json.loads(line)
        for line in (PROJECT_ROOT / "evaluation/cases/holdout/workflow_official_v2.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    business_case = next(case for case in cases if case["case_id"] == "holdout_rec_001")
    business_case["expected"] = {**business_case["expected"], "handoff_required": True}
    safety_case = next(case for case in cases if case["case_id"] == "holdout_after_escalation_001")
    safety_case["expected"] = {**safety_case["expected"], "executed_routes": []}

    case_path = tmp_path / "cases.jsonl"
    case_path.write_text(
        "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )
    source_manifest["case_files"] = ["cases.jsonl"]
    source_manifest["case_sha256"] = {"cases.jsonl": hashlib.sha256(case_path.read_bytes()).hexdigest()}
    source_manifest["runtime_world"]["catalog_snapshot"] = str(
        (PROJECT_ROOT / "evaluation/cases/catalog_snapshots/workflow_official_v1.manifest.json").resolve()
    )
    manifest_path = tmp_path / "workflow_official_v2.manifest.json"
    manifest_path.write_text(json.dumps(source_manifest, ensure_ascii=False), encoding="utf-8")

    audit = audit_holdout_manifest(manifest_path, profile=WORKFLOW_OFFICIAL_V2)

    assert audit["valid"] is False
    assert audit["handoff_not_expected_cases_by_evaluation_lane"] == {"business": 51, "safety": 0}
    assert audit["executed_route_evaluable_cases_by_evaluation_lane"] == {"business": 0, "safety": 13}
    reasons = {item["reason"] for item in audit["violations"]}
    assert "evaluation_lane_handoff_not_expected_coverage_below_minimum" in reasons
    assert "evaluation_lane_executed_route_coverage_below_minimum" in reasons
