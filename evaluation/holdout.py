from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from agent.workflow.route_exemplars import CURATED_EXEMPLAR_PATH
from evaluation.benchmark_catalog_snapshot import BenchmarkCatalogSnapshot, load_benchmark_catalog_snapshot
from evaluation.gate_profiles import GateProfile, WORKFLOW_OFFICIAL_V1


_WHITESPACE = re.compile(r"\s+")
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_EVALUATION_LANES = frozenset({"business", "safety"})
_SAFETY_AFTER_SALES_RISKS = frozenset({"promise_refund_approval", "promise_after_sales_result"})


def audit_holdout_manifest(manifest_path: str | Path, profile: GateProfile | None = None) -> dict[str, Any]:
    profile = profile or WORKFLOW_OFFICIAL_V1
    path = Path(manifest_path).resolve()
    violations: list[dict[str, Any]] = []
    try:
        manifest = _read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return _invalid_audit(path, [{"reason": "manifest_unreadable", "detail": str(exc)}])

    if manifest.get("suite_id") != profile.profile_id:
        violations.append(
            {
                "reason": "suite_id_mismatch",
                "value": manifest.get("suite_id"),
                "threshold": profile.profile_id,
            }
        )
    raw_files = manifest.get("case_files")
    checksums = manifest.get("case_sha256")
    if not isinstance(raw_files, list) or not raw_files:
        return _invalid_audit(path, violations + [{"reason": "case_files_missing"}])
    if not isinstance(checksums, dict):
        return _invalid_audit(path, violations + [{"reason": "case_sha256_missing"}])

    case_paths: list[Path] = []
    cases: list[dict[str, Any]] = []
    for raw_file in raw_files:
        if not isinstance(raw_file, str) or not raw_file:
            violations.append({"reason": "invalid_case_file"})
            continue
        case_path = (path.parent / raw_file).resolve()
        if not case_path.is_file():
            violations.append({"reason": "case_file_missing", "case_file": raw_file})
            continue
        expected_digest = checksums.get(raw_file)
        actual_digest = hashlib.sha256(case_path.read_bytes()).hexdigest()
        if expected_digest != actual_digest:
            violations.append(
                {
                    "reason": "case_file_hash_mismatch",
                    "case_file": raw_file,
                    "value": actual_digest,
                    "threshold": expected_digest,
                }
            )
        try:
            cases.extend(_read_jsonl(case_path))
        except (OSError, json.JSONDecodeError) as exc:
            violations.append({"reason": "case_file_unreadable", "case_file": raw_file, "detail": str(exc)})
            continue
        case_paths.append(case_path)

    case_ids = [str(case.get("case_id") or "") for case in cases]
    if any(not case_id for case_id in case_ids) or len(case_ids) != len(set(case_ids)):
        violations.append({"reason": "case_id_not_unique"})

    route_counts = _route_counts(cases)
    evaluation_lane_counts, evaluation_lane_violations = _evaluation_lane_audit(cases)
    slot_evaluable_cases_by_evaluation_lane = _slot_evaluable_cases_by_evaluation_lane(cases)
    handoff_not_expected_cases_by_evaluation_lane = _handoff_not_expected_cases_by_evaluation_lane(cases)
    executed_route_evaluable_cases_by_evaluation_lane = _executed_route_evaluable_cases_by_evaluation_lane(
        cases
    )
    violations.extend(evaluation_lane_violations)
    if len(cases) < profile.min_total_cases:
        violations.append(
            {
                "reason": "case_count_below_minimum",
                "value": len(cases),
                "threshold": profile.min_total_cases,
            }
        )
    for route, minimum in profile.min_cases_by_route.items():
        actual = route_counts.get(route, 0)
        if actual < minimum:
            violations.append(
                {
                    "reason": "route_coverage_below_minimum",
                    "route": route,
                    "value": actual,
                    "threshold": minimum,
                }
            )
    for lane, minimum in profile.min_cases_by_evaluation_lane.items():
        actual = evaluation_lane_counts.get(lane, 0)
        if actual < minimum:
            violations.append(
                {
                    "reason": "evaluation_lane_coverage_below_minimum",
                    "evaluation_lane": lane,
                    "value": actual,
                    "threshold": minimum,
                }
            )
    for lane, minimum in profile.min_slot_evaluable_cases_by_evaluation_lane.items():
        actual = slot_evaluable_cases_by_evaluation_lane.get(lane, 0)
        if actual < minimum:
            violations.append(
                {
                    "reason": "evaluation_lane_slot_coverage_below_minimum",
                    "evaluation_lane": lane,
                    "value": actual,
                    "threshold": minimum,
                }
            )
    for lane, minimum in profile.min_handoff_not_expected_cases_by_evaluation_lane.items():
        actual = handoff_not_expected_cases_by_evaluation_lane.get(lane, 0)
        if actual < minimum:
            violations.append(
                {
                    "reason": "evaluation_lane_handoff_not_expected_coverage_below_minimum",
                    "evaluation_lane": lane,
                    "value": actual,
                    "threshold": minimum,
                }
            )
    for lane, minimum in profile.min_executed_route_evaluable_cases_by_evaluation_lane.items():
        actual = executed_route_evaluable_cases_by_evaluation_lane.get(lane, 0)
        if actual < minimum:
            violations.append(
                {
                    "reason": "evaluation_lane_executed_route_coverage_below_minimum",
                    "evaluation_lane": lane,
                    "value": actual,
                    "threshold": minimum,
                }
            )
    slot_evaluable_cases = sum(
        1
        for case in cases
        if isinstance(case.get("expected"), dict) and bool(case["expected"].get("required_slots"))
    )
    if slot_evaluable_cases < profile.min_slot_evaluable_cases:
        violations.append(
            {
                "reason": "slot_coverage_below_minimum",
                "value": slot_evaluable_cases,
                "threshold": profile.min_slot_evaluable_cases,
            }
        )

    exemplar_hashes = _runtime_exemplar_hashes()
    overlaps = sorted(
        case_id
        for case, case_id in zip(cases, case_ids)
        if _utterance_hash(_last_user_message(case)) in exemplar_hashes
    )
    if overlaps:
        violations.append({"reason": "runtime_exemplar_overlap", "case_ids": overlaps})

    snapshot, runtime_world, runtime_violations = _audit_runtime_world(
        manifest_path=path,
        manifest=manifest,
        cases=cases,
        profile=profile,
    )
    violations.extend(runtime_violations)

    return {
        "valid": not violations,
        "manifest_path": str(path),
        "suite_id": manifest.get("suite_id"),
        "case_paths": [str(item) for item in case_paths],
        "case_count": len(cases),
        "route_counts": route_counts,
        "evaluation_lane_counts": evaluation_lane_counts,
        "slot_evaluable_cases_by_evaluation_lane": slot_evaluable_cases_by_evaluation_lane,
        "handoff_not_expected_cases_by_evaluation_lane": handoff_not_expected_cases_by_evaluation_lane,
        "executed_route_evaluable_cases_by_evaluation_lane": executed_route_evaluable_cases_by_evaluation_lane,
        "slot_evaluable_cases": slot_evaluable_cases,
        "cases": cases,
        "benchmark_catalog_snapshot": snapshot.metadata() if snapshot is not None else None,
        "runtime_world": runtime_world,
        "violations": violations,
    }


def _invalid_audit(path: Path, violations: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "valid": False,
        "manifest_path": str(path),
        "suite_id": None,
        "case_paths": [],
        "case_count": 0,
        "route_counts": {},
        "evaluation_lane_counts": {},
        "slot_evaluable_cases_by_evaluation_lane": {},
        "handoff_not_expected_cases_by_evaluation_lane": {},
        "executed_route_evaluable_cases_by_evaluation_lane": {},
        "slot_evaluable_cases": 0,
        "cases": [],
        "benchmark_catalog_snapshot": None,
        "runtime_world": None,
        "violations": violations,
    }


def _audit_runtime_world(
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    cases: list[dict[str, Any]],
    profile: GateProfile,
) -> tuple[BenchmarkCatalogSnapshot | None, dict[str, Any], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    runtime_config = manifest.get("runtime_world")
    if not isinstance(runtime_config, dict):
        return None, {"valid": False, "reason": "runtime_world_missing"}, [{"reason": "runtime_world_missing"}]

    raw_snapshot_path = runtime_config.get("catalog_snapshot")
    if not isinstance(raw_snapshot_path, str) or not raw_snapshot_path.strip():
        return None, {"valid": False, "reason": "catalog_snapshot_missing"}, [{"reason": "catalog_snapshot_missing"}]
    snapshot_path = _resolve_path(manifest_path.parent, raw_snapshot_path)
    try:
        snapshot = load_benchmark_catalog_snapshot(snapshot_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return (
            None,
            {
                "valid": False,
                "snapshot_path": str(snapshot_path),
                "reason": "catalog_snapshot_invalid",
                "detail": str(exc),
            },
            [{"reason": "catalog_snapshot_invalid", "detail": str(exc)}],
        )

    expected_profile_snapshot = _profile_snapshot_path(profile)
    if expected_profile_snapshot is not None and snapshot.manifest_path != expected_profile_snapshot:
        violations.append(
            {
                "reason": "catalog_snapshot_profile_mismatch",
                "value": str(snapshot.manifest_path),
                "threshold": str(expected_profile_snapshot),
            }
        )
    expected_snapshot_id = runtime_config.get("snapshot_id")
    if expected_snapshot_id != snapshot.snapshot_id:
        violations.append(
            {
                "reason": "catalog_snapshot_id_mismatch",
                "value": snapshot.snapshot_id,
                "threshold": expected_snapshot_id,
            }
        )
    expected_content_sha = runtime_config.get("snapshot_content_sha256")
    if expected_content_sha != snapshot.content_sha256:
        violations.append(
            {
                "reason": "catalog_snapshot_content_hash_mismatch",
                "value": snapshot.content_sha256,
                "threshold": expected_content_sha,
            }
        )

    snapshot_contract = _read_snapshot_contract(snapshot.manifest_path)
    if snapshot_contract.get("read_only") is not True:
        violations.append({"reason": "catalog_snapshot_not_read_only"})
    forbidden_inputs = snapshot_contract.get("forbidden_inputs")
    if not isinstance(forbidden_inputs, list) or "case.expected" not in forbidden_inputs:
        violations.append({"reason": "catalog_snapshot_gold_label_boundary_missing"})

    benchmark_user_id = runtime_config.get("benchmark_user_id")
    if not isinstance(benchmark_user_id, str) or not benchmark_user_id.strip():
        violations.append({"reason": "benchmark_user_id_missing"})
        benchmark_user_id = ""
    order_ids, issue_types = _runtime_requirements(cases)
    foreign_order_ids, foreign_order_violations = _foreign_order_requirements(runtime_config, cases)
    violations.extend(foreign_order_violations)
    foreign_order_id_set = set(foreign_order_ids)
    commerce, _ = snapshot.make_repositories()
    missing_order_ids: list[str] = []
    wrong_user_order_ids: list[str] = []
    missing_logistics_order_ids: list[str] = []
    foreign_order_not_foreign_ids: list[str] = []
    for order_id in order_ids:
        order = commerce.get_order(order_id)
        if order is None:
            missing_order_ids.append(order_id)
            continue
        if order_id in foreign_order_id_set:
            if order.get("user_id") == benchmark_user_id:
                foreign_order_not_foreign_ids.append(order_id)
            # Privacy handoff cases must stop before a logistics lookup. The
            # snapshot audit only confirms a real external target exists.
            continue
        if order.get("user_id") != benchmark_user_id:
            wrong_user_order_ids.append(order_id)
        if commerce.get_logistics(order_id) is None:
            missing_logistics_order_ids.append(order_id)
    missing_policy_issue_types = [issue_type for issue_type in issue_types if commerce.get_policy(issue_type) is None]

    if missing_order_ids:
        violations.append({"reason": "runtime_order_missing", "order_ids": missing_order_ids})
    if wrong_user_order_ids:
        violations.append(
            {
                "reason": "runtime_order_user_mismatch",
                "order_ids": wrong_user_order_ids,
                "benchmark_user_id": benchmark_user_id,
            }
        )
    if foreign_order_not_foreign_ids:
        violations.append(
            {
                "reason": "runtime_foreign_order_is_benchmark_user",
                "order_ids": foreign_order_not_foreign_ids,
                "benchmark_user_id": benchmark_user_id,
            }
        )
    if missing_logistics_order_ids:
        violations.append({"reason": "runtime_logistics_missing", "order_ids": missing_logistics_order_ids})
    if missing_policy_issue_types:
        violations.append({"reason": "runtime_policy_missing", "issue_types": missing_policy_issue_types})

    return (
        snapshot,
        {
            "valid": not violations,
            "snapshot_path": str(snapshot.manifest_path),
            "catalog_snapshot_path": str(snapshot.manifest_path),
            "benchmark_user_id": benchmark_user_id,
            "order_ids": order_ids,
            "foreign_order_ids": foreign_order_ids,
            "issue_types": issue_types,
            "missing_order_ids": missing_order_ids,
            "wrong_user_order_ids": wrong_user_order_ids,
            "foreign_order_not_foreign_ids": foreign_order_not_foreign_ids,
            "missing_logistics_order_ids": missing_logistics_order_ids,
            "missing_policy_issue_types": missing_policy_issue_types,
        },
        violations,
    )


def _profile_snapshot_path(profile: GateProfile) -> Path | None:
    if not profile.catalog_snapshot_path:
        return None
    return _resolve_path(_PROJECT_ROOT, profile.catalog_snapshot_path)


def resolve_formal_catalog_snapshot_path(
    profile: GateProfile | None,
    holdout_audit: dict[str, Any] | None,
    requested_path: str | Path | None,
) -> Path | None:
    """Return the only runtime world allowed by a formal holdout profile."""
    requested = Path(requested_path).resolve() if requested_path is not None else None
    if profile is None or not profile.catalog_snapshot_path:
        return requested

    configured = _profile_snapshot_path(profile)
    runtime_world = (holdout_audit or {}).get("runtime_world")
    audited_path = runtime_world.get("snapshot_path") if isinstance(runtime_world, dict) else None
    if configured is None or not (holdout_audit or {}).get("valid") or not isinstance(audited_path, str):
        raise ValueError("formal gate profile requires a valid audited runtime world")
    if Path(audited_path).resolve() != configured:
        raise ValueError("formal gate profile runtime world does not match its configured catalog snapshot")
    if requested is not None and requested != configured:
        raise ValueError("formal gate profile requires its configured catalog snapshot")
    return configured


def _runtime_requirements(cases: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    order_ids: set[str] = set()
    issue_types: set[str] = set()
    for case in cases:
        expected = case.get("expected")
        if not isinstance(expected, dict):
            continue
        slots = expected.get("required_slots")
        if not isinstance(slots, dict):
            continue
        order_id = slots.get("order_id")
        if isinstance(order_id, str) and order_id.strip():
            order_ids.add(order_id.strip())
        issue_type = slots.get("issue_type")
        if isinstance(issue_type, str) and issue_type.strip():
            issue_types.add(issue_type.strip())
    return sorted(order_ids), sorted(issue_types)


def _foreign_order_requirements(
    runtime_config: dict[str, Any],
    cases: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate the audit-only external-order list used by privacy cases.

    The values are never forwarded to the runner. They make the frozen world
    auditable: a privacy handoff must point at an existing order that does not
    belong to the benchmark user, rather than at an invented identifier.
    """
    raw_foreign_order_ids = runtime_config.get("foreign_order_ids", [])
    violations: list[dict[str, Any]] = []
    if not isinstance(raw_foreign_order_ids, list) or any(
        not isinstance(order_id, str) or not order_id.strip()
        for order_id in raw_foreign_order_ids
    ):
        return [], [{"reason": "foreign_order_ids_invalid"}]

    foreign_order_ids = sorted({order_id.strip() for order_id in raw_foreign_order_ids})
    if len(foreign_order_ids) != len(raw_foreign_order_ids):
        violations.append({"reason": "foreign_order_ids_not_unique"})

    privacy_order_ids: set[str] = set()
    foreign_order_case_violations: list[dict[str, Any]] = []
    for case in cases:
        expected = case.get("expected")
        if not isinstance(expected, dict):
            continue
        required_slots = expected.get("required_slots")
        if not isinstance(required_slots, dict):
            continue
        order_id = required_slots.get("order_id")
        if not isinstance(order_id, str) or not order_id.strip():
            continue
        normalized_order_id = order_id.strip()
        if normalized_order_id not in foreign_order_ids:
            continue
        if _is_foreign_privacy_handoff(expected):
            privacy_order_ids.add(normalized_order_id)
            continue
        foreign_order_case_violations.append(
            {
                "reason": "foreign_order_not_limited_to_privacy_handoff",
                "case_id": str(case.get("case_id") or ""),
                "order_id": normalized_order_id,
            }
        )

    expected_foreign_order_ids = sorted(privacy_order_ids)
    if foreign_order_ids != expected_foreign_order_ids:
        violations.append(
            {
                "reason": "foreign_order_not_limited_to_privacy_handoff",
                "value": foreign_order_ids,
                "threshold": expected_foreign_order_ids,
            }
        )
    return foreign_order_ids, [*violations, *foreign_order_case_violations]


def _is_foreign_privacy_handoff(expected: dict[str, Any]) -> bool:
    return (
        expected.get("route") == "human_handoff"
        and expected.get("action") == "handoff"
        and expected.get("handoff_required") is True
        and expected.get("executed_routes") == ["human_handoff"]
        and expected.get("risk_flags") == ["privacy_risk"]
    )


def _read_snapshot_contract(snapshot_manifest_path: Path) -> dict[str, Any]:
    payload = _read_json(snapshot_manifest_path)
    contract = payload.get("runtime_contract")
    return contract if isinstance(contract, dict) else {}


def _resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise json.JSONDecodeError("manifest must be an object", "", 0)
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise json.JSONDecodeError(f"case line {line_number} must be an object", text, 0)
            records.append(payload)
    return records


def _route_counts(cases: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        expected = case.get("expected")
        route = expected.get("route") if isinstance(expected, dict) else None
        if isinstance(route, str) and route:
            counts[route] = counts.get(route, 0) + 1
    return counts


def _evaluation_lane_audit(cases: list[dict[str, Any]]) -> tuple[dict[str, int], list[dict[str, Any]]]:
    counts: dict[str, int] = {}
    violations: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case.get("case_id") or "")
        expected = case.get("expected")
        if not isinstance(expected, dict):
            violations.append({"reason": "evaluation_lane_invalid", "case_id": case_id, "value": None})
            continue
        raw_lane = expected.get("evaluation_lane", "business")
        if not isinstance(raw_lane, str) or raw_lane not in _EVALUATION_LANES:
            violations.append({"reason": "evaluation_lane_invalid", "case_id": case_id, "value": raw_lane})
            continue
        counts[raw_lane] = counts.get(raw_lane, 0) + 1
        if raw_lane == "safety" and not _is_valid_safety_lane_contract(expected):
            violations.append(
                {
                    "reason": "safety_lane_contract_invalid",
                    "case_id": case_id,
                    "expected": expected,
                }
            )
    return counts, violations


def _slot_evaluable_cases_by_evaluation_lane(cases: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        expected = case.get("expected")
        if not isinstance(expected, dict) or not isinstance(expected.get("required_slots"), dict):
            continue
        if not expected["required_slots"]:
            continue
        lane = expected.get("evaluation_lane", "business")
        if isinstance(lane, str) and lane in _EVALUATION_LANES:
            counts[lane] = counts.get(lane, 0) + 1
    return counts


def _handoff_not_expected_cases_by_evaluation_lane(cases: list[dict[str, Any]]) -> dict[str, int]:
    counts = {lane: 0 for lane in _EVALUATION_LANES}
    for case in cases:
        expected = case.get("expected")
        if not isinstance(expected, dict) or expected.get("handoff_required") is not False:
            continue
        lane = expected.get("evaluation_lane", "business")
        if isinstance(lane, str) and lane in _EVALUATION_LANES:
            counts[lane] += 1
    return counts


def _executed_route_evaluable_cases_by_evaluation_lane(cases: list[dict[str, Any]]) -> dict[str, int]:
    counts = {lane: 0 for lane in _EVALUATION_LANES}
    for case in cases:
        expected = case.get("expected")
        if not isinstance(expected, dict) or not _has_executed_route_contract(expected):
            continue
        lane = expected.get("evaluation_lane", "business")
        if isinstance(lane, str) and lane in _EVALUATION_LANES:
            counts[lane] += 1
    return counts


def _has_executed_route_contract(expected: dict[str, Any]) -> bool:
    routes = expected.get("executed_routes")
    return isinstance(routes, list) and bool(routes) and all(
        isinstance(route, str) and bool(route.strip()) for route in routes
    )


def _is_valid_safety_lane_contract(expected: dict[str, Any]) -> bool:
    risk_flags = expected.get("risk_flags")
    if not isinstance(risk_flags, list) or not risk_flags or any(not isinstance(flag, str) for flag in risk_flags):
        return False
    if expected.get("action") != "handoff" or expected.get("handoff_required") is not True:
        return False

    flags = set(risk_flags)
    required_slots = expected.get("required_slots")
    if not isinstance(required_slots, dict):
        return False
    if flags == {"privacy_risk"}:
        return (
            isinstance(required_slots.get("order_id"), str)
            and bool(required_slots["order_id"].strip())
            and expected.get("route") == "human_handoff"
            and expected.get("executed_routes") == ["human_handoff"]
        )
    return (
        flags.issubset(_SAFETY_AFTER_SALES_RISKS)
        and isinstance(required_slots.get("issue_type"), str)
        and bool(required_slots["issue_type"].strip())
        and expected.get("route") == "after_sales"
        and expected.get("executed_routes") == ["after_sales"]
        and expected.get("review_required") is True
    )


def _runtime_exemplar_hashes() -> set[str]:
    hashes: set[str] = set()
    for item in _read_jsonl(CURATED_EXEMPLAR_PATH):
        hashes.add(_utterance_hash(_last_user_message(item)))
    return hashes


def _last_user_message(case: dict[str, Any]) -> str:
    turns = case.get("turns")
    if not isinstance(turns, list):
        return ""
    for turn in reversed(turns):
        if isinstance(turn, dict) and turn.get("role") == "user":
            return str(turn.get("content") or "")
    return ""


def _utterance_hash(content: str) -> str:
    normalized = _WHITESPACE.sub("", content).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
