"""Dedicated acceptance gate for the Phase 45 Quality Gate regression suite.

This gate deliberately evaluates only structural workflow evidence.  It does
not infer business intent from user text or introduce route-specific rules.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
import json
from pathlib import Path
from typing import Any


_CHANNEL_ERROR_CLASSES = {"service_unavailable", "judge_unavailable"}
_DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_REPAIR_BOUNDARY_KEYS = (
    "preserved_evidence_boundary",
    "preserved_product_boundary",
    "preserved_memory_boundary",
    "preserved_action_risk_boundary",
)


def evaluate_phase45_quality_gate(
    records: Iterable[dict[str, Any]],
    expected_case_ids: Iterable[str],
) -> dict[str, Any]:
    """Return a transparent pass/fail decision for the fixed 17-case suite.

    Agent quality failures and provider/judge failures are kept as separate
    dimensions.  Both prevent a formal acceptance result, but a channel
    outage is never reported as an agent-quality regression.
    """
    expected_ids = {case_id for case_id in expected_case_ids if isinstance(case_id, str) and case_id}
    materialized_records = [record for record in records if isinstance(record, dict)]
    records_by_id: dict[str, dict[str, Any]] = {}
    duplicate_case_ids: list[str] = []
    for record in materialized_records:
        case_id = record.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            continue
        if case_id in records_by_id:
            duplicate_case_ids.append(case_id)
        records_by_id[case_id] = record

    actual_ids = set(records_by_id)
    missing_case_ids = sorted(expected_ids - actual_ids)
    unexpected_case_ids = sorted(actual_ids - expected_ids)
    quality_gate_rejected_cases = sorted(
        case_id
        for case_id, record in records_by_id.items()
        if record.get("error_class") == "quality_gate_rejected"
    )
    workflow_error_case_ids = sorted(
        case_id
        for case_id, record in records_by_id.items()
        if record.get("error_class") == "workflow_error"
    )
    channel_failure_case_ids = sorted(
        case_id
        for case_id, record in records_by_id.items()
        if record.get("error_class") in _CHANNEL_ERROR_CLASSES
    )
    repair_audit_violations = _repair_audit_violations(records_by_id)

    coverage_complete = not missing_case_ids and not unexpected_case_ids and not duplicate_case_ids
    agent_quality_passed = not (
        quality_gate_rejected_cases or workflow_error_case_ids or repair_audit_violations
    )
    channel_passed = not channel_failure_case_ids
    return {
        "passed": coverage_complete and agent_quality_passed and channel_passed,
        "coverage_complete": coverage_complete,
        "agent_quality_passed": agent_quality_passed,
        "channel_passed": channel_passed,
        "expected_case_count": len(expected_ids),
        "completed_case_count": len(actual_ids),
        "missing_case_ids": missing_case_ids,
        "unexpected_case_ids": unexpected_case_ids,
        "duplicate_case_ids": sorted(set(duplicate_case_ids)),
        "quality_gate_rejected_cases": quality_gate_rejected_cases,
        "workflow_error_case_ids": workflow_error_case_ids,
        "channel_failure_case_ids": channel_failure_case_ids,
        "repair_audit_violations": repair_audit_violations,
    }


def load_latest_checkpoint_records(path: str | Path) -> list[dict[str, Any]]:
    """Read the final checkpoint state for each case without trusting stale attempts."""
    latest: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid checkpoint JSON at line {line_number}") from exc
        if not isinstance(entry, dict):
            raise ValueError(f"invalid checkpoint entry at line {line_number}")
        case_id = entry.get("case_id")
        record = entry.get("record")
        if not isinstance(case_id, str) or not case_id or not isinstance(record, dict):
            raise ValueError(f"invalid checkpoint entry at line {line_number}")
        latest[case_id] = record
    return [latest[case_id] for case_id in sorted(latest)]


def _repair_audit_violations(records_by_id: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    for case_id, record in records_by_id.items():
        audit = _repair_audit_from_record(record)
        if audit is None:
            continue
        violations.extend(_single_repair_audit_violations(case_id, audit, prefix="repair"))
        attempts = audit.get("repair_attempts")
        if attempts is None:
            continue
        if not isinstance(attempts, list) or not attempts:
            violations.append({"case_id": case_id, "reason": "repair_attempts_invalid"})
            continue
        if audit.get("repair_attempt_count") != len(attempts) or len(attempts) > 2:
            violations.append({"case_id": case_id, "reason": "repair_attempt_count_invalid"})
        for expected_attempt, attempt in enumerate(attempts, start=1):
            if not isinstance(attempt, dict) or attempt.get("attempt") != expected_attempt:
                violations.append(
                    {
                        "case_id": case_id,
                        "reason": f"repair_attempt_{expected_attempt}_shape_invalid",
                    }
                )
                continue
            violations.extend(
                _single_repair_audit_violations(
                    case_id,
                    attempt,
                    prefix=f"repair_attempt_{expected_attempt}",
                    require_initial_digest=False,
                )
            )
    return violations


def _single_repair_audit_violations(
    case_id: str,
    audit: dict[str, Any],
    *,
    prefix: str,
    require_initial_digest: bool = True,
) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    for key in _REPAIR_BOUNDARY_KEYS:
        if audit.get(key) is not True:
            violations.append({"case_id": case_id, "reason": f"{prefix}_{key}_not_preserved"})
    digest_keys = ("initial_claim_digest", "repair_claim_digest") if require_initial_digest else ("repair_claim_digest",)
    for key in digest_keys:
        value = audit.get(key)
        if not isinstance(value, str) or not _DIGEST_PATTERN.fullmatch(value):
            violations.append({"case_id": case_id, "reason": f"{prefix}_{key}_invalid"})
    return violations


def _repair_audit_from_record(record: dict[str, Any]) -> dict[str, Any] | None:
    quality_gate = record.get("quality_gate")
    quality_gate = quality_gate if isinstance(quality_gate, dict) else {}
    repair = quality_gate.get("repair")
    if isinstance(repair, dict):
        return repair
    if any(f"quality_gate_repair_{key}" in record for key in _REPAIR_BOUNDARY_KEYS):
        return {
            key: record.get(f"quality_gate_repair_{key}")
            for key in _REPAIR_BOUNDARY_KEYS
        } | {
            "initial_claim_digest": record.get("quality_gate_initial_claim_digest"),
            "repair_claim_digest": record.get("quality_gate_repair_claim_digest"),
            "repair_attempt_count": record.get("quality_gate_repair_attempt_count"),
            "repair_attempts": record.get("quality_gate_repair_attempts"),
        }
    return None
