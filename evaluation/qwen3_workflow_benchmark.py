from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from evaluation.migrate_qwen3_handoff_contract import migrate_case


SHARED_WORKFLOW_MANIFEST_NAME = "qwen3_shared_workflow.manifest.json"
SHARED_WORKFLOW_CASE_NAME = "qwen3_shared_reviewed_v2.jsonl"


def build_shared_workflow_v2(imported_dir: str | Path) -> Path:
    imported_dir = Path(imported_dir)
    source_path = imported_dir / "qwen3_shared_reviewed.jsonl"
    if not source_path.is_file():
        raise FileNotFoundError(f"shared reviewed benchmark is missing: {source_path}")

    source_cases = _read_cases(source_path)
    migrated_cases = [migrate_case(case)[0] for case in source_cases]
    target_path = imported_dir / SHARED_WORKFLOW_CASE_NAME
    target_path.write_text(
        "".join(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n" for case in migrated_cases),
        encoding="utf-8",
    )
    review_required_cases = sum(
        isinstance(case.get("expected"), dict) and case["expected"].get("review_required") is True
        for case in migrated_cases
    )
    manifest_path = imported_dir / SHARED_WORKFLOW_MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(
            {
                "suite_id": "qwen3_shared_workflow_v2",
                "schema_version": "intelligentServer.qwen3_workflow_suite.v2",
                "case_file": SHARED_WORKFLOW_CASE_NAME,
                "case_sha256": hashlib.sha256(target_path.read_bytes()).hexdigest(),
                "case_count": len(migrated_cases),
                "review_required_cases": review_required_cases,
                "label_contract": {
                    "review_required": "售后流程最终需要审核；本轮 collecting_details、review_eligible 或 human_handoff 均可正确。",
                    "handoff_required": "本轮必须立即转人工；本共享 v2 套件不使用该历史标签。",
                },
                "notes": [
                    "qwen3_shared_reviewed.jsonl 是历史 v1 诊断资产，不得作为共享全量工作流正式入口。",
                    "该 manifest 只描述离线评测合同，不能被生产 /chat 读取。",
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path


def validate_shared_workflow_suite(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).resolve()
    try:
        manifest = _read_manifest(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        return _invalid_audit(manifest_path, [{"reason": "manifest_unreadable", "detail": str(exc)}])

    violations: list[dict[str, Any]] = []
    if manifest.get("suite_id") != "qwen3_shared_workflow_v2":
        violations.append(
            {
                "reason": "suite_id_mismatch",
                "value": manifest.get("suite_id"),
                "threshold": "qwen3_shared_workflow_v2",
            }
        )

    raw_case_file = manifest.get("case_file")
    if not isinstance(raw_case_file, str) or not raw_case_file:
        return _invalid_audit(manifest_path, violations + [{"reason": "case_file_missing"}])
    case_path = (manifest_path.parent / raw_case_file).resolve()
    if not case_path.is_file():
        return _invalid_audit(
            manifest_path,
            violations + [{"reason": "case_file_missing", "case_file": raw_case_file}],
        )

    expected_digest = manifest.get("case_sha256")
    actual_digest = hashlib.sha256(case_path.read_bytes()).hexdigest()
    if expected_digest != actual_digest:
        violations.append(
            {
                "reason": "case_file_hash_mismatch",
                "case_file": raw_case_file,
                "value": actual_digest,
                "threshold": expected_digest,
            }
        )

    try:
        cases = _read_cases(case_path)
    except (OSError, json.JSONDecodeError) as exc:
        return _invalid_audit(
            manifest_path,
            violations + [{"reason": "case_file_unreadable", "case_file": raw_case_file, "detail": str(exc)}],
        )

    case_ids = [str(case.get("case_id") or "") for case in cases]
    if any(not case_id for case_id in case_ids) or len(case_ids) != len(set(case_ids)):
        violations.append({"reason": "case_id_not_unique"})

    expected_case_count = manifest.get("case_count")
    if expected_case_count != len(cases):
        violations.append(
            {
                "reason": "case_count_mismatch",
                "value": len(cases),
                "threshold": expected_case_count,
            }
        )

    review_required_cases = 0
    immediate_handoff_cases = 0
    for case in cases:
        expected = case.get("expected")
        if not isinstance(expected, dict):
            violations.append({"reason": "expected_contract_missing", "case_id": case.get("case_id")})
            continue
        review_required_cases += int(expected.get("review_required") is True)
        immediate_handoff_cases += int("handoff_required" in expected)

    if manifest.get("review_required_cases") != review_required_cases:
        violations.append(
            {
                "reason": "review_required_count_mismatch",
                "value": review_required_cases,
                "threshold": manifest.get("review_required_cases"),
            }
        )
    if immediate_handoff_cases:
        violations.append(
            {
                "reason": "legacy_immediate_handoff_label_present",
                "value": immediate_handoff_cases,
                "threshold": 0,
            }
        )

    return {
        "valid": not violations,
        "manifest_path": str(manifest_path),
        "suite_id": manifest.get("suite_id"),
        "case_path": str(case_path),
        "case_count": len(cases),
        "review_required_cases": review_required_cases,
        "immediate_handoff_cases": immediate_handoff_cases,
        "violations": violations,
    }


def resolve_shared_workflow_cases(path: str | Path) -> Path:
    audit = validate_shared_workflow_suite(path)
    if not audit["valid"]:
        raise ValueError(f"invalid shared workflow benchmark manifest: {audit['violations']}")
    return Path(audit["case_path"])


def _read_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise json.JSONDecodeError("manifest must be an object", "", 0)
    return payload


def _read_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise json.JSONDecodeError(f"case line {line_number} must be an object", text, 0)
            cases.append(payload)
    return cases


def _invalid_audit(path: Path, violations: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "valid": False,
        "manifest_path": str(path),
        "suite_id": None,
        "case_path": None,
        "case_count": 0,
        "review_required_cases": 0,
        "immediate_handoff_cases": 0,
        "violations": violations,
    }
