from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from evaluation.benchmark_adapter import BenchmarkCase


CHECKPOINT_SCHEMA_VERSION = 1
RETRY_STATES = {
    "completed",
    "service_unavailable",
    "judge_unavailable",
    "quality_gate_rejected",
    "workflow_error",
}


class EvaluationCheckpointStore:
    def __init__(self, out_dir: str | Path, cases: list["BenchmarkCase"], resume: bool = True):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.out_dir / "checkpoint.jsonl"
        self.progress_path = self.out_dir / "progress.json"
        self.case_fingerprints = {case.case_id: case_fingerprint(case) for case in cases}
        if len(self.case_fingerprints) != len(cases):
            raise ValueError("benchmark cases must have unique case_id values")
        if not resume and self.checkpoint_path.exists() and self.checkpoint_path.stat().st_size:
            raise ValueError("checkpoint already exists; use --resume or choose a new output directory")
        self._latest = self._load_latest_entries() if resume else {}
        self.write_progress()

    def append(
        self,
        case: "BenchmarkCase",
        record: dict[str, Any],
        workflow_response: dict[str, Any] | None,
        retry_state: str,
    ) -> dict[str, Any]:
        if retry_state not in RETRY_STATES:
            raise ValueError(f"unsupported retry_state: {retry_state}")
        fingerprint = self.case_fingerprints.get(case.case_id)
        if fingerprint is None:
            raise ValueError(f"case_id is not part of this benchmark: {case.case_id}")
        entry = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "case_id": case.case_id,
            "case_fingerprint": fingerprint,
            "record": record,
            "workflow_response": workflow_response,
            "retry_state": retry_state,
            "updated_at": int(time.time()),
        }
        encoded = json.dumps(entry, ensure_ascii=False, sort_keys=True)
        with self.checkpoint_path.open("a", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._latest[case.case_id] = entry
        self.write_progress()
        return entry

    def latest_records(self) -> dict[str, dict[str, Any]]:
        return dict(self._latest)

    def write_progress(self) -> dict[str, Any]:
        states = [entry["retry_state"] for entry in self._latest.values()]
        progress = {
            "total_cases": len(self.case_fingerprints),
            "completed_cases": len(self._latest),
            "succeeded_cases": states.count("completed"),
            "service_unavailable_cases": states.count("service_unavailable"),
            "judge_unavailable_cases": states.count("judge_unavailable"),
            "quality_gate_rejected_cases": states.count("quality_gate_rejected"),
            "workflow_error_cases": states.count("workflow_error"),
            "last_case_id": _last_case_id(self._latest),
            "updated_at": int(time.time()),
        }
        temp_path = self.progress_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp_path.replace(self.progress_path)
        return progress

    def _load_latest_entries(self) -> dict[str, dict[str, Any]]:
        if not self.checkpoint_path.exists():
            return {}
        lines = self.checkpoint_path.read_text(encoding="utf-8").splitlines()
        latest: dict[str, dict[str, Any]] = {}
        nonempty_indices = [index for index, line in enumerate(lines) if line.strip()]
        last_index = nonempty_indices[-1] if nonempty_indices else -1
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                if index == last_index:
                    break
                raise ValueError(f"invalid checkpoint JSON at line {index + 1}") from exc
            self._validate_entry(entry, index + 1)
            latest[entry["case_id"]] = entry
        return latest

    def _validate_entry(self, entry: Any, line_number: int) -> None:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid checkpoint entry at line {line_number}")
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"checkpoint entry at line {line_number} has no case_id")
        fingerprint = self.case_fingerprints.get(case_id)
        if fingerprint is None:
            raise ValueError(f"checkpoint case_id is not in current benchmark: {case_id}")
        if entry.get("case_fingerprint") != fingerprint:
            raise ValueError(f"checkpoint fingerprint mismatch for case_id: {case_id}")
        if entry.get("retry_state") not in RETRY_STATES:
            raise ValueError(f"checkpoint entry has unsupported retry_state at line {line_number}")
        if not isinstance(entry.get("record"), dict):
            raise ValueError(f"checkpoint entry has invalid record at line {line_number}")


def case_fingerprint(case: "BenchmarkCase") -> str:
    payload = {
        "case_id": case.case_id,
        "turns": case.turns,
        "expected": case.expected,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _last_case_id(entries: dict[str, dict[str, Any]]) -> str | None:
    if not entries:
        return None
    return max(entries.values(), key=lambda entry: int(entry.get("updated_at", 0))).get("case_id")
