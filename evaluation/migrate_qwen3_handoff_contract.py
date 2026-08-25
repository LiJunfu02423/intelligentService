from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def migrate_case(case: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    source = case.get("source")
    legacy = source.get("legacy") if isinstance(source, dict) else None
    if not isinstance(legacy, dict) or "expected_handoff" not in legacy:
        return case, False

    expected = case.get("expected")
    if not isinstance(expected, dict) or "handoff_required" not in expected:
        return case, False

    migrated = dict(case)
    migrated_expected = dict(expected)
    migrated_expected.pop("handoff_required", None)
    if legacy.get("expected_handoff") is True:
        migrated_expected["review_required"] = True
    migrated["expected"] = migrated_expected
    return migrated, True


def migrate_file(path: str | Path) -> int:
    target = Path(path)
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    migrated_rows: list[dict[str, Any]] = []
    changed = 0
    for row in rows:
        migrated, row_changed = migrate_case(row)
        migrated_rows.append(migrated)
        changed += int(row_changed)
    if changed:
        target.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in migrated_rows),
            encoding="utf-8",
        )
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate imported Qwen3 handoff labels to review_required.")
    parser.add_argument("case_files", nargs="+", help="Imported Qwen3 JSONL case files to migrate in place.")
    args = parser.parse_args()
    changed = {str(path): migrate_file(path) for path in args.case_files}
    print(json.dumps({"changed_cases": changed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
