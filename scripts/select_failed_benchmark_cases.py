from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cases_path = Path(args.cases)
    report_path = Path(args.report)
    out_path = Path(args.out)
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    item = (report.get("reports") or [{}])[0]
    ids = set(item.get("failure_case_ids") or [])
    ids.update(item.get("judge_failed_case_ids") or [])
    selected = [case for case in cases if case.get("case_id") in ids]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in selected),
        encoding="utf-8",
    )
    print(json.dumps({"selected": len(selected), "case_ids": [case.get("case_id") for case in selected]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
