from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def select_stratified_cases(cases: list[dict[str, Any]], target_size: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if target_size < 1 or target_size > len(cases):
        raise ValueError(f"target_size must be between 1 and {len(cases)}")

    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, case in enumerate(cases):
        route = str((case.get("expected") or {}).get("route") or "unknown")
        grouped[route].append((index, case))

    quotas = _allocate_quotas({route: len(items) for route, items in grouped.items()}, target_size)
    selected_indices: set[int] = set()
    for route, items in grouped.items():
        quota = quotas[route]
        ordered = sorted(items, key=lambda item: str(item[1].get("case_id", "")))
        for sample_index in range(quota):
            source_index = sample_index * len(ordered) // quota
            selected_indices.add(ordered[source_index][0])

    selected = [case for index, case in enumerate(cases) if index in selected_indices]
    if len(selected) != target_size:
        raise RuntimeError(f"selected {len(selected)} cases, expected {target_size}")
    return selected, quotas


def _allocate_quotas(counts: dict[str, int], target_size: int) -> dict[str, int]:
    total = sum(counts.values())
    raw = {route: count * target_size / total for route, count in counts.items()}
    quotas = {route: int(value) for route, value in raw.items()}
    remaining = target_size - sum(quotas.values())
    for route in sorted(counts, key=lambda item: (-(raw[item] - quotas[item]), item))[:remaining]:
        quotas[route] += 1
    return quotas


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a deterministic route-stratified benchmark sample.")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--target-size", type=int, required=True)
    parser.add_argument("--manifest-out")
    args = parser.parse_args()

    cases_path = Path(args.cases)
    out_path = Path(args.out)
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected, quotas = select_stratified_cases(cases, target_size=args.target_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in selected),
        encoding="utf-8",
    )
    manifest = {
        "source": str(cases_path),
        "target_size": args.target_size,
        "selected_size": len(selected),
        "route_quotas": quotas,
        "route_counts": Counter(str((case.get("expected") or {}).get("route") or "unknown") for case in selected),
        "selection": "deterministic_systematic_within_route",
    }
    if args.manifest_out:
        manifest_path = Path(args.manifest_out)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
