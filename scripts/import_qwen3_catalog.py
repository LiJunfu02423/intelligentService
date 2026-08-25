from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT.parent / "Qwen3-tennisAgent" / "knowledge_base" / "realism_v2" / "products" / "normalized_products.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "catalog" / "products.jsonl"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "catalog" / "catalog_manifest.json"


def import_catalog(source: Path, output: Path, manifest: Path) -> dict:
    rows = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("product_id") or not row.get("display_name"):
            raise ValueError("every catalog row must contain product_id and display_name")
        normalized = dict(row)
        normalized.setdefault("name", normalized["display_name"])
        normalized.setdefault("updated_at", normalized.get("fact_checked_at", ""))
        rows.append(normalized)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    result = {
        "schema_version": "catalog_import_v1",
        "source": str(source.resolve()),
        "source_sha256": source_hash,
        "output": str(output.resolve()),
        "row_count": len(rows),
        "categories": dict(sorted(Counter(row.get("category", "unknown") for row in rows).items())),
        "price_field": "store_price_usd",
        "inventory_field": None,
        "inventory_policy": "inventory must come from the inventory tool; never infer it from catalog text",
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Qwen3-tennisAgent's normalized catalog into intelligentServer")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    result = import_catalog(args.source, args.output, args.manifest)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
