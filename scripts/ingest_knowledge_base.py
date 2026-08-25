from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mcp.knowledge_base import KnowledgeBase
from mcp.retrieval_adapter import catalog_product_documents


def build_documents(mock_dir: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = catalog_product_documents()
    policies = mock_dir / "policies.jsonl"

    for item in _read_jsonl(policies):
        docs.append(
            {
                "doc_id": item["policy_id"],
                "source": "policy",
                "doc_type": "policy",
                "snippet": f"{item['title']} {item['content']}",
                "updated_at": item.get("updated_at"),
                "metadata": item,
            }
        )

    return docs


def ingest(mock_dir: Path, knowledge_base: KnowledgeBase | None = None) -> int:
    kb = knowledge_base or KnowledgeBase()
    return kb.add_documents(build_documents(mock_dir))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock-dir", default="knowledge_base/mock")
    args = parser.parse_args()
    count = ingest(Path(args.mock_dir))
    print(json.dumps({"status": "ok", "ingested": count}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
