from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from api.schemas import Evidence
from mcp.catalog_repository import CatalogRepository, _family_id, category_terms_for_query


BASE_DIR = Path(__file__).resolve().parents[1]


class JSONLRetrievalAdapter:
    def __init__(self, docs: list[dict[str, Any]]):
        self.docs = docs

    @classmethod
    def default(cls) -> "JSONLRetrievalAdapter":
        docs: list[dict[str, Any]] = []
        mock_dir = BASE_DIR / "knowledge_base" / "mock"
        policies = mock_dir / "policies.jsonl"
        docs.extend(catalog_product_documents())
        if policies.exists():
            for item in _read_jsonl(policies):
                docs.append(
                    {
                        "doc_id": item["policy_id"],
                        "source": "policy",
                        "doc_type": "policy",
                        "snippet": f"{item['title']} {item['content']}",
                        "updated_at": item["updated_at"],
                        "metadata": item,
                    }
                )
        return cls(docs)

    def search(
        self, query: str, filters: dict[str, Any] | None = None, min_score: float = 0.0, limit: int = 3
    ) -> list[dict[str, Any]]:
        tokens = [token for token in _tokens(query) if token]
        results: list[dict[str, Any]] = []
        for doc in self.docs:
            if filters and any(doc.get(key) != value for key, value in filters.items()):
                continue
            haystack = doc["snippet"].lower()
            score = sum(1 for token in tokens if token.lower() in haystack) / max(len(tokens), 1)
            if score >= min_score:
                results.append({**doc, "score": round(score, 4)})
        return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]

    def to_evidence(self, doc: dict[str, Any]) -> Evidence | None:
        if doc.get("doc_type") == "policy":
            return Evidence(
                claim_type="policy",
                source_id=doc["doc_id"],
                value=doc.get("metadata", {}),
                updated_at=doc.get("updated_at"),
            )
        if doc.get("doc_type") == "product_fact":
            return Evidence(
                claim_type="product_fact",
                source_id=doc["doc_id"],
                value=doc.get("metadata", {}),
                updated_at=doc.get("updated_at"),
            )
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def catalog_product_documents(catalog_path: str | Path | None = None) -> list[dict[str, Any]]:
    repository = CatalogRepository(catalog_path) if catalog_path else CatalogRepository()
    docs: list[dict[str, Any]] = []
    for item in repository.products:
        product_id = item.get("product_id")
        if not product_id:
            continue
        metadata = dict(item)
        docs.append(
            {
                "doc_id": str(product_id),
                "family_id": _family_id(metadata),
                "source": "product_catalog",
                "doc_type": "product_fact",
                "snippet": _catalog_snippet(metadata),
                "updated_at": item.get("updated_at") or item.get("fact_checked_at"),
                "metadata": metadata,
            }
        )
    return docs


def _catalog_snippet(product: dict[str, Any]) -> str:
    fields = [
        product.get("display_name") or product.get("name"),
        product.get("brand"),
        product.get("category"),
        product.get("series"),
        product.get("model"),
        product.get("aliases"),
        product.get("summary"),
        product.get("fit"),
        product.get("scenarios"),
        product.get("positioning"),
        product.get("comparison"),
        product.get("compatibility"),
        product.get("specs"),
        product.get("faq"),
    ]
    return " ".join(_text(value) for value in fields if value)


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _tokens(query: str) -> list[str]:
    normalized = query.replace("，", " ").replace("。", " ").replace("？", " ").replace("?", " ")
    tokens = normalized.split()
    if len(tokens) <= 1:
        tokens.extend([char for char in query if char.strip()])
    return list(dict.fromkeys(tokens + category_terms_for_query(query)))
