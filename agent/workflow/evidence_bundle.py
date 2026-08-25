from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from api.schemas import Evidence


@dataclass(frozen=True)
class EvidenceRecord:
    """A compact, typed view of one verified evidence item."""

    source_id: str
    claim_type: str
    product_id: str | None
    value: Mapping[str, Any]
    updated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "claim_type": self.claim_type,
            "product_id": self.product_id,
            "value": dict(self.value),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class EvidenceBundle:
    """An index over verified Evidence objects, not a fact generator."""

    records: tuple[EvidenceRecord, ...] = ()

    @classmethod
    def from_evidence(cls, evidence: Iterable[Evidence]) -> "EvidenceBundle":
        records: list[EvidenceRecord] = []
        seen: set[tuple[str, str]] = set()
        for item in evidence:
            source_id = str(item.source_id or "").strip()
            claim_type = str(item.claim_type or "").strip()
            if not source_id or not claim_type or (source_id, claim_type) in seen:
                continue
            value = item.value if isinstance(item.value, Mapping) else {}
            records.append(
                EvidenceRecord(
                    source_id=source_id,
                    claim_type=claim_type,
                    product_id=_product_id(claim_type, value, source_id),
                    value=dict(value),
                    updated_at=item.updated_at,
                )
            )
            seen.add((source_id, claim_type))
        return cls(tuple(records))

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        return _unique(item.source_id for item in self.records)

    @property
    def product_ids(self) -> tuple[str, ...]:
        return _unique(item.product_id for item in self.records if item.product_id)

    def claim_types_for(self, product_id: str) -> tuple[str, ...]:
        return tuple(sorted({
            item.claim_type
            for item in self.records
            if item.product_id == str(product_id)
        }))

    def records_for_product(self, product_id: str) -> tuple[EvidenceRecord, ...]:
        return tuple(item for item in self.records if item.product_id == str(product_id))

    def to_prompt_payload(self) -> dict[str, Any]:
        by_product: dict[str, dict[str, Any]] = {}
        for product_id in self.product_ids:
            items = self.records_for_product(product_id)
            by_product[product_id] = {
                "evidence_ids": list(_unique(item.source_id for item in items)),
                "claim_types": list(self.claim_types_for(product_id)),
                "records": [item.to_dict() for item in items],
            }
        return {
            "evidence_ids": list(self.evidence_ids),
            "records": [item.to_dict() for item in self.records],
            "by_product": by_product,
            "instruction": (
                "EvidenceBundle is the complete verified evidence boundary. "
                "Every affirmative product, price, inventory, logistics, order, or policy claim "
                "must cite a record with the matching claim_type and source_id."
            ),
        }


def _product_id(claim_type: str, value: Mapping[str, Any], source_id: str) -> str | None:
    if claim_type in {"product_fact", "price", "inventory"}:
        return str(value.get("product_id") or source_id)
    return None


def _unique(values: Iterable[Any]) -> tuple[str, ...]:
    result: list[str] = []
    for value in values:
        if value is None:
            continue
        normalized = str(value).strip()
        if normalized and normalized not in result:
            result.append(normalized)
    return tuple(result)


__all__ = ["EvidenceBundle", "EvidenceRecord"]
