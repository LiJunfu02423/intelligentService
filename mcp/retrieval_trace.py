from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def query_sha256(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def project_document(doc: dict[str, Any], rank: int) -> dict[str, Any]:
    metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    result: dict[str, Any] = {
        "doc_id": str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or ""),
        "rank": rank,
    }
    score = doc.get("score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        result["score"] = float(score)
    family_id = doc.get("family_id") or metadata.get("family_id") or doc.get("meta_family_id")
    if family_id:
        result["family_id"] = str(family_id)
    source = doc.get("source")
    if source:
        result["source"] = str(source)
    return result


def document_fingerprint(docs: list[dict[str, Any]]) -> str:
    identities = [_document_identity(doc) for doc in docs]
    payload = json.dumps(sorted(identities, key=lambda item: item["doc_id"]), ensure_ascii=True, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _document_identity(doc: dict[str, Any]) -> dict[str, str]:
    metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    return {
        "doc_id": str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or ""),
        "source": str(doc.get("source") or metadata.get("source") or ""),
        "doc_type": str(doc.get("doc_type") or metadata.get("doc_type") or ""),
        "updated_at": str(doc.get("updated_at") or metadata.get("updated_at") or ""),
        "snippet_sha256": query_sha256(str(doc.get("snippet") or doc.get("content") or "")),
    }


@dataclass(frozen=True)
class IndexAudit:
    configured_backend: str
    actual_backend: str
    collection_name: str | None
    expected_document_count: int
    actual_document_count: int | None
    expected_fingerprint: str
    actual_fingerprint: str | None
    missing_doc_count: int
    unexpected_doc_count: int
    complete: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_backend": self.configured_backend,
            "actual_backend": self.actual_backend,
            "collection_name": self.collection_name,
            "expected_document_count": self.expected_document_count,
            "actual_document_count": self.actual_document_count,
            "expected_fingerprint": self.expected_fingerprint,
            "actual_fingerprint": self.actual_fingerprint,
            "missing_doc_count": self.missing_doc_count,
            "unexpected_doc_count": self.unexpected_doc_count,
            "complete": self.complete,
            "reason": self.reason,
        }


@dataclass
class RetrievalTrace:
    query: dict[str, Any]
    filter_keys: list[str]
    configured_backend: str | None = None
    index: dict[str, Any] | None = None
    channels: list[dict[str, Any]] = field(default_factory=list)
    merge: dict[str, Any] | None = None
    rerank: dict[str, Any] | None = None
    source_events: list[dict[str, Any]] = field(default_factory=list)
    terminal: dict[str, Any] | None = None
    _include_query: bool = field(default=False, repr=False)

    @classmethod
    def start(
        cls,
        query: str,
        filters: dict[str, Any] | None,
        *,
        include_query: bool = False,
        configured_backend: str | None = None,
        index: dict[str, Any] | None = None,
    ) -> "RetrievalTrace":
        return cls(
            query=_query_projection(query, include_query),
            filter_keys=sorted(str(key) for key in (filters or {})),
            configured_backend=configured_backend,
            index=copy.deepcopy(index),
            _include_query=include_query,
        )

    def record_channel(self, channel: str, query: str, docs: list[dict[str, Any]]) -> None:
        self.channels.append(
            {
                "channel": str(channel),
                "query": _query_projection(query, self._include_query),
                "candidates": [project_document(doc, rank=index + 1) for index, doc in enumerate(docs)],
            }
        )

    def record_merge(self, docs: list[dict[str, Any]]) -> None:
        self.merge = {
            "candidate_doc_ids": [str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or "") for doc in docs],
            "candidate_count": len(docs),
        }

    def record_rerank(
        self,
        input_docs: list[dict[str, Any]],
        output_docs: list[dict[str, Any]],
        *,
        enabled: bool,
    ) -> None:
        self.rerank = {
            "enabled": enabled,
            "input_doc_ids": [
                str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or "") for doc in input_docs
            ],
            "output_doc_ids": [
                str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or "") for doc in output_docs
            ],
        }

    def record_source_event(
        self,
        *,
        actual_backend: str,
        fallback_reason: str | None,
        selection_reason: str | None = None,
        index: dict[str, Any] | None = None,
    ) -> None:
        event = {
            "actual_backend": actual_backend,
            "fallback_reason": fallback_reason,
        }
        if selection_reason is not None:
            event["selection_reason"] = selection_reason
        if index is not None:
            event["index"] = copy.deepcopy(index)
        self.source_events.append(event)

    def finish(
        self,
        *,
        actual_backend: str,
        fallback_reason: str | None,
        selection_reason: str | None = None,
        index: dict[str, Any] | None = None,
    ) -> None:
        self.terminal = {
            "actual_backend": actual_backend,
            "fallback_reason": fallback_reason,
        }
        if selection_reason is not None:
            self.terminal["selection_reason"] = selection_reason
        if index is not None:
            self.terminal["index"] = copy.deepcopy(index)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "query": self.query,
                "filter_keys": self.filter_keys,
                "configured_backend": self.configured_backend,
                "index": self.index,
                "channels": self.channels,
                "merge": self.merge,
                "rerank": self.rerank,
                "source_events": self.source_events,
                "terminal": self.terminal,
            }
        )


def _query_projection(query: str, include_query: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "sha256": query_sha256(query),
        "length": len(query),
    }
    if include_query:
        result["raw"] = query
    return result


__all__ = [
    "IndexAudit",
    "RetrievalTrace",
    "document_fingerprint",
    "project_document",
    "query_sha256",
]
