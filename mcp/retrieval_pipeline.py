from __future__ import annotations

import json
from typing import Any, Protocol

from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable
from mcp.retrieval_trace import RetrievalTrace


class RetrievalAdapter(Protocol):
    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        min_score: float = 0.0,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        ...


class QueryRewriter(Protocol):
    def rewrite(self, query: str, n: int = 3) -> list[str]:
        ...


class Reranker(Protocol):
    def rerank(self, query: str, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ...


class RetrievalPipeline:
    def __init__(
        self,
        adapter: RetrievalAdapter,
        rewriter: QueryRewriter | None = None,
        reranker: Reranker | None = None,
    ):
        self.adapter = adapter
        self.rewriter = rewriter
        self.reranker = reranker

    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        min_score: float = 0.0,
        limit: int = 3,
        trace: RetrievalTrace | None = None,
    ) -> list[dict[str, Any]]:
        queries = self._queries(query)
        docs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, item in enumerate(queries):
            channel_docs = self.adapter.search(item, filters=filters, min_score=min_score, limit=max(limit, 3))
            if trace is not None:
                trace.record_channel("original" if index == 0 else f"rewrite:{index}", item, channel_docs)
            for doc in channel_docs:
                doc_id = str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or doc)
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                docs.append(doc)
        if trace is not None:
            trace.record_merge(docs)
        reranked_docs = self._rerank(query, docs)
        if trace is not None:
            trace.record_rerank(docs, reranked_docs, enabled=self.reranker is not None)
        return reranked_docs[:limit]

    def _queries(self, query: str) -> list[str]:
        queries = [query]
        if not self.rewriter:
            return queries
        try:
            rewrites = self.rewriter.rewrite(query, n=3)
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        except Exception:
            return queries
        for item in rewrites or []:
            if item and item not in queries:
                queries.append(item)
        return queries

    def _rerank(self, query: str, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.reranker:
            return docs
        try:
            return self.reranker.rerank(query, docs)
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        except Exception:
            return docs


class LLMQueryRewriter:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def rewrite(self, query: str, n: int = 3) -> list[str]:
        try:
            result = self.llm.structured_json(
                "你是网球商城知识库检索查询改写器。只返回结构化查询列表。",
                (
                    f"把用户查询改写为最多 {n} 个不同角度的中文检索子查询。"
                    "子查询必须覆盖原始问题，不要添加用户没有表达的业务事实。"
                    f"\n用户查询: {query}"
                ),
                "query_rewrite_v2",
                timeout_s=self.timeout_s,
            )
            rewrites = result.get("queries") if isinstance(result, dict) else None
            if not isinstance(rewrites, list):
                raise LLMClientError("llm_schema_invalid")
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        result: list[str] = []
        for item in rewrites:
            value = str(item).strip()
            if value and value != query and value not in result:
                result.append(value)
        return result[:n]


class LLMReranker:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def rerank(self, query: str, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(docs) <= 1:
            return docs
        candidate_docs = docs[:20]
        candidates = [_doc_preview(doc) for doc in candidate_docs]
        try:
            result = self.llm.structured_json(
                "你是网球商城知识库检索重排器。只能重排已提供的文档 ID。",
                json.dumps({"query": query, "candidates": candidates}, ensure_ascii=False, sort_keys=True),
                "retrieval_rerank_v1",
                timeout_s=self.timeout_s,
            )
            ranked_doc_ids = result.get("ranked_doc_ids") if isinstance(result, dict) else None
            expected_ids = [str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or "") for doc in candidates]
            normalized_ids = [str(value) for value in ranked_doc_ids] if isinstance(ranked_doc_ids, list) else []
            if not normalized_ids or len(normalized_ids) != len(expected_ids) or set(normalized_ids) != set(expected_ids):
                raise LLMClientError("llm_schema_invalid")
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        by_id = {
            str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or ""): doc
            for doc in docs
        }
        return [by_id[doc_id] for doc_id in normalized_ids] + docs[len(candidate_docs) :]


def _doc_preview(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": doc.get("doc_id") or doc.get("id") or doc.get("source_id"),
        "doc_type": doc.get("doc_type"),
        "source": doc.get("source"),
        "snippet": str(doc.get("snippet") or doc.get("content") or "")[:240],
        "score": doc.get("score"),
    }
