from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from api.schemas import Evidence
from mcp.retrieval_adapter import JSONLRetrievalAdapter
from mcp.retrieval_pipeline import LLMQueryRewriter, LLMReranker, QueryRewriter, Reranker, RetrievalPipeline
from mcp.retrieval_trace import IndexAudit, RetrievalTrace, document_fingerprint


class KnowledgeBase:
    def __init__(
        self,
        chroma_client_factory: Callable[[], Any] | None = None,
        collection_name: str = "knowledge_base",
        fallback: JSONLRetrievalAdapter | None = None,
        rewriter: QueryRewriter | None = None,
        reranker: Reranker | None = None,
        *,
        use_chroma: bool = True,
        configured_backend: str = "chroma",
        debug_trace: bool = False,
    ):
        self.fallback = fallback or JSONLRetrievalAdapter.default()
        self.collection = None
        self.collection_name = collection_name
        self.configured_backend = configured_backend
        self.debug_trace = debug_trace
        self.backend_name = "jsonl" if not use_chroma else "jsonl_fallback"
        self.last_trace: RetrievalTrace | None = None
        self._active_trace: RetrievalTrace | None = None
        self._initialization_failure_reason: str | None = None
        self._last_source_state = self._source_state("jsonl", None, "jsonl_selected")
        self._index_identity_cache: dict[tuple[str, int | None], dict[str, Any]] = {}
        self.rewriter = rewriter
        self.reranker = reranker
        self._pipeline = RetrievalPipeline(_KnowledgeBaseSearchAdapter(self), rewriter=rewriter, reranker=reranker) if rewriter or reranker else None
        if use_chroma:
            try:
                client = chroma_client_factory() if chroma_client_factory else _default_chroma_client()
                self.collection = client.get_or_create_collection(collection_name)
                self.backend_name = "chroma"
                self._last_source_state = self._source_state("chroma", None, "chroma_selected")
            except Exception:
                self.collection = None
                self._initialization_failure_reason = "chroma_initialization_failed"
                self._last_source_state = self._source_state(
                    "jsonl_fallback",
                    self._initialization_failure_reason,
                    None,
                )

    @classmethod
    def from_settings(cls, settings, llm=None) -> "KnowledgeBase":
        if settings.rag_backend in {"auto", "jsonl"}:
            kb = cls(
                use_chroma=False,
                configured_backend=settings.rag_backend,
            )
            kb.bind_llm(
                llm,
                timeout_s=settings.llm_timeout_s,
                rewrite_enabled=settings.rag_rewrite_enabled,
                rerank_enabled=settings.rag_rerank_enabled,
            )
            return kb
        if settings.rag_backend == "chroma":
            kb = cls(
                chroma_client_factory=lambda: _settings_chroma_client(
                    settings.chroma_path, settings.chroma_host, settings.chroma_port
                ),
                configured_backend="chroma",
            )
            kb.bind_llm(
                llm,
                timeout_s=settings.llm_timeout_s,
                rewrite_enabled=settings.rag_rewrite_enabled,
                rerank_enabled=settings.rag_rerank_enabled,
            )
            return kb
        kb = cls(
            use_chroma=False,
            configured_backend=str(settings.rag_backend),
        )
        kb.bind_llm(
            llm,
            timeout_s=settings.llm_timeout_s,
            rewrite_enabled=settings.rag_rewrite_enabled,
            rerank_enabled=settings.rag_rerank_enabled,
        )
        return kb

    def bind_llm(
        self,
        llm=None,
        timeout_s: float = 30.0,
        rewrite_enabled: bool = False,
        rerank_enabled: bool = False,
    ) -> None:
        self.rewriter = LLMQueryRewriter(llm, timeout_s=timeout_s) if rewrite_enabled and llm else None
        self.reranker = LLMReranker(llm, timeout_s=timeout_s) if rerank_enabled and llm else None
        self._pipeline = (
            RetrievalPipeline(_KnowledgeBaseSearchAdapter(self), rewriter=self.rewriter, reranker=self.reranker)
            if self.rewriter or self.reranker
            else None
        )

    def for_request(
        self,
        llm=None,
        timeout_s: float = 30.0,
        rewrite_enabled: bool = False,
        rerank_enabled: bool = False,
        debug_trace: bool | None = None,
    ) -> "KnowledgeBase":
        view = KnowledgeBase.__new__(KnowledgeBase)
        view.fallback = self.fallback
        view.collection = self.collection
        view.collection_name = self.collection_name
        view.configured_backend = self.configured_backend
        view.debug_trace = self.debug_trace if debug_trace is None else bool(debug_trace)
        view.backend_name = self.backend_name
        view.last_trace = None
        view._active_trace = None
        view._initialization_failure_reason = self._initialization_failure_reason
        view._last_source_state = dict(self._last_source_state)
        view._index_identity_cache = self._index_identity_cache
        view.rewriter = None
        view.reranker = None
        view._pipeline = None
        view.bind_llm(
            llm,
            timeout_s=timeout_s,
            rewrite_enabled=rewrite_enabled,
            rerank_enabled=rerank_enabled,
        )
        return view

    def search(
        self, query: str, filters: dict[str, Any] | None = None, min_score: float = 0.0, limit: int = 3
    ) -> list[dict[str, Any]]:
        trace = RetrievalTrace.start(
            query,
            filters,
            include_query=self.debug_trace,
            configured_backend=self.configured_backend,
        )
        self.last_trace = trace
        self._active_trace = trace
        try:
            if self._pipeline:
                docs = self._pipeline.search(
                    query,
                    filters=filters,
                    min_score=min_score,
                    limit=limit,
                    trace=trace,
                )
            else:
                docs = self._search_once(query, filters=filters, min_score=min_score, limit=limit)
            self._finish_trace(trace)
            return docs
        except Exception:
            self._finish_trace(trace)
            raise
        finally:
            self._active_trace = None

    def _search_once(
        self, query: str, filters: dict[str, Any] | None = None, min_score: float = 0.0, limit: int = 3
    ) -> list[dict[str, Any]]:
        if not self.collection:
            is_selected_jsonl = self._initialization_failure_reason is None
            reason = None if is_selected_jsonl else self._initialization_failure_reason
            backend = "jsonl" if is_selected_jsonl else "jsonl_fallback"
            self.backend_name = backend
            self._record_source_state(backend, reason, "jsonl_selected" if is_selected_jsonl else None)
            return self.fallback.search(query, filters=filters, min_score=min_score, limit=limit)
        try:
            if _collection_count(self.collection) == 0:
                self.backend_name = "jsonl_fallback"
                self._record_source_state("jsonl_fallback", "chroma_empty_collection", None)
                return self.fallback.search(query, filters=filters, min_score=min_score, limit=limit)
            where = filters or None
            result = self.collection.query(query_texts=[query], n_results=limit, where=where)
            docs = _normalize_chroma_result(result)
            docs = [doc for doc in docs if doc.get("score", 0.0) >= min_score]
            self.backend_name = "chroma"
            self._record_source_state("chroma", None, "chroma_selected")
            return docs[:limit]
        except Exception:
            self.backend_name = "jsonl_fallback"
            self._record_source_state("jsonl_fallback", "chroma_query_failed", None)
            return self.fallback.search(query, filters=filters, min_score=min_score, limit=limit)

    def audit_index(self, expected_docs: list[dict[str, Any]]) -> IndexAudit:
        expected_ids = _document_ids(expected_docs)
        expected_fingerprint = document_fingerprint(expected_docs)
        if not self.collection:
            actual_docs = _fallback_documents(self.fallback)
            if actual_docs is None:
                return IndexAudit(
                    configured_backend=self.configured_backend,
                    actual_backend="jsonl" if self._initialization_failure_reason is None else "jsonl_fallback",
                    collection_name=None,
                    expected_document_count=len(expected_docs),
                    actual_document_count=None,
                    expected_fingerprint=expected_fingerprint,
                    actual_fingerprint=None,
                    missing_doc_count=len(expected_ids),
                    unexpected_doc_count=0,
                    complete=False,
                    reason="jsonl_audit_unavailable",
                )
            return _make_index_audit(
                configured_backend=self.configured_backend,
                actual_backend="jsonl" if self._initialization_failure_reason is None else "jsonl_fallback",
                collection_name=None,
                expected_ids=expected_ids,
                actual_docs=actual_docs,
                expected_fingerprint=expected_fingerprint,
                reason=None if self._initialization_failure_reason is None else self._initialization_failure_reason,
            )
        try:
            actual_docs = _collection_documents(self.collection)
            return _make_index_audit(
                configured_backend=self.configured_backend,
                actual_backend="chroma",
                collection_name=self.collection_name,
                expected_ids=expected_ids,
                actual_docs=actual_docs,
                expected_fingerprint=expected_fingerprint,
                reason=None,
            )
        except Exception:
            return IndexAudit(
                configured_backend=self.configured_backend,
                actual_backend="chroma",
                collection_name=self.collection_name,
                expected_document_count=len(expected_docs),
                actual_document_count=None,
                expected_fingerprint=expected_fingerprint,
                actual_fingerprint=None,
                missing_doc_count=len(expected_ids),
                unexpected_doc_count=0,
                complete=False,
                reason="chroma_audit_failed",
            )

    def _record_source_state(
        self,
        actual_backend: str,
        fallback_reason: str | None,
        selection_reason: str | None,
    ) -> None:
        self._last_source_state = self._source_state(actual_backend, fallback_reason, selection_reason)
        if self._active_trace is not None:
            self._active_trace.record_source_event(**self._last_source_state)

    def _finish_trace(self, trace: RetrievalTrace) -> None:
        if trace.terminal is None:
            trace.finish(**self._last_source_state)

    def _source_state(
        self,
        actual_backend: str,
        fallback_reason: str | None,
        selection_reason: str | None,
    ) -> dict[str, Any]:
        return {
            "actual_backend": actual_backend,
            "fallback_reason": fallback_reason,
            "selection_reason": selection_reason,
            "index": self._index_identity(actual_backend),
        }

    def _index_identity(self, actual_backend: str) -> dict[str, Any]:
        if actual_backend != "chroma":
            docs = _fallback_documents(self.fallback)
            if docs is None:
                return {
                    "collection_name": None,
                    "document_count": None,
                    "fingerprint": None,
                }
            return {
                "collection_name": None,
                "document_count": len(docs),
                "fingerprint": document_fingerprint(docs),
            }
        count = _collection_count(self.collection)
        cache_key = ("chroma", count)
        if cache_key not in self._index_identity_cache:
            try:
                docs = _collection_documents(self.collection)
                self._index_identity_cache[cache_key] = {
                    "collection_name": self.collection_name,
                    "document_count": len(docs),
                    "fingerprint": document_fingerprint(docs),
                }
            except Exception:
                self._index_identity_cache[cache_key] = {
                    "collection_name": self.collection_name,
                    "document_count": count,
                    "fingerprint": None,
                }
        return dict(self._index_identity_cache[cache_key])

    def add_documents(self, docs: list[dict[str, Any]]) -> int:
        if not self.collection:
            return 0
        ids = [str(doc["doc_id"]) for doc in docs]
        documents = [str(doc.get("snippet") or doc.get("content") or "") for doc in docs]
        metadatas = [_flatten_metadata({k: v for k, v in doc.items() if k not in {"snippet", "content"}}) for doc in docs]
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(docs)

    def to_evidence(self, doc: dict[str, Any]) -> Evidence | None:
        return self.fallback.to_evidence(doc)


class _KnowledgeBaseSearchAdapter:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        min_score: float = 0.0,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        return self.kb._search_once(query, filters=filters, min_score=min_score, limit=limit)


def _default_chroma_client():
    import chromadb

    base = Path(__file__).resolve().parents[1] / ".chroma"
    return chromadb.PersistentClient(path=str(base))


def _settings_chroma_client(chroma_path: str, chroma_host: str = "", chroma_port: int = 8000):
    import chromadb

    if chroma_host:
        client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        client.heartbeat()
        return client
    return chromadb.PersistentClient(path=chroma_path)


def _normalize_chroma_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0] if result.get("distances") else []
    docs: list[dict[str, Any]] = []
    for idx, doc_id in enumerate(ids):
        metadata = metadatas[idx] if idx < len(metadatas) else {}
        distance = distances[idx] if idx < len(distances) else None
        docs.append(
            {
                **metadata,
                "doc_id": str(doc_id),
                "snippet": documents[idx] if idx < len(documents) else "",
                "metadata": metadata,
                "score": _distance_to_score(distance),
            }
        )
    return docs


def _collection_documents(collection) -> list[dict[str, Any]]:
    result = collection.get(include=["documents", "metadatas"])
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    docs: list[dict[str, Any]] = []
    for index, doc_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) and isinstance(metadatas[index], dict) else {}
        docs.append(
            {
                **metadata,
                "doc_id": str(doc_id),
                "snippet": documents[index] if index < len(documents) else "",
                "metadata": metadata,
            }
        )
    return docs


def _document_ids(docs: list[dict[str, Any]]) -> set[str]:
    return {
        str(doc.get("doc_id") or doc.get("id") or doc.get("source_id") or "")
        for doc in docs
        if doc.get("doc_id") or doc.get("id") or doc.get("source_id")
    }


def _fallback_documents(adapter) -> list[dict[str, Any]] | None:
    docs = getattr(adapter, "docs", None)
    if not isinstance(docs, list):
        return None
    return list(docs)


def _make_index_audit(
    *,
    configured_backend: str,
    actual_backend: str,
    collection_name: str | None,
    expected_ids: set[str],
    actual_docs: list[dict[str, Any]],
    expected_fingerprint: str,
    reason: str | None,
) -> IndexAudit:
    actual_ids = _document_ids(actual_docs)
    actual_fingerprint = document_fingerprint(actual_docs)
    missing_doc_count = len(expected_ids - actual_ids)
    unexpected_doc_count = len(actual_ids - expected_ids)
    return IndexAudit(
        configured_backend=configured_backend,
        actual_backend=actual_backend,
        collection_name=collection_name,
        expected_document_count=len(expected_ids),
        actual_document_count=len(actual_docs),
        expected_fingerprint=expected_fingerprint,
        actual_fingerprint=actual_fingerprint,
        missing_doc_count=missing_doc_count,
        unexpected_doc_count=unexpected_doc_count,
        complete=(
            missing_doc_count == 0
            and unexpected_doc_count == 0
            and expected_fingerprint == actual_fingerprint
        ),
        reason=reason,
    )


def _flatten_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    nested = metadata.get("metadata")
    for key, value in metadata.items():
        if key == "metadata":
            continue
        flat[key] = _metadata_value(value)
    if isinstance(nested, dict):
        for key, value in nested.items():
            flat[f"meta_{key}"] = _metadata_value(value)
    return flat


def _metadata_value(value: Any) -> str | int | float | bool | None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _collection_count(collection) -> int | None:
    try:
        return int(collection.count())
    except Exception:
        return None


def _distance_to_score(distance: float | None) -> float:
    if distance is None:
        return 1.0
    return max(0.0, round(1.0 - float(distance), 4))

__all__ = ["KnowledgeBase", "JSONLRetrievalAdapter"]
