from __future__ import annotations

import copy
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

from mcp.catalog_repository import _family_id as catalog_family_id


RRF_K = 60
CHANNEL_NAMES = ("constraint", "lexical", "semantic")


class ProductFamilyChannel(Protocol):
    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        ...


@dataclass(frozen=True)
class ProductFamilySearchResult:
    products: list[dict[str, Any]]
    trace: dict[str, Any]


@dataclass(frozen=True)
class SemanticSearchResult:
    items: list[dict[str, Any]]
    reason: str | None = None
    audit: "SemanticIndexAudit | None" = None


@dataclass(frozen=True)
class SemanticIndexAudit:
    collection_name: str
    model_id: str
    expected_fingerprint: str
    actual_fingerprint: str | None
    expected_document_count: int
    actual_document_count: int | None
    complete: bool
    reason: str | None = None


class LocalBGEEmbedder:
    """Lazy local BGE-M3 embedder using Transformers mean pooling."""

    def __init__(
        self,
        model_name_or_path: str | None = None,
        *,
        device: str | None = None,
        local_files_only: bool | None = None,
        max_length: int = 512,
    ):
        model_name_or_path = model_name_or_path or os.getenv("BGE_M3_MODEL_PATH") or "BAAI/bge-m3"
        self.model_id = str(model_name_or_path)
        self.model_name_or_path = model_name_or_path
        self.device = device or os.getenv("BGE_M3_DEVICE")
        self.local_files_only = (
            _env_bool(os.getenv("BGE_M3_LOCAL_FILES_ONLY"), True)
            if local_files_only is None
            else local_files_only
        )
        self.max_length = max_length
        self._tokenizer = None
        self._model = None
        self._load_lock = RLock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._load()
        import torch

        encoded = self._tokenizer(
            [str(text) for text in texts],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self._model.device) for key, value in encoded.items()}
        with torch.no_grad():
            output = self._model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).expand(output.size()).float()
        pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.detach().cpu().tolist()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            self._load_model()

    def warm(self) -> None:
        self._load()

    def _load_model(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        import torch

        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            local_files_only=self.local_files_only,
        )
        self._model = AutoModel.from_pretrained(
            self.model_name_or_path,
            local_files_only=self.local_files_only,
        ).to(target_device)
        self._model.eval()


class ProductFamilyRetriever:
    """Fuse independent catalog channels at product-family granularity."""

    def __init__(
        self,
        *,
        constraint_channel: ProductFamilyChannel | None = None,
        lexical_channel: ProductFamilyChannel | None = None,
        semantic_channel: ProductFamilyChannel | None = None,
        catalog_repository: Any | None = None,
        lexical_retrieval: Any | None = None,
        semantic_index: ProductFamilySemanticIndex | None = None,
        max_channel_candidates: int = 20,
    ):
        self.catalog_repository = catalog_repository
        self.lexical_retrieval = lexical_retrieval
        self.semantic_index = semantic_index
        if constraint_channel is None and catalog_repository is not None:
            constraint_channel = _CatalogConstraintChannel(catalog_repository)
        if lexical_channel is None and lexical_retrieval is not None:
            lexical_channel = _KnowledgeBaseFamilyChannel(lexical_retrieval, catalog_repository)
        if semantic_channel is None and semantic_index is not None:
            semantic_channel = _SemanticFamilyChannel(semantic_index, catalog_repository)
        self.channels = {
            "constraint": constraint_channel,
            "lexical": lexical_channel,
            "semantic": semantic_channel,
        }
        self.max_channel_candidates = max(1, int(max_channel_candidates))

    @classmethod
    def from_runtime(
        cls,
        *,
        catalog_repository: Any,
        lexical_retrieval: Any | None = None,
        semantic_index: ProductFamilySemanticIndex | None = None,
        max_channel_candidates: int = 20,
    ) -> "ProductFamilyRetriever":
        return cls(
            catalog_repository=catalog_repository,
            lexical_retrieval=lexical_retrieval,
            semantic_index=semantic_index,
            max_channel_candidates=max_channel_candidates,
        )

    def for_request(
        self,
        *,
        llm: Any | None = None,
        lexical_retrieval: Any | None = None,
        timeout_s: float = 30.0,
    ) -> "ProductFamilyRetriever":
        del llm, timeout_s
        if lexical_retrieval is None or lexical_retrieval is self.lexical_retrieval:
            return self
        return ProductFamilyRetriever(
            constraint_channel=(
                _CatalogConstraintChannel(self.catalog_repository)
                if self.catalog_repository is not None
                else self.channels["constraint"]
            ),
            lexical_channel=_KnowledgeBaseFamilyChannel(lexical_retrieval, self.catalog_repository),
            semantic_channel=(
                _SemanticFamilyChannel(self.semantic_index, self.catalog_repository)
                if self.semantic_index is not None
                else self.channels["semantic"]
            ),
            catalog_repository=self.catalog_repository,
            lexical_retrieval=lexical_retrieval,
            semantic_index=self.semantic_index,
            max_channel_candidates=self.max_channel_candidates,
        )

    def prewarm_semantic(self) -> str | None:
        if self.semantic_index is None:
            return "semantic_index_disabled"
        prewarm = getattr(self.semantic_index, "prewarm", None)
        if not callable(prewarm):
            return "semantic_index_prewarm_unsupported"
        result = prewarm()
        return result if isinstance(result, str) else None

    def search(
        self,
        query: str,
        *,
        category: str | None = None,
        brand: str | None = None,
        skill_level: str | None = None,
        budget: str | int | float | None = None,
        budget_currency: str | None = None,
        limit: int = 3,
    ) -> ProductFamilySearchResult:
        kwargs = {
            "category": category,
            "brand": brand,
            "skill_level": skill_level,
            "budget": budget,
            "budget_currency": budget_currency,
            "limit": self.max_channel_candidates,
        }
        raw_results: dict[str, list[dict[str, Any]]] = {name: [] for name in CHANNEL_NAMES}
        errors: dict[str, str] = {}
        active = [(name, channel) for name, channel in self.channels.items() if channel is not None]
        if active:
            with ThreadPoolExecutor(max_workers=len(active), thread_name_prefix="family-retrieval") as pool:
                futures = {
                    name: pool.submit(channel.search, query, **kwargs)
                    for name, channel in active
                }
                for name in CHANNEL_NAMES:
                    future = futures.get(name)
                    if future is None:
                        continue
                    try:
                        values = future.result()
                        raw_results[name] = [
                            dict(item) for item in values or [] if isinstance(item, dict)
                        ][: self.max_channel_candidates]
                    except Exception as exc:
                        errors[name] = exc.__class__.__name__

        channel_trace = []
        for name in CHANNEL_NAMES:
            items = raw_results[name]
            channel_reason = getattr(self.channels[name], "last_reason", None)
            channel_entry: dict[str, Any] = {
                "channel": name,
                "status": (
                    "error"
                    if name in errors
                    else "disabled"
                    if self.channels[name] is None
                    else "unavailable"
                    if channel_reason
                    else "ok"
                ),
                "candidate_count": len(items),
                "candidates": [],
            }
            if channel_reason:
                channel_entry["reason"] = channel_reason
            if name in errors:
                channel_entry["error_code"] = errors[name]
            for rank, item in enumerate(items, start=1):
                channel_entry["candidates"].append(
                    {
                        "family_id": _family_id(item),
                        "product_id": _product_id(item),
                        "rank": rank,
                        "score": _numeric_score(item.get("score")),
                    }
                )
            channel_trace.append(channel_entry)

        candidates = _fuse_families(raw_results)
        products = sorted(
            candidates.values(),
            key=lambda item: (-float(item["_rrf_score"]), int(item["_first_rank"]), item["family_id"]),
        )[: max(0, int(limit))]
        for product in products:
            product.pop("_rrf_score", None)
            product.pop("_first_rank", None)
        total_candidates = sum(len(items) for items in raw_results.values())
        trace = {
            "channels": channel_trace,
            "merge": {
                "candidate_family_ids": [item["family_id"] for item in products],
                "candidate_count": len(products),
                "input_candidate_count": total_candidates,
                "unique_family_count": len(candidates),
                "duplicate_family_count": max(0, total_candidates - len(candidates)),
                "rrf_k": RRF_K,
            },
            "rerank": {"enabled": False, "input_family_ids": [item["family_id"] for item in products]},
        }
        return ProductFamilySearchResult(products=products, trace=trace)


class _CatalogConstraintChannel:
    def __init__(self, repository: Any):
        self.repository = repository

    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        return self.repository.search_product_families(
            query=query,
            category=kwargs.get("category"),
            brand=kwargs.get("brand"),
            skill_level=kwargs.get("skill_level"),
            budget=_comparable_budget(kwargs.get("budget"), kwargs.get("budget_currency")),
            limit=int(kwargs.get("limit") or 20),
        )


class _KnowledgeBaseFamilyChannel:
    def __init__(self, retrieval: Any, catalog_repository: Any | None):
        self.retrieval = retrieval
        self.catalog_repository = catalog_repository
        self.last_reason: str | None = None

    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.last_reason = None
        documents = self.retrieval.search(
            query,
            filters={"doc_type": "product_fact"},
            min_score=0.0,
            limit=int(kwargs.get("limit") or 20),
        )
        eligible = _eligible_family_ids(self.catalog_repository, kwargs)
        results = []
        for document in documents or []:
            item = _retrieval_item(document)
            if eligible and item.get("family_id") not in eligible:
                continue
            results.append(_enrich_catalog_item(item, self.catalog_repository))
        return results


class _SemanticFamilyChannel:
    def __init__(self, index: ProductFamilySemanticIndex, catalog_repository: Any | None):
        self.index = index
        self.catalog_repository = catalog_repository
        self.last_reason: str | None = None

    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        result = self.index.search(query, limit=int(kwargs.get("limit") or 20))
        self.last_reason = result.reason
        eligible = _eligible_family_ids(self.catalog_repository, kwargs)
        results = []
        for item in result.items:
            normalized = dict(item)
            if eligible and normalized.get("family_id") not in eligible:
                continue
            results.append(_enrich_catalog_item(normalized, self.catalog_repository))
        return results


class ProductFamilySemanticIndex:
    """Read-only-by-default Chroma index for family-level semantic retrieval."""

    COLLECTION_NAME = "product_family_semantic_v1"

    def __init__(
        self,
        *,
        chroma_path: str | Path,
        embedder: Any,
        model_id: str | None = None,
        collection_name: str = COLLECTION_NAME,
        expected_documents: list[dict[str, Any]] | None = None,
    ):
        self.chroma_path = Path(chroma_path)
        self.embedder = embedder
        self.model_id = str(model_id or getattr(embedder, "model_id", "unknown"))
        self.collection_name = collection_name
        normalized_expected = [_normalize_family_doc(doc) for doc in (expected_documents or [])]
        self.expected_fingerprint = _family_corpus_fingerprint(normalized_expected) if normalized_expected else None
        self.expected_document_count = len(normalized_expected) if normalized_expected else None

    def search(self, query: str, *, limit: int = 20) -> SemanticSearchResult:
        client = self._open_existing_client()
        if client is None:
            return SemanticSearchResult([], reason="semantic_index_missing")
        try:
            collection = client.get_collection(self.collection_name)
        except Exception:
            return SemanticSearchResult([], reason="semantic_index_missing")
        try:
            count = int(collection.count())
            if count <= 0:
                return SemanticSearchResult([], reason="semantic_index_empty")
            audit = self._audit_collection(collection)
            if not audit.complete:
                return SemanticSearchResult([], reason=audit.reason, audit=audit)
            embeddings = self.embedder.embed([query])
            result = collection.query(
                query_embeddings=embeddings,
                n_results=min(max(1, int(limit)), count),
                include=["documents", "metadatas", "distances"],
            )
            items = _normalize_semantic_result(result)
            return SemanticSearchResult(items, audit=audit)
        except Exception:
            return SemanticSearchResult([], reason="semantic_index_query_failed")

    def prewarm(self) -> str | None:
        """Warm an already validated read-only index without writing to Chroma."""
        client = self._open_existing_client()
        if client is None:
            return "semantic_index_missing"
        try:
            collection = client.get_collection(self.collection_name)
            count = int(collection.count())
            if count <= 0:
                return "semantic_index_empty"
            audit = self._audit_collection(collection)
            if not audit.complete:
                return audit.reason or "semantic_index_unavailable"
            warm = getattr(self.embedder, "warm", None)
            if callable(warm):
                warm()
            else:
                self.embedder.embed(["semantic retrieval warmup"])
            return None
        except Exception:
            return "semantic_index_warmup_failed"

    def build(self, docs: list[dict[str, Any]], *, allow_write: bool = False) -> SemanticIndexAudit:
        if not allow_write:
            raise PermissionError("semantic_index_write_requires_explicit_allow_write")
        if not docs:
            raise ValueError("semantic_index_documents_required")
        import chromadb

        normalized = [_normalize_family_doc(doc) for doc in docs]
        fingerprint = _family_corpus_fingerprint(normalized)
        embeddings = self.embedder.embed([doc["snippet"] for doc in normalized])
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.chroma_path))
        collection = client.get_or_create_collection(
            self.collection_name,
            metadata={"description": "product family semantic retrieval", "model_id": self.model_id},
        )
        collection.upsert(
            ids=[doc["family_id"] for doc in normalized],
            documents=[doc["snippet"] for doc in normalized],
            embeddings=embeddings,
            metadatas=[
                {
                    "family_id": doc["family_id"],
                    "product_id": doc["product_id"],
                    "category": str(doc.get("category") or ""),
                    "brand": str(doc.get("brand") or ""),
                    "variant_product_ids": json.dumps(
                        [str(item) for item in (doc.get("variant_product_ids") or [])],
                        ensure_ascii=False,
                    ),
                    "model_id": self.model_id,
                    "corpus_fingerprint": fingerprint,
                }
                for doc in normalized
            ],
        )
        return self._audit_collection(collection, expected_docs=normalized)

    def _open_existing_client(self):
        if not (self.chroma_path / "chroma.sqlite3").exists():
            return None
        try:
            import chromadb

            return chromadb.PersistentClient(path=str(self.chroma_path))
        except Exception:
            return None

    def _audit_collection(
        self,
        collection,
        *,
        expected_docs: list[dict[str, Any]] | None = None,
    ) -> SemanticIndexAudit:
        payload = collection.get(include=["documents", "metadatas"])
        actual_docs = _semantic_docs_from_collection(payload)
        expected_docs = expected_docs or actual_docs
        expected_fingerprint = self.expected_fingerprint or _family_corpus_fingerprint(expected_docs)
        expected_document_count = self.expected_document_count or len(expected_docs)
        actual_fingerprint = _family_corpus_fingerprint(actual_docs)
        model_ids = {str(item.get("model_id") or "") for item in actual_docs}
        model_matches = model_ids == {self.model_id}
        complete = (
            len(actual_docs) == expected_document_count
            and expected_fingerprint == actual_fingerprint
            and model_matches
        )
        reason = None
        if not model_matches:
            reason = "semantic_index_model_mismatch"
        elif expected_fingerprint != actual_fingerprint:
            reason = "semantic_index_corpus_mismatch"
        elif len(actual_docs) != expected_document_count:
            reason = "semantic_index_count_mismatch"
        return SemanticIndexAudit(
            collection_name=self.collection_name,
            model_id=self.model_id,
            expected_fingerprint=expected_fingerprint,
            actual_fingerprint=actual_fingerprint,
            expected_document_count=expected_document_count,
            actual_document_count=len(actual_docs),
            complete=complete,
            reason=reason,
        )


def family_documents_from_repository(repository: Any) -> list[dict[str, Any]]:
    """Create the stable family corpus used by both build-time and runtime audit."""
    families = repository.search_product_families(
        query="",
        limit=len(getattr(repository, "products", [])),
    )
    documents = []
    for family in families:
        document = dict(family)
        document["snippet"] = _family_snippet(family)
        documents.append(document)
    return documents


def _fuse_families(channel_results: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    families: dict[str, dict[str, Any]] = {}
    for channel_name in CHANNEL_NAMES:
        for rank, item in enumerate(channel_results.get(channel_name, []), start=1):
            family_id = _family_id(item)
            if not family_id:
                continue
            product_id = _product_id(item)
            family = families.setdefault(
                family_id,
                {
                    **copy.deepcopy(item),
                    "family_id": family_id,
                    "variant_product_ids": [],
                    "retrieval_provenance": {
                        "channels": [],
                        "ranks": {},
                        "scores": {},
                    },
                    "_rrf_score": 0.0,
                    "_first_rank": rank,
                },
            )
            family["_rrf_score"] += 1.0 / (RRF_K + rank)
            family["_first_rank"] = min(int(family["_first_rank"]), rank)
            if product_id and product_id not in family["variant_product_ids"]:
                family["variant_product_ids"].append(product_id)
            provenance = family["retrieval_provenance"]
            if channel_name not in provenance["channels"]:
                provenance["channels"].append(channel_name)
            provenance["ranks"][channel_name] = rank
            provenance["scores"][channel_name] = _numeric_score(item.get("score"))
    return families


def _family_id(item: dict[str, Any]) -> str:
    value = item.get("family_id")
    if value:
        return str(value)
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    value = metadata.get("family_id") or item.get("meta_family_id")
    return str(value) if value else _product_id(item)


def _product_id(item: dict[str, Any]) -> str:
    return str(item.get("product_id") or item.get("doc_id") or item.get("id") or "")


def _comparable_budget(value: Any, currency: Any) -> Any:
    if currency and str(currency).strip().upper() not in {"USD"}:
        return None
    return value


def _eligible_family_ids(repository: Any | None, kwargs: dict[str, Any]) -> set[str]:
    if repository is None:
        return set()
    families = repository.search_product_families(
        query="",
        category=kwargs.get("category"),
        brand=kwargs.get("brand"),
        skill_level=kwargs.get("skill_level"),
        budget=_comparable_budget(kwargs.get("budget"), kwargs.get("budget_currency")),
        limit=len(getattr(repository, "products", [])) or int(kwargs.get("limit") or 20),
    )
    return {str(item.get("family_id")) for item in families if item.get("family_id")}


def _retrieval_item(document: dict[str, Any]) -> dict[str, Any]:
    metadata = document.get("metadata") if isinstance(document.get("metadata"), dict) else {}
    item = dict(metadata)
    item.update(
        {
            "product_id": str(document.get("product_id") or document.get("doc_id") or item.get("product_id") or ""),
            "family_id": str(
                document.get("family_id") or metadata.get("family_id") or item.get("product_id") or ""
            ),
            "snippet": document.get("snippet") or item.get("summary") or "",
            "score": document.get("score"),
        }
    )
    return item


def _enrich_catalog_item(item: dict[str, Any], repository: Any | None) -> dict[str, Any]:
    if repository is None:
        return item
    product_id = _product_id(item)
    product = repository.get_product(product_id) if product_id else None
    if product is None:
        return item
    enriched = {**product, **item}
    family_id = str(item.get("family_id") or catalog_family_id(product))
    enriched["family_id"] = family_id
    members = getattr(repository, "_family_members", {}).get(family_id, [])
    if members:
        enriched["variant_product_ids"] = [str(member["product_id"]) for member in members if member.get("product_id")]
        enriched["variant_count"] = len(enriched["variant_product_ids"])
    return enriched


def _numeric_score(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _env_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_family_doc(doc: dict[str, Any]) -> dict[str, Any]:
    metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    family_id = str(doc.get("family_id") or metadata.get("family_id") or "")
    product_id = str(
        doc.get("product_id")
        or metadata.get("product_id")
        or doc.get("doc_id")
        or family_id
    )
    snippet = str(
        doc.get("snippet")
        or doc.get("text")
        or doc.get("display_name")
        or family_id
    ).strip()
    if not family_id or not snippet:
        raise ValueError("semantic_index_family_id_and_snippet_required")
    normalized = dict(doc)
    normalized.update(
        {
            "family_id": family_id,
            "product_id": product_id,
            "snippet": snippet,
        }
    )
    return normalized


def _family_snippet(family: dict[str, Any]) -> str:
    values = [
        family.get("display_name") or family.get("name"),
        family.get("brand"),
        family.get("category"),
        family.get("series"),
        family.get("model"),
        family.get("aliases"),
        family.get("summary"),
        family.get("fit"),
        family.get("scenarios"),
        family.get("positioning"),
        family.get("comparison"),
        family.get("compatibility"),
        family.get("specs"),
        family.get("faq"),
    ]
    return " ".join(_flatten_semantic_text(value) for value in values if value).strip()


def _flatten_semantic_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _family_corpus_fingerprint(docs: list[dict[str, Any]]) -> str:
    identity = []
    for raw_doc in docs:
        doc = _normalize_family_doc(raw_doc)
        identity.append(
            {
                "family_id": doc["family_id"],
                "product_id": doc["product_id"],
                "snippet": doc["snippet"],
                "category": str(doc.get("category") or ""),
                "brand": str(doc.get("brand") or ""),
                "variant_product_ids": sorted(str(item) for item in (doc.get("variant_product_ids") or [])),
            }
        )
    payload = json.dumps(sorted(identity, key=lambda item: (item["family_id"], item["product_id"])), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _semantic_docs_from_collection(payload: dict[str, Any]) -> list[dict[str, Any]]:
    ids = payload.get("ids") or []
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    docs = []
    for index, doc_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        metadata = _decode_variant_metadata(metadata)
        document = documents[index] if index < len(documents) and documents[index] else ""
        item = dict(metadata)
        item.setdefault("family_id", metadata.get("family_id") or str(doc_id))
        item.setdefault("product_id", metadata.get("product_id") or str(doc_id))
        item["snippet"] = str(document)
        docs.append(item)
    return docs


def _decode_variant_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    decoded = dict(metadata)
    raw_variants = decoded.get("variant_product_ids")
    if isinstance(raw_variants, str):
        try:
            parsed = json.loads(raw_variants)
        except json.JSONDecodeError:
            parsed = []
        decoded["variant_product_ids"] = parsed if isinstance(parsed, list) else []
    return decoded


def _normalize_semantic_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    items = []
    for index, doc_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        metadata = _decode_variant_metadata(metadata)
        item = dict(metadata)
        item.setdefault("family_id", metadata.get("family_id") or str(doc_id))
        item.setdefault("product_id", metadata.get("product_id") or str(doc_id))
        if index < len(documents) and documents[index]:
            item["snippet"] = str(documents[index])
        if index < len(distances) and isinstance(distances[index], (int, float)):
            item["score"] = 1.0 - float(distances[index])
        items.append(item)
    return items


__all__ = [
    "CHANNEL_NAMES",
    "LocalBGEEmbedder",
    "ProductFamilyRetriever",
    "ProductFamilySemanticIndex",
    "ProductFamilySearchResult",
    "RRF_K",
    "SemanticIndexAudit",
    "SemanticSearchResult",
    "family_documents_from_repository",
]
