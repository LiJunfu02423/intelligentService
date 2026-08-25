from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from core.llm_client import LLMClientError, LLMServiceUnavailable


class WorkingMemory(Protocol):
    def append(self, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        ...

    def recent(self, session_id: str) -> list[dict[str, Any]]:
        ...


class EpisodicStore(Protocol):
    def search(self, user_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
        ...

    def add_episode(self, user_id: str, session_id: str, messages: list[dict[str, Any]], summary: str) -> None:
        ...


class ProfileStore(Protocol):
    def search(self, user_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
        ...

    def upsert_profile(self, user_id: str, profile: dict[str, Any]) -> None:
        ...


@dataclass(frozen=True)
class MemoryEvidence:
    id: str
    type: str
    content: str
    usable_for: list[str] = field(default_factory=list)
    visibility: str = "safe_to_echo"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "content": self.content,
            "usable_for": list(self.usable_for),
            "visibility": self.visibility,
        }


@dataclass
class MemoryContext:
    recent_messages: list[dict[str, Any]] = field(default_factory=list)
    relevant_history: list[dict[str, Any]] = field(default_factory=list)
    user_profile: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def to_evidence(self, route: str | None = None) -> list[MemoryEvidence]:
        items: list[MemoryEvidence] = []
        usable_for = [route] if route else []
        if self.summary.strip():
            items.append(
                MemoryEvidence(
                    id="summary:0",
                    type="summary",
                    content=self.summary.strip(),
                    usable_for=usable_for,
                    visibility=_memory_visibility({"content": self.summary}, default="safe_to_echo"),
                )
            )
        for idx, item in enumerate(self.recent_messages):
            content = _memory_content(item)
            if not content:
                continue
            items.append(
                MemoryEvidence(
                    id=f"recent:{idx}",
                    type="recent_message",
                    content=content,
                    usable_for=_memory_usable_for(item, route),
                    visibility=_memory_visibility(item, default="safe_to_echo"),
                )
            )
        for idx, item in enumerate(self.user_profile):
            content = _memory_content(item)
            if not content:
                continue
            items.append(
                MemoryEvidence(
                    id=f"profile:{idx}",
                    type="profile_fact",
                    content=content,
                    usable_for=_memory_usable_for(item, route),
                    visibility=_memory_visibility(item, default="safe_to_echo"),
                )
            )
        for idx, item in enumerate(self.relevant_history):
            content = _memory_content(item)
            if not content:
                continue
            items.append(
                MemoryEvidence(
                    id=f"history:{idx}",
                    type="relevant_history",
                    content=content,
                    usable_for=_memory_usable_for(item, route),
                    visibility=_memory_visibility(item, default="safe_to_echo"),
                )
            )
        return items

    def to_prompt_text(self) -> str:
        sections: list[str] = []
        if self.summary:
            sections.append(f"历史摘要：{self.summary}")
        if self.user_profile:
            profile = "；".join(str(item.get("content", item)) for item in self.user_profile[:3])
            sections.append(f"用户画像：{profile}")
        if self.relevant_history:
            history = "；".join(str(item.get("content", item)) for item in self.relevant_history[:3])
            sections.append(f"相关历史：{history}")
        if self.recent_messages:
            recent = "；".join(f"{item.get('role')}: {item.get('content')}" for item in self.recent_messages[-5:])
            sections.append(f"近期对话：{recent}")
        return "\n".join(sections)

    def stats(self, profile_write_enabled: bool, long_term_memory_write_enabled: bool = False) -> dict[str, Any]:
        return {
            "recent_messages_count": len(self.recent_messages),
            "relevant_history_count": len(self.relevant_history),
            "user_profile_count": len(self.user_profile),
            "has_summary": bool(self.summary),
            "long_term_memory_write_enabled": long_term_memory_write_enabled,
            "profile_write_enabled": profile_write_enabled,
        }


class InMemoryWorkingMemory:
    def __init__(self, max_messages: int = 20):
        self.max_messages = max_messages
        self._messages: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def append(self, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        messages = self._messages[session_id]
        item = {"role": role, "content": content}
        if metadata:
            item["metadata"] = metadata
        messages.append(item)
        if len(messages) > self.max_messages:
            del messages[: len(messages) - self.max_messages]

    def recent(self, session_id: str) -> list[dict[str, Any]]:
        return list(self._messages.get(session_id, []))


class RedisWorkingMemory:
    def __init__(self, redis_url: str, max_messages: int = 20, ttl_s: int = 86400):
        import redis

        self.client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=0.2,
            socket_timeout=0.2,
        )
        self.client.ping()
        self.max_messages = max_messages
        self.ttl_s = ttl_s

    def append(self, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        import json

        key = f"memory:working:{session_id}"
        item = {"role": role, "content": content}
        if metadata:
            item["metadata"] = metadata
        self.client.rpush(key, json.dumps(item, ensure_ascii=False))
        self.client.ltrim(key, -self.max_messages, -1)
        self.client.expire(key, self.ttl_s)

    def recent(self, session_id: str) -> list[dict[str, Any]]:
        import json

        raw = self.client.lrange(f"memory:working:{session_id}", 0, -1)
        return [json.loads(item) for item in raw]


class NullVectorStore:
    def search(self, user_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
        return []

    def add_episode(self, user_id: str, session_id: str, messages: list[dict[str, Any]], summary: str) -> None:
        return None

    def upsert_profile(self, user_id: str, profile: dict[str, Any]) -> None:
        return None


class ChromaVectorStore:
    def __init__(
        self,
        collection_name: str,
        chroma_path: str,
        chroma_host: str = "",
        chroma_port: int = 8000,
        write_enabled: bool = True,
    ):
        import chromadb

        if chroma_host:
            client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
            client.heartbeat()
        else:
            client = chromadb.PersistentClient(path=chroma_path)
        self.collection = (
            client.get_or_create_collection(collection_name) if write_enabled else client.get_collection(collection_name)
        )
        self.collection_name = collection_name
        self.write_enabled = write_enabled

    def search(self, user_id: str, query: str, limit: int = 3) -> list[dict[str, Any]]:
        if not query:
            return []
        if _collection_count(self.collection) == 0:
            return []
        result = self.collection.query(query_texts=[query], n_results=limit, where={"user_id": user_id})
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0] if result.get("distances") else []
        items = []
        for idx, doc in enumerate(docs):
            meta = metas[idx] if idx < len(metas) else {}
            distance = distances[idx] if idx < len(distances) else None
            items.append({"content": doc, "metadata": meta, "score": _distance_to_score(distance)})
        return items

    def add_episode(self, user_id: str, session_id: str, messages: list[dict[str, Any]], summary: str) -> None:
        if not self.write_enabled:
            return
        doc_id = f"{user_id}:{session_id}:{len(messages)}"
        self.collection.upsert(
            ids=[doc_id],
            documents=[summary],
            metadatas=[{"user_id": user_id, "session_id": session_id, "type": "episode"}],
        )

    def upsert_profile(self, user_id: str, profile: dict[str, Any]) -> None:
        if not self.write_enabled:
            return
        key = str(profile.get("key", "profile"))
        content = str(profile.get("content", profile))
        self.collection.upsert(
            ids=[f"{user_id}:{key}"],
            documents=[content],
            metadatas=[{"user_id": user_id, "type": profile.get("type", "profile"), "key": key}],
        )


class MemoryManager:
    def __init__(
        self,
        working_memory: WorkingMemory | None = None,
        profile_store: ProfileStore | None = None,
        episodic_store: EpisodicStore | None = None,
        max_messages: int = 20,
        summary_threshold: int = 30,
        episodic_top_k: int = 3,
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
        profile_extractor: Callable[[list[dict[str, Any]]], dict[str, Any] | list[dict[str, Any]]] | None = None,
        long_term_memory_write_enabled: bool = False,
        profile_write_enabled: bool = False,
    ):
        self.working_memory = working_memory or InMemoryWorkingMemory(max_messages=max_messages)
        self.profile_store = profile_store or NullVectorStore()
        self.episodic_store = episodic_store or NullVectorStore()
        self.summary_threshold = summary_threshold
        self.episodic_top_k = episodic_top_k
        self.summarizer = summarizer
        self.profile_extractor = profile_extractor
        self.long_term_memory_write_enabled = long_term_memory_write_enabled
        self.profile_write_enabled = profile_write_enabled
        self._summaries: dict[str, str] = {}
        self._compressed_counts: dict[str, int] = defaultdict(int)

    @classmethod
    def from_settings(
        cls,
        settings,
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
        profile_extractor: Callable[[list[dict[str, Any]]], dict[str, Any] | list[dict[str, Any]]] | None = None,
    ) -> "MemoryManager":
        working = _make_working_memory(settings)
        episodic_store, profile_store = _make_chroma_memory_stores(settings)
        return cls(
            working_memory=working,
            episodic_store=episodic_store,
            profile_store=profile_store,
            max_messages=settings.working_memory_max_messages,
            summary_threshold=settings.memory_summary_threshold,
            episodic_top_k=settings.episodic_top_k,
            summarizer=summarizer,
            profile_extractor=profile_extractor,
            long_term_memory_write_enabled=settings.long_term_memory_write_enabled,
            profile_write_enabled=settings.profile_write_enabled,
        )

    def add_message(
        self, user_id: str, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None
    ) -> None:
        self.working_memory.append(session_id, role, content, metadata)
        self._maybe_compress(user_id, session_id)

    def get_context(self, user_id: str, session_id: str, query: str = "") -> MemoryContext:
        recent = self.working_memory.recent(session_id)
        return MemoryContext(
            recent_messages=recent,
            relevant_history=_safe_search(self.episodic_store, user_id, query, self.episodic_top_k),
            user_profile=_safe_search(self.profile_store, user_id, query, self.episodic_top_k),
            summary=self._summaries.get(session_id, ""),
        )

    def update_profile(self, user_id: str, profile: dict[str, Any] | list[dict[str, Any]]) -> bool:
        if not self.long_term_memory_write_enabled or not self.profile_write_enabled:
            return False
        try:
            if isinstance(profile, list):
                profile = {"key": "conversation_preference", "content": "；".join(item.get("content", "") for item in profile)}
            self.profile_store.upsert_profile(user_id, profile)
            return True
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        except Exception:
            return False

    def extract_and_update_profile(self, user_id: str, messages: list[dict[str, Any]] | None = None) -> bool:
        if not self.long_term_memory_write_enabled or not self.profile_write_enabled or not self.profile_extractor:
            return False
        try:
            profile = self.profile_extractor(messages or [])
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        except Exception:
            return False
        return self.update_profile(user_id, profile)

    def _maybe_compress(self, user_id: str, session_id: str) -> None:
        if not self.long_term_memory_write_enabled:
            return
        messages = self.working_memory.recent(session_id)
        if len(messages) < self.summary_threshold or self._compressed_counts[session_id] >= len(messages):
            return
        if not self.summarizer:
            return
        try:
            summary = self.summarizer(messages)
            if not summary:
                return
            self._summaries[session_id] = summary
            self.episodic_store.add_episode(user_id, session_id, messages, summary)
            self._compressed_counts[session_id] = len(messages)
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        except Exception:
            return


def _make_working_memory(settings) -> WorkingMemory:
    if settings.memory_backend in {"auto", "redis"}:
        try:
            return RedisWorkingMemory(settings.redis_url, max_messages=settings.working_memory_max_messages)
        except Exception:
            if settings.memory_backend == "redis":
                raise
    return InMemoryWorkingMemory(max_messages=settings.working_memory_max_messages)


def _make_chroma_memory_stores(settings) -> tuple[EpisodicStore, ProfileStore]:
    write_enabled = settings.long_term_memory_write_enabled
    try:
        episodic: EpisodicStore = ChromaVectorStore(
            "episodic",
            settings.chroma_path,
            settings.chroma_host,
            settings.chroma_port,
            write_enabled=write_enabled,
        )
    except Exception:
        episodic = NullVectorStore()
    try:
        profile: ProfileStore = ChromaVectorStore(
            "user_profile",
            settings.chroma_path,
            settings.chroma_host,
            settings.chroma_port,
            write_enabled=write_enabled,
        )
    except Exception:
        profile = NullVectorStore()
    return episodic, profile


def _safe_search(store, user_id: str, query: str, limit: int) -> list[dict[str, Any]]:
    try:
        return store.search(user_id, query, limit=limit)
    except Exception:
        return []


def _collection_count(collection) -> int | None:
    try:
        return int(collection.count())
    except Exception:
        return None


def _distance_to_score(distance: float | None) -> float:
    if distance is None:
        return 0.0
    return max(0.0, round(1.0 - float(distance), 4))


def _memory_content(item: dict[str, Any]) -> str:
    content = item.get("content", item) if isinstance(item, dict) else item
    return str(content).strip()


def _memory_usable_for(item: dict[str, Any], route: str | None) -> list[str]:
    raw = item.get("usable_for") if isinstance(item, dict) else None
    if isinstance(raw, list):
        return [str(value) for value in raw if value]
    return [route] if route else []


def _memory_visibility(item: dict[str, Any], default: str = "safe_to_echo") -> str:
    raw_visibility = item.get("visibility") if isinstance(item, dict) else None
    if raw_visibility is None and isinstance(item, dict) and isinstance(item.get("metadata"), dict):
        raw_visibility = item["metadata"].get("visibility")
    visibility = raw_visibility if raw_visibility in {"safe_to_echo", "internal_only"} else default
    content = _memory_content(item)
    if visibility == "internal_only" or _looks_internal_or_sensitive(content):
        return "internal_only"
    return "safe_to_echo"


def _looks_internal_or_sensitive(content: str) -> bool:
    if not content:
        return False
    if any(token in content for token in ["内部画像", "画像：", "系统推断", "隐私", "身份证", "手机号", "支付密码"]):
        return True
    if re.search(r"1[3-9]\d{9}", content):
        return True
    if re.search(r"T\d{8,}", content, flags=re.I) and any(token in content for token in ["别人", "他人", "隐私"]):
        return True
    return False
