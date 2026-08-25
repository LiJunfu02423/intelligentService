from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from agent.workflow.route_plan import VALID_ROUTES


TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_ROOT = PROJECT_ROOT / "evaluation"
CURATED_EXEMPLAR_COLLECTION = "router_exemplars_curated_v1"
CURATED_EXEMPLAR_PATH = PROJECT_ROOT / "data" / "router_exemplars" / "curated_v1.jsonl"


def assert_runtime_exemplar_paths_are_isolated(seed_paths: Sequence[str | Path] | None = None) -> None:
    """Reject benchmark assets from the runtime embedding signal."""
    paths = tuple(Path(path) for path in (seed_paths or (CURATED_EXEMPLAR_PATH,)))
    evaluation_root = EVALUATION_ROOT.resolve()
    unsafe_paths = []
    for path in paths:
        try:
            path.resolve().relative_to(evaluation_root)
        except ValueError:
            continue
        unsafe_paths.append(path)
    if unsafe_paths:
        unsafe = ", ".join(str(path) for path in unsafe_paths)
        raise ValueError(f"runtime route exemplars must not load evaluation assets: {unsafe}")


@dataclass(frozen=True)
class RouteExemplar:
    case_id: str
    route: str
    message: str
    required_slots: dict[str, Any]
    handoff_required: bool = False
    scenario: str | None = None
    agent: str | None = None

    def to_text(self) -> str:
        payload = {
            "case_id": self.case_id,
            "route": self.route,
            "message": self.message,
            "required_slots": self.required_slots,
            "handoff_required": self.handoff_required,
            "scenario": self.scenario,
            "agent": self.agent,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


class RouteEmbeddingEncoder:
    def __init__(self, dimensions: int = 64):
        self.dimensions = dimensions

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in self._tokens(text):
            idx = self._bucket(token)
            vector[idx] += 1.0
        return self._normalize(vector)

    def similarity(self, left: str, right: str) -> float:
        return _cosine_similarity(self.encode(left), self.encode(right))

    def _tokens(self, text: str) -> Iterable[str]:
        for token in TOKEN_RE.findall(text.lower()):
            token = token.strip()
            if not token:
                continue
            if len(token) <= 2:
                yield token
                continue
            yield token
            for idx in range(len(token) - 1):
                yield token[idx : idx + 2]

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dimensions

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if not norm:
            return vector
        return [value / norm for value in vector]


class RouteExemplarIndex:
    def __init__(
        self,
        chroma_path: str | Path | None = None,
        chroma_host: str = "",
        chroma_port: int = 8000,
        collection_name: str = CURATED_EXEMPLAR_COLLECTION,
        seed_enabled: bool = False,
        read_only: bool = True,
        seed_paths: Sequence[str | Path] | None = None,
    ):
        self.encoder = RouteEmbeddingEncoder()
        self.read_only = read_only
        self.collection_name = collection_name
        self.seed_paths = tuple(Path(path) for path in (seed_paths or self._default_seed_paths()))
        assert_runtime_exemplar_paths_are_isolated(self.seed_paths)
        self.exemplars = self._load_seed_exemplars(self.seed_paths)
        self.collection = None

        client = self._make_client(chroma_path=chroma_path, chroma_host=chroma_host, chroma_port=chroma_port)
        if client is not None:
            self.collection = self._open_collection(client)
            if seed_enabled and not read_only and self._collection_count() == 0 and self.exemplars:
                self._seed_collection(self.exemplars)

    @classmethod
    def default(cls, seed_enabled: bool = False) -> "RouteExemplarIndex":
        return cls(chroma_path=PROJECT_ROOT / ".chroma", seed_enabled=seed_enabled, read_only=True)

    def _open_collection(self, client):
        if self.read_only:
            try:
                return client.get_collection(self.collection_name)
            except Exception:
                return None
        return client.get_or_create_collection(
            self.collection_name,
            metadata={"hnsw:space": "cosine", "dataset": "router_curated_v1"},
        )

    def count(self) -> int:
        if self.collection is not None:
            count = self._collection_count()
            if count is not None:
                return count
        return len(self.exemplars)

    def search(self, message: str, limit: int = 3) -> list[dict[str, Any]]:
        if not message.strip():
            return []
        if self.collection is not None:
            try:
                count = self._collection_count()
                if count:
                    return self._search_collection(message, limit=limit)
            except Exception:
                pass
        return self._search_memory(message, limit=limit)

    def _search_collection(self, message: str, limit: int) -> list[dict[str, Any]]:
        result = self.collection.query(query_embeddings=[self.encoder.encode(message)], n_results=limit)
        return self._normalize_query_result(result, source="chroma")

    def _search_memory(self, message: str, limit: int) -> list[dict[str, Any]]:
        scored = []
        for exemplar in self.exemplars:
            score = self.encoder.similarity(message, exemplar.to_text())
            scored.append((score, exemplar))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "case_id": exemplar.case_id,
                "route": exemplar.route,
                "score": round(float(score), 4),
                "content": exemplar.message,
                "required_slots": dict(exemplar.required_slots),
                "handoff_required": exemplar.handoff_required,
                "scenario": exemplar.scenario,
                "agent": exemplar.agent,
                "source": "memory",
            }
            for score, exemplar in scored[:limit]
        ]

    def _seed_collection(self, exemplars: Sequence[RouteExemplar]) -> None:
        ids = []
        documents = []
        metadatas = []
        embeddings = []
        for exemplar in exemplars:
            ids.append(exemplar.case_id)
            documents.append(exemplar.message)
            metadatas.append(
                {
                    "case_id": exemplar.case_id,
                    "route": exemplar.route,
                    "required_slots": json.dumps(exemplar.required_slots, ensure_ascii=False, sort_keys=True),
                    "handoff_required": exemplar.handoff_required,
                    "scenario": exemplar.scenario or "",
                    "agent": exemplar.agent or "",
                }
            )
            embeddings.append(self.encoder.encode(exemplar.to_text()))
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def _normalize_query_result(self, result: dict[str, Any], source: str) -> list[dict[str, Any]]:
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0] if result.get("distances") else []
        hits: list[dict[str, Any]] = []
        for idx, item_id in enumerate(ids):
            metadata = metadatas[idx] if idx < len(metadatas) else {}
            route = metadata.get("route")
            if route not in VALID_ROUTES:
                continue
            distance = distances[idx] if idx < len(distances) else None
            score = 1.0 if distance is None else max(0.0, min(1.0, round(1.0 - float(distance), 4)))
            hits.append(
                {
                    "case_id": str(item_id),
                    "route": route,
                    "score": score,
                    "content": documents[idx] if idx < len(documents) else "",
                    "required_slots": self._decode_required_slots(metadata.get("required_slots")),
                    "handoff_required": self._decode_bool(metadata.get("handoff_required")),
                    "scenario": metadata.get("scenario") or None,
                    "agent": metadata.get("agent") or None,
                    "source": source,
                }
            )
        return hits

    @staticmethod
    def _decode_required_slots(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if isinstance(value, str) and value.strip():
            try:
                payload = json.loads(value)
            except json.JSONDecodeError:
                return {}
            return payload if isinstance(payload, dict) else {}
        return {}

    @staticmethod
    def _decode_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes"}
        return bool(value)

    def _collection_count(self) -> int | None:
        if self.collection is None:
            return None
        try:
            return int(self.collection.count())
        except Exception:
            return None

    @staticmethod
    def _make_client(chroma_path: str | Path | None, chroma_host: str, chroma_port: int):
        try:
            import chromadb
        except Exception:
            return None

        if chroma_host:
            client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
            client.heartbeat()
            return client

        base = Path(chroma_path) if chroma_path else Path(__file__).resolve().parents[2] / ".chroma"
        base.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(base))

    @staticmethod
    def _default_seed_paths() -> list[Path]:
        return [CURATED_EXEMPLAR_PATH]

    @classmethod
    def _load_seed_exemplars(cls, paths: Sequence[Path]) -> list[RouteExemplar]:
        exemplars: list[RouteExemplar] = []
        for path in paths:
            if not path.exists():
                continue
            for record in cls._load_jsonl(path):
                exemplar = cls._record_to_exemplar(record)
                if exemplar:
                    exemplars.append(exemplar)
        return exemplars

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
        return records

    @staticmethod
    def _record_to_exemplar(record: dict[str, Any]) -> RouteExemplar | None:
        expected = record.get("expected")
        turns = record.get("turns")
        if not isinstance(expected, dict) or not isinstance(turns, list) or not turns:
            return None
        route = expected.get("route")
        if route not in VALID_ROUTES:
            return None
        last_turn = turns[-1] if isinstance(turns[-1], dict) else {}
        message = str(last_turn.get("content", "")).strip()
        if not message:
            return None
        case_id = str(record.get("case_id") or expected.get("case_id") or message[:32])
        required_slots = expected.get("required_slots") if isinstance(expected.get("required_slots"), dict) else {}
        return RouteExemplar(
            case_id=case_id,
            route=route,
            message=message,
            required_slots=dict(required_slots),
            handoff_required=bool(expected.get("handoff_required", False)),
            scenario=expected.get("scenario") if isinstance(expected.get("scenario"), str) else None,
            agent=expected.get("agent") if isinstance(expected.get("agent"), str) else None,
        )


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    numerator = sum(l * r for l, r in zip(left, right))
    left_norm = math.sqrt(sum(l * l for l in left))
    right_norm = math.sqrt(sum(r * r for r in right))
    if not left_norm or not right_norm:
        return 0.0
    return round(max(-1.0, min(1.0, numerator / (left_norm * right_norm))), 4)
