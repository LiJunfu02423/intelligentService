from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, SecretStr, field_validator


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "deepseek.json"


class Settings(BaseModel):
    llm_backend: str = "fake"
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_judge_base_url: str = ""
    llm_judge_api_key: SecretStr = SecretStr("")
    model_server: str = "fake-server"
    model_judge: str = "fake-judge"
    llm_timeout_s: float = 30.0
    llm_retry_attempts: int = 3
    llm_retry_delay_s: float = 1.0
    llm_circuit_failure_threshold: int = 3
    llm_circuit_cooldown_s: float = 30.0
    default_locale: str = "zh"
    commerce_backend: str = "jsonl"
    commerce_base_url: str = ""
    commerce_api_key: SecretStr = SecretStr("")
    commerce_timeout_s: float = 5.0
    commerce_mock_dir: str = str(Path(__file__).resolve().parents[1] / "knowledge_base" / "mock")
    commerce_allow_mock_fallback: bool = False
    catalog_backend: str = "jsonl"
    catalog_path: str = str(Path(__file__).resolve().parents[1] / "data" / "catalog" / "products.jsonl")
    memory_backend: str = "auto"
    rag_backend: str = "auto"
    rag_rewrite_enabled: bool = True
    rag_rerank_enabled: bool = True
    product_family_semantic_enabled: bool = True
    product_family_embedding_model: str = "BAAI/bge-m3"
    product_family_embedding_model_id: str = "BAAI/bge-m3"
    product_family_max_candidates: int = 20
    product_search_timeout_s: float = 30.0
    product_family_semantic_prewarm: bool = True
    skills_dir: str = str(Path(__file__).resolve().parents[1] / "skills")
    skills_max_prompt_chars: int = 5000
    redis_url: str = "redis://127.0.0.1:6379/0"
    chroma_host: str = ""
    chroma_port: int = 8000
    chroma_path: str = str(Path(__file__).resolve().parents[1] / ".chroma")
    long_term_memory_write_enabled: bool = False
    profile_write_enabled: bool = False
    working_memory_max_messages: int = 20
    memory_summary_threshold: int = 30
    episodic_top_k: int = 3
    monitor_db_path: str = str(Path(__file__).resolve().parents[1] / ".monitor" / "alerts.sqlite3")
    api_auth_mode: Literal["required", "disabled"] = "required"
    api_auth_tokens_json: SecretStr = SecretStr("")

    @field_validator("api_auth_tokens_json")
    @classmethod
    def _validate_api_auth_tokens_json(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        if not raw:
            return value
        try:
            registry = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("API_AUTH_TOKENS_JSON must be valid JSON") from exc
        if not isinstance(registry, dict):
            raise ValueError("API_AUTH_TOKENS_JSON must be a JSON object")
        for token, principal in registry.items():
            if not isinstance(token, str) or not token:
                raise ValueError("API_AUTH_TOKENS_JSON token keys must be non-empty strings")
            if not isinstance(principal, dict):
                raise ValueError("API_AUTH_TOKENS_JSON principals must be objects")
            subject = principal.get("subject")
            roles = principal.get("roles")
            if not isinstance(subject, str) or not subject:
                raise ValueError("API_AUTH_TOKENS_JSON principal subject must be a non-empty string")
            if not isinstance(roles, list) or not roles or not all(isinstance(role, str) and role for role in roles):
                raise ValueError("API_AUTH_TOKENS_JSON principal roles must be a non-empty string list")
        return value

    @property
    def api_auth_token_registry(self) -> dict[str, dict[str, object]]:
        raw = self.api_auth_tokens_json.get_secret_value()
        return json.loads(raw) if raw else {}

    @property
    def safe_backend_info(self) -> dict[str, str]:
        return {
            "backend_name": self.llm_backend,
            "base_url_host": self.llm_base_url.split("//")[-1].split("/")[0] if self.llm_base_url else "",
            "judge_base_url_host": self.llm_judge_base_url.split("//")[-1].split("/")[0]
            if self.llm_judge_base_url
            else "",
            "model": self.model_server,
            "judge_model": self.model_judge,
            "llm_retry_attempts": str(self.llm_retry_attempts),
            "llm_retry_delay_s": str(self.llm_retry_delay_s),
            "commerce_backend": self.commerce_backend,
            "commerce_base_url_host": self.commerce_base_url.split("//")[-1].split("/")[0]
            if self.commerce_base_url
            else "",
            "commerce_allow_mock_fallback": str(self.commerce_allow_mock_fallback).lower(),
            "catalog_backend": self.catalog_backend,
            "catalog_path": self.catalog_path,
            "memory_backend": self.memory_backend,
            "rag_backend": self.rag_backend,
            "rag_rewrite_enabled": str(self.rag_rewrite_enabled).lower(),
            "rag_rerank_enabled": str(self.rag_rerank_enabled).lower(),
            "product_family_semantic_enabled": str(self.product_family_semantic_enabled).lower(),
            "product_family_embedding_model": self.product_family_embedding_model,
            "product_family_embedding_model_id": self.product_family_embedding_model_id,
            "product_search_timeout_s": str(self.product_search_timeout_s),
            "product_family_semantic_prewarm": str(self.product_family_semantic_prewarm).lower(),
            "skills_dir": self.skills_dir,
            "chroma_host": self.chroma_host,
            "long_term_memory_write_enabled": str(self.long_term_memory_write_enabled).lower(),
        }


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_settings(config_path: str | Path | None = None, backend: str | None = None) -> Settings:
    raw = _read_json(Path(config_path) if config_path else DEFAULT_CONFIG_PATH)
    selected_backend = backend or os.getenv("LLM_BACKEND") or "fake"
    server_base_url = os.getenv("LLM_BASE_URL") or raw.get("base_url", "")
    server_api_key = os.getenv("LLM_API_KEY") or raw.get("api-key", "")
    judge_base_url = os.getenv("LLM_JUDGE_BASE_URL") or raw.get("judge-base-url") or server_base_url
    judge_api_key = os.getenv("LLM_JUDGE_API_KEY") or raw.get("judge-api-key") or server_api_key

    settings = Settings(
        llm_backend=selected_backend,
        llm_base_url=server_base_url,
        llm_api_key=SecretStr(server_api_key),
        llm_judge_base_url=judge_base_url,
        llm_judge_api_key=SecretStr(judge_api_key),
        model_server=(
            os.getenv("LLM_MODEL")
            or raw.get("model-server")
            or raw.get("model")
            or raw.get("model-judge")
            or "fake-server"
        ),
        model_judge=os.getenv("LLM_JUDGE_MODEL") or raw.get("model-judge") or raw.get("model") or "fake-judge",
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S") or raw.get("llm-timeout-s", 30.0)),
        llm_retry_attempts=int(os.getenv("LLM_RETRY_ATTEMPTS") or raw.get("llm-retry-attempts", 3)),
        llm_retry_delay_s=float(os.getenv("LLM_RETRY_DELAY_S") or raw.get("llm-retry-delay-s", 1.0)),
        llm_circuit_failure_threshold=int(
            os.getenv("LLM_CIRCUIT_FAILURE_THRESHOLD") or raw.get("llm-circuit-failure-threshold", 3)
        ),
        llm_circuit_cooldown_s=float(
            os.getenv("LLM_CIRCUIT_COOLDOWN_S") or raw.get("llm-circuit-cooldown-s", 30.0)
        ),
        default_locale=os.getenv("DEFAULT_LOCALE") or "zh",
        commerce_backend=os.getenv("COMMERCE_BACKEND") or raw.get("commerce-backend", "jsonl"),
        commerce_base_url=os.getenv("COMMERCE_BASE_URL") or raw.get("commerce-base-url", ""),
        commerce_api_key=SecretStr(os.getenv("COMMERCE_API_KEY") or raw.get("commerce-api-key", "")),
        commerce_timeout_s=float(os.getenv("COMMERCE_TIMEOUT_S") or raw.get("commerce-timeout-s", 5.0)),
        commerce_mock_dir=os.getenv("COMMERCE_MOCK_DIR")
        or raw.get("commerce-mock-dir", str(Path(__file__).resolve().parents[1] / "knowledge_base" / "mock")),
        commerce_allow_mock_fallback=_env_bool(os.getenv("COMMERCE_ALLOW_MOCK_FALLBACK"), False),
        catalog_backend=os.getenv("CATALOG_BACKEND") or raw.get("catalog-backend", "jsonl"),
        catalog_path=os.getenv("CATALOG_PATH")
        or raw.get("catalog-path", str(Path(__file__).resolve().parents[1] / "data" / "catalog" / "products.jsonl")),
        memory_backend=os.getenv("MEMORY_BACKEND") or raw.get("memory-backend", "auto"),
        rag_backend=os.getenv("RAG_BACKEND") or raw.get("rag-backend", "auto"),
        rag_rewrite_enabled=_env_bool(os.getenv("RAG_REWRITE_ENABLED"), raw.get("rag-rewrite-enabled", True)),
        rag_rerank_enabled=_env_bool(os.getenv("RAG_RERANK_ENABLED"), raw.get("rag-rerank-enabled", True)),
        product_family_semantic_enabled=_env_bool(
            os.getenv("PRODUCT_FAMILY_SEMANTIC_ENABLED"), raw.get("product-family-semantic-enabled", True)
        ),
        product_family_embedding_model=(
            os.getenv("PRODUCT_FAMILY_EMBEDDING_MODEL")
            or raw.get("product-family-embedding-model", "BAAI/bge-m3")
        ),
        product_family_embedding_model_id=(
            os.getenv("PRODUCT_FAMILY_EMBEDDING_MODEL_ID")
            or raw.get("product-family-embedding-model-id", "BAAI/bge-m3")
        ),
        product_family_max_candidates=int(
            os.getenv("PRODUCT_FAMILY_MAX_CANDIDATES") or raw.get("product-family-max-candidates", 20)
        ),
        product_search_timeout_s=float(
            os.getenv("PRODUCT_SEARCH_TIMEOUT_S") or raw.get("product-search-timeout-s", 30.0)
        ),
        product_family_semantic_prewarm=_env_bool(
            os.getenv("PRODUCT_FAMILY_SEMANTIC_PREWARM"), raw.get("product-family-semantic-prewarm", True)
        ),
        skills_dir=os.getenv("SKILLS_DIR") or raw.get("skills-dir", str(Path(__file__).resolve().parents[1] / "skills")),
        skills_max_prompt_chars=int(os.getenv("SKILLS_MAX_PROMPT_CHARS") or raw.get("skills-max-prompt-chars", 5000)),
        redis_url=os.getenv("REDIS_URL") or raw.get("redis-url", "redis://127.0.0.1:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST") or raw.get("chroma-host", ""),
        chroma_port=int(os.getenv("CHROMA_PORT") or raw.get("chroma-port", 8000)),
        chroma_path=os.getenv("CHROMA_PATH")
        or raw.get("chroma-path", str(Path(__file__).resolve().parents[1] / ".chroma")),
        long_term_memory_write_enabled=_env_bool(
            os.getenv("LONG_TERM_MEMORY_WRITE_ENABLED"), raw.get("long-term-memory-write-enabled", False)
        ),
        profile_write_enabled=_env_bool(
            os.getenv("PROFILE_WRITE_ENABLED"), raw.get("profile-write-enabled", False)
        ),
        working_memory_max_messages=int(
            os.getenv("WORKING_MEMORY_MAX_MESSAGES") or raw.get("working-memory-max-messages", 20)
        ),
        memory_summary_threshold=int(
            os.getenv("MEMORY_SUMMARY_THRESHOLD") or raw.get("memory-summary-threshold", 30)
        ),
        episodic_top_k=int(os.getenv("EPISODIC_TOP_K") or raw.get("episodic-top-k", 3)),
        monitor_db_path=os.getenv("MONITOR_DB_PATH")
        or raw.get("monitor-db-path", str(Path(__file__).resolve().parents[1] / ".monitor" / "alerts.sqlite3")),
        api_auth_mode=os.getenv("API_AUTH_MODE") or raw.get("api-auth-mode", "required"),
        api_auth_tokens_json=SecretStr(os.getenv("API_AUTH_TOKENS_JSON") or ""),
    )

    if settings.llm_backend == "official" and not settings.llm_api_key.get_secret_value():
        raise ValueError("official backend requires api key")
    if settings.llm_retry_attempts < 1:
        raise ValueError("LLM_RETRY_ATTEMPTS must be >= 1")
    if settings.llm_retry_delay_s < 0:
        raise ValueError("LLM_RETRY_DELAY_S must be >= 0")
    if settings.default_locale not in {"zh", "en"}:
        raise ValueError("DEFAULT_LOCALE must be zh or en")
    if settings.commerce_backend not in {"jsonl", "http"}:
        raise ValueError("COMMERCE_BACKEND must be jsonl or http")
    if settings.catalog_backend not in {"jsonl", "disabled"}:
        raise ValueError("CATALOG_BACKEND must be jsonl or disabled")
    if settings.memory_backend not in {"auto", "inmemory", "redis"}:
        raise ValueError("MEMORY_BACKEND must be auto, inmemory or redis")
    if settings.rag_backend not in {"auto", "jsonl", "chroma"}:
        raise ValueError("RAG_BACKEND must be auto, jsonl or chroma")
    if settings.product_search_timeout_s <= 0:
        raise ValueError("PRODUCT_SEARCH_TIMEOUT_S must be > 0")
    return settings


def _env_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "on"}
