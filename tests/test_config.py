import json

import pytest

from core.config import Settings, load_settings


def test_loads_deepseek_json_and_keeps_judge_separate(tmp_path):
    cfg = tmp_path / "deepseek.json"
    cfg.write_text(
        json.dumps(
            {
                "base_url": "https://example.test",
                "api-key": "secret",
                "model-server": "deepseek-v4-flash",
                "model-judge": "deepseek-v4-pro",
            }
        ),
        encoding="utf-8",
    )

    settings = load_settings(config_path=cfg)

    assert settings.llm_base_url == "https://example.test"
    assert settings.llm_api_key.get_secret_value() == "secret"
    assert settings.model_server == "deepseek-v4-flash"
    assert settings.model_judge == "deepseek-v4-pro"
    assert settings.default_locale == "zh"


def test_single_model_official_config_reuses_judge_model_for_server(tmp_path):
    cfg = tmp_path / "server.json"
    cfg.write_text(
        json.dumps(
            {
                "base_url": "https://example.test",
                "api-key": "secret",
                "model-judge": "gpt-5.6-luna",
            }
        ),
        encoding="utf-8",
    )

    settings = load_settings(config_path=cfg, backend="official")

    assert settings.model_server == "gpt-5.6-luna"
    assert settings.model_judge == "gpt-5.6-luna"


def test_environment_overrides_deepseek_json(tmp_path, monkeypatch):
    cfg = tmp_path / "deepseek.json"
    cfg.write_text(
        json.dumps(
            {
                "base_url": "https://file.test",
                "api-key": "file-secret",
                "model-server": "file-server",
                "model-judge": "file-judge",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_BASE_URL", "https://env.test")
    monkeypatch.setenv("LLM_API_KEY", "env-secret")
    monkeypatch.setenv("LLM_MODEL", "env-server")
    monkeypatch.setenv("LLM_JUDGE_MODEL", "env-judge")

    settings = load_settings(config_path=cfg)

    assert settings.llm_base_url == "https://env.test"
    assert settings.llm_api_key.get_secret_value() == "env-secret"
    assert settings.model_server == "env-server"
    assert settings.model_judge == "env-judge"


def test_environment_supports_separate_judge_endpoint_and_key(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://server.test")
    monkeypatch.setenv("LLM_API_KEY", "server-secret")
    monkeypatch.setenv("LLM_JUDGE_BASE_URL", "https://judge.test")
    monkeypatch.setenv("LLM_JUDGE_API_KEY", "judge-secret")

    settings = load_settings()

    assert settings.llm_base_url == "https://server.test"
    assert settings.llm_api_key.get_secret_value() == "server-secret"
    assert settings.llm_judge_base_url == "https://judge.test"
    assert settings.llm_judge_api_key.get_secret_value() == "judge-secret"


def test_commerce_repository_settings_support_env_override(monkeypatch):
    monkeypatch.setenv("COMMERCE_BACKEND", "http")
    monkeypatch.setenv("COMMERCE_BASE_URL", "https://commerce.example.test")
    monkeypatch.setenv("COMMERCE_API_KEY", "commerce-secret")
    monkeypatch.setenv("COMMERCE_TIMEOUT_S", "3.5")

    settings = load_settings()

    assert settings.commerce_backend == "http"
    assert settings.commerce_base_url == "https://commerce.example.test"
    assert settings.commerce_api_key.get_secret_value() == "commerce-secret"
    assert settings.commerce_timeout_s == 3.5
    assert settings.commerce_allow_mock_fallback is False
    assert "commerce-secret" not in str(settings.safe_backend_info)


def test_commerce_mock_fallback_requires_explicit_environment_opt_in(monkeypatch):
    monkeypatch.setenv("COMMERCE_ALLOW_MOCK_FALLBACK", "true")

    settings = load_settings()

    assert settings.commerce_allow_mock_fallback is True
    assert settings.safe_backend_info["commerce_allow_mock_fallback"] == "true"


def test_llm_timeout_and_circuit_settings_support_env_override(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_S", "4.5")
    monkeypatch.setenv("LLM_CIRCUIT_FAILURE_THRESHOLD", "1")
    monkeypatch.setenv("LLM_CIRCUIT_COOLDOWN_S", "12")
    monkeypatch.setenv("LLM_RETRY_ATTEMPTS", "4")
    monkeypatch.setenv("LLM_RETRY_DELAY_S", "0.25")

    settings = load_settings()

    assert settings.llm_timeout_s == 4.5
    assert settings.llm_circuit_failure_threshold == 1
    assert settings.llm_circuit_cooldown_s == 12
    assert settings.llm_retry_attempts == 4
    assert settings.llm_retry_delay_s == 0.25


def test_memory_and_rag_settings_default_to_safe_read_only(monkeypatch):
    monkeypatch.delenv("LONG_TERM_MEMORY_WRITE_ENABLED", raising=False)
    monkeypatch.delenv("PROFILE_WRITE_ENABLED", raising=False)
    monkeypatch.delenv("MEMORY_BACKEND", raising=False)
    monkeypatch.delenv("RAG_BACKEND", raising=False)
    monkeypatch.delenv("RAG_REWRITE_ENABLED", raising=False)
    monkeypatch.delenv("RAG_RERANK_ENABLED", raising=False)

    settings = load_settings()

    assert settings.memory_backend == "auto"
    assert settings.rag_backend == "auto"
    assert settings.rag_rewrite_enabled is True
    assert settings.rag_rerank_enabled is True
    assert settings.long_term_memory_write_enabled is False
    assert settings.profile_write_enabled is False
    assert settings.redis_url == "redis://127.0.0.1:6379/0"
    assert settings.chroma_host == ""
    assert settings.chroma_port == 8000
    assert settings.working_memory_max_messages >= 5
    assert settings.memory_summary_threshold >= settings.working_memory_max_messages


def test_default_llm_circuit_threshold_tolerates_transient_official_failures(monkeypatch):
    monkeypatch.delenv("LLM_CIRCUIT_FAILURE_THRESHOLD", raising=False)

    settings = load_settings()

    assert settings.llm_circuit_failure_threshold >= 3


def test_default_llm_timeout_allows_slow_official_backend_during_api_phase(monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT_S", raising=False)

    settings = load_settings()

    assert settings.llm_timeout_s == 30.0


def test_memory_and_rag_settings_support_env_override(monkeypatch):
    monkeypatch.setenv("MEMORY_BACKEND", "redis")
    monkeypatch.setenv("RAG_BACKEND", "chroma")
    monkeypatch.setenv("REDIS_URL", "redis://redis.example:6379/2")
    monkeypatch.setenv("CHROMA_HOST", "chroma.example")
    monkeypatch.setenv("CHROMA_PORT", "8123")
    monkeypatch.setenv("CHROMA_PATH", "/tmp/chroma-test")
    monkeypatch.setenv("LONG_TERM_MEMORY_WRITE_ENABLED", "true")
    monkeypatch.setenv("PROFILE_WRITE_ENABLED", "true")
    monkeypatch.setenv("RAG_REWRITE_ENABLED", "true")
    monkeypatch.setenv("RAG_RERANK_ENABLED", "true")
    monkeypatch.setenv("SKILLS_DIR", "/tmp/intelligentServer-skills")
    monkeypatch.setenv("SKILLS_MAX_PROMPT_CHARS", "1234")
    monkeypatch.setenv("WORKING_MEMORY_MAX_MESSAGES", "7")
    monkeypatch.setenv("MEMORY_SUMMARY_THRESHOLD", "9")
    monkeypatch.setenv("EPISODIC_TOP_K", "4")

    settings = load_settings()

    assert settings.memory_backend == "redis"
    assert settings.rag_backend == "chroma"
    assert settings.redis_url == "redis://redis.example:6379/2"
    assert settings.chroma_host == "chroma.example"
    assert settings.chroma_port == 8123
    assert settings.chroma_path == "/tmp/chroma-test"
    assert settings.long_term_memory_write_enabled is True
    assert settings.profile_write_enabled is True
    assert settings.rag_rewrite_enabled is True
    assert settings.rag_rerank_enabled is True
    assert settings.skills_dir == "/tmp/intelligentServer-skills"
    assert settings.skills_max_prompt_chars == 1234
    assert settings.working_memory_max_messages == 7
    assert settings.memory_summary_threshold == 9
    assert settings.episodic_top_k == 4


def test_product_family_embedding_load_path_and_index_identity_are_configured_separately(monkeypatch):
    monkeypatch.setenv("PRODUCT_FAMILY_EMBEDDING_MODEL", "/models/BAAI/bge-m3")
    monkeypatch.setenv("PRODUCT_FAMILY_EMBEDDING_MODEL_ID", "BAAI/bge-m3")

    settings = load_settings()

    assert settings.product_family_embedding_model == "/models/BAAI/bge-m3"
    assert settings.product_family_embedding_model_id == "BAAI/bge-m3"
    assert settings.safe_backend_info["product_family_embedding_model_id"] == "BAAI/bge-m3"


def test_local_product_retrieval_timeout_and_semantic_prewarm_are_configurable(monkeypatch):
    monkeypatch.setenv("PRODUCT_SEARCH_TIMEOUT_S", "30")
    monkeypatch.setenv("PRODUCT_FAMILY_SEMANTIC_PREWARM", "false")

    settings = load_settings()

    assert settings.product_search_timeout_s == 30.0
    assert settings.product_family_semantic_prewarm is False


def test_missing_api_key_rejects_official_backend(tmp_path):
    cfg = tmp_path / "deepseek.json"
    cfg.write_text(
        json.dumps(
            {
                "base_url": "https://example.test",
                "model-server": "deepseek-v4-flash",
                "model-judge": "deepseek-v4-pro",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="api key"):
        load_settings(config_path=cfg, backend="official")


def test_api_auth_settings_load_token_registry_without_exposing_token(monkeypatch):
    token_registry = '{"runtime-token": {"subject": "customer-1", "roles": ["chat"]}}'
    monkeypatch.setenv("API_AUTH_MODE", "required")
    monkeypatch.setenv("API_AUTH_TOKENS_JSON", token_registry)

    settings = load_settings()

    assert settings.api_auth_mode == "required"
    assert settings.api_auth_token_registry["runtime-token"]["subject"] == "customer-1"
    assert "runtime-token" not in str(settings.safe_backend_info)


def test_api_auth_settings_reject_malformed_or_incomplete_token_registry():
    with pytest.raises(ValueError, match="valid JSON"):
        Settings(api_auth_tokens_json="not-json")
    with pytest.raises(ValueError, match="roles"):
        Settings(api_auth_tokens_json='{"token": {"subject": "customer-1", "roles": []}}')


def test_api_auth_tokens_are_not_loaded_from_json_config_file(tmp_path, monkeypatch):
    cfg = tmp_path / "deepseek.json"
    cfg.write_text(
        json.dumps(
            {
                "api-auth-mode": "required",
                "api-auth-tokens-json": '{"file-token": {"subject": "customer-1", "roles": ["chat"]}}',
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("API_AUTH_TOKENS_JSON", raising=False)

    settings = load_settings(config_path=cfg)

    assert settings.api_auth_token_registry == {}
