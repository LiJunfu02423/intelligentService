from pathlib import Path


def test_env_example_documents_required_runtime_settings_without_real_secrets():
    content = Path(".env.example").read_text(encoding="utf-8")

    for key in [
        "LLM_BACKEND",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_JUDGE_MODEL",
        "LLM_TIMEOUT_S",
        "COMMERCE_BACKEND",
        "COMMERCE_BASE_URL",
        "COMMERCE_API_KEY",
        "DEFAULT_LOCALE",
        "API_AUTH_MODE",
        "API_AUTH_TOKENS_JSON",
    ]:
        assert key in content
    assert "sk-" not in content
    assert "commerce-secret" not in content


def test_smoke_check_can_validate_in_process_app_contract():
    from scripts.smoke_check import run_inprocess_smoke

    result = run_inprocess_smoke()

    assert result["health"]["status"] == "ok"
    assert result["chat"]["route"] == "product_recommendation"
    assert result["monitor"]["service_status"] == "ok"
    assert "chat_requests_total" in result["metrics"]
