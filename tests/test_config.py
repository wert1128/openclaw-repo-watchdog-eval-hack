import pytest

from openclaw_watchdog_eval.config import EvalConfig, ConfigError


def test_rejects_inaccessible_western_models() -> None:
    with pytest.raises(ConfigError, match="not accessible from this China environment"):
        EvalConfig(model_a="openai/gpt-5.5")


def test_default_models_compare_flash_and_pro() -> None:
    config = EvalConfig()
    assert config.model_a == "deepseek/deepseek-v4-flash"
    assert config.model_b == "deepseek/deepseek-v4-pro"
    assert config.judge_model == "moonshot/kimi-k2.6"
    assert config.kimi_api_key_env == "KIMI_API_KEY"


def test_auth_headers_use_gateway_token_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENCLAW_GATEWAY_TOKEN", "token-value")
    assert EvalConfig().auth_headers == {"authorization": "Bearer token-value"}
