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


def test_native_memory_paths_and_agent_ids(tmp_path) -> None:
    config = EvalConfig(project_root=tmp_path)

    assert config.native_ground_truth_path == tmp_path / "ground_truth" / "native_memory_ground_truth.json"
    assert config.native_transcripts_dir == tmp_path / "transcripts" / "native-memory"
    assert config.native_results_path == tmp_path / "native_run_results.json"
    assert config.native_report_path == tmp_path / "native_report.md"
    assert config.native_workspaces_dir == tmp_path / "openclaw-native-workspaces"
    assert config.native_eval_agent("deepseek/deepseek-v4-flash") == "eval-watchdog-native-deepseek-deepseek-v4-flash"
    assert config.native_eval_agent("deepseek/custom_model") == "eval-watchdog-native-deepseek-custom-model"
    assert config.native_workspace("deepseek/custom_model") == (
        tmp_path / "openclaw-native-workspaces" / "eval-watchdog-native-deepseek-custom-model"
    )
