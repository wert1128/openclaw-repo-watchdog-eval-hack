from __future__ import annotations

import json

import pytest

from openclaw_watchdog_eval.openclaw_setup import (
    OpenClawPreflightError,
    configured_model_ids,
    deepseek_catalog_model_ids,
    diagnose_chat_endpoint_status,
    watchdog_workspace_files,
)


def test_configured_model_ids_from_plain_output() -> None:
    output = """Model                                      Input      Ctx         Local Auth  Tags
deepseek/deepseek-v4-flash                 text       977k        no    yes   default,configured,alias:DeepSeek
openai/gpt-5.5                             text+image 266k        no    yes   configured,alias:GPT
"""
    assert configured_model_ids(output) == {"deepseek/deepseek-v4-flash", "openai/gpt-5.5"}


def test_deepseek_catalog_model_ids_from_json() -> None:
    output = json.dumps(
        {
            "models": [
                {"key": "deepseek/deepseek-v4-flash"},
                {"key": "deepseek/deepseek-v4-pro"},
            ]
        }
    )
    assert deepseek_catalog_model_ids(output) == {
        "deepseek/deepseek-v4-flash",
        "deepseek/deepseek-v4-pro",
    }


def test_chat_endpoint_404_has_actionable_message() -> None:
    with pytest.raises(OpenClawPreflightError, match="gateway.http.endpoints.chatCompletions.enabled"):
        diagnose_chat_endpoint_status(404, "Not Found")


def test_watchdog_workspace_files_include_fixture_instruction() -> None:
    files = watchdog_workspace_files("/tmp/fixture.json")
    assert "AGENTS.md" in files
    assert "/tmp/fixture.json" in files["AGENTS.md"]
    assert "Do not use OpenAI, Anthropic, or Gemini" in files["AGENTS.md"]


def test_missing_kimi_key_has_actionable_message(monkeypatch) -> None:
    from openclaw_watchdog_eval.config import EvalConfig
    from openclaw_watchdog_eval.openclaw_setup import require_kimi_key

    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    with pytest.raises(OpenClawPreflightError, match="KIMI_API_KEY"):
        require_kimi_key(EvalConfig())


def test_native_workspace_files_allow_live_github(tmp_path) -> None:
    from openclaw_watchdog_eval.openclaw_setup import native_watchdog_workspace_files

    files = native_watchdog_workspace_files("openclaw/openclaw")

    assert "AGENTS.md" in files
    assert "live GitHub" in files["AGENTS.md"]
    assert "Do not use OpenAI" in files["AGENTS.md"]
    assert "commit fixture" not in files["AGENTS.md"]


def test_native_agent_delete_command_is_forceful(monkeypatch) -> None:
    from openclaw_watchdog_eval.config import EvalConfig
    from openclaw_watchdog_eval.openclaw_setup import delete_native_agent

    calls = []

    def fake_run_openclaw(args, timeout_seconds=60.0):
        calls.append(args)

        class Result:
            returncode = 0
            stdout = "{}"
            stderr = ""

        return Result()

    monkeypatch.setattr("openclaw_watchdog_eval.openclaw_setup.run_openclaw", fake_run_openclaw)
    delete_native_agent(EvalConfig(), "deepseek/deepseek-v4-flash")

    assert calls == [["agents", "delete", "eval-watchdog-native-deepseek-deepseek-v4-flash", "--force", "--json"]]


def test_ensure_native_eval_agent_resets_existing_agent(monkeypatch, tmp_path) -> None:
    from openclaw_watchdog_eval.config import EvalConfig
    from openclaw_watchdog_eval.openclaw_setup import ensure_native_eval_agent

    config = EvalConfig(project_root=tmp_path)
    calls = []

    def fake_run_openclaw(args, timeout_seconds=60.0):
        calls.append(args)

        class Result:
            returncode = 0
            stdout = "{}"
            stderr = ""

        return Result()

    monkeypatch.setattr("openclaw_watchdog_eval.openclaw_setup.run_openclaw", fake_run_openclaw)

    ensure_native_eval_agent(config, "deepseek/deepseek-v4-flash")

    assert calls[0] == ["agents", "delete", "eval-watchdog-native-deepseek-deepseek-v4-flash", "--force", "--json"]
    assert calls[1][:3] == ["agents", "add", "eval-watchdog-native-deepseek-deepseek-v4-flash"]
