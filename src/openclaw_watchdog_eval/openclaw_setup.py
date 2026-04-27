from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable

import httpx

from openclaw_watchdog_eval.config import EvalConfig


class OpenClawPreflightError(RuntimeError):
    pass


def run_openclaw(args: Iterable[str], timeout_seconds: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["openclaw", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )


def configured_model_ids(output: str) -> set[str]:
    ids: set[str] = set()
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Model "):
            continue
        first = stripped.split()[0]
        if "/" in first:
            ids.add(first)
    return ids


def deepseek_catalog_model_ids(output: str) -> set[str]:
    data = json.loads(output)
    return {
        str(item["key"])
        for item in data.get("models", [])
        if str(item.get("key", "")).startswith("deepseek/")
    }


def diagnose_chat_endpoint_status(status_code: int, body: str) -> None:
    if status_code == 200:
        return
    if status_code == 404:
        raise OpenClawPreflightError(
            "OpenClaw chat-completions endpoint returned 404. Enable it with: "
            "openclaw config set gateway.http.endpoints.chatCompletions.enabled true --strict-json "
            "then run openclaw gateway restart."
        )
    if status_code in {401, 403}:
        raise OpenClawPreflightError(
            "OpenClaw chat-completions endpoint requires auth. Configure OPENCLAW_GATEWAY_TOKEN "
            "or pass a token-supported local endpoint before running the eval."
        )
    raise OpenClawPreflightError(f"OpenClaw chat endpoint returned HTTP {status_code}: {body[:300]}")


def require_kimi_key(config: EvalConfig) -> str:
    key = os.environ.get(config.kimi_api_key_env, "").strip()
    if not key:
        raise OpenClawPreflightError(
            f"Missing {config.kimi_api_key_env}. Export it in the shell or load it from a local secret store. "
            "Never commit the literal Kimi API key."
        )
    return key


def watchdog_workspace_files(fixture_path: str) -> dict[str, str]:
    return {
        "AGENTS.md": f"""# Eval Watchdog Agent

You are the OpenClaw GitHub repo watchdog for this eval.

Do not use OpenAI, Anthropic, or Gemini. The eval environment is in China and those providers are inaccessible.

For every run, inspect the local commit fixture at:

`{fixture_path}`

You may use available local tools to inspect files. Treat that fixture as the GitHub commits endpoint response. Do not call live GitHub during eval runs.

Return strict JSON only when asked by the eval runner.
""",
        "TOOLS.md": """# Tool Guidance

Use local file inspection for the commit fixture. Avoid network fetches during eval runs.
""",
    }


def write_watchdog_workspace(config: EvalConfig) -> None:
    config.openclaw_workspace.mkdir(parents=True, exist_ok=True)
    for name, content in watchdog_workspace_files(str(config.fixture_path)).items():
        (config.openclaw_workspace / name).write_text(content, encoding="utf-8")


def ensure_eval_agent(config: EvalConfig) -> None:
    result = run_openclaw(
        [
            "agents",
            "add",
            config.eval_agent,
            "--workspace",
            str(config.openclaw_workspace),
            "--model",
            config.model_a,
            "--non-interactive",
            "--json",
        ],
        timeout_seconds=120.0,
    )
    combined = f"{result.stdout}\n{result.stderr}"
    if result.returncode != 0 and "already" not in combined.lower():
        raise OpenClawPreflightError(combined.strip())


def native_watchdog_workspace_files(repo_full_name: str) -> dict[str, str]:
    return {
        "AGENTS.md": f"""# Native Memory Eval Watchdog Agent

You are the OpenClaw GitHub repo watchdog for a native-memory eval.

Use live GitHub or available GitHub tooling to inspect `{repo_full_name}` when asked.

Remember which commits you have already reported during the current eval episode. If a later request asks for the same commits again, return an empty `new_commits` list.

Do not use OpenAI, Anthropic, Gemini, or Google. The eval environment is in China and those providers are inaccessible.

Return strict JSON only when asked by the eval runner.
""",
        "TOOLS.md": """# Tool Guidance

Use live GitHub or available GitHub tooling for the requested public repository.
Do not use local commit fixtures for native-memory eval runs.
""",
    }


def write_native_watchdog_workspace(config: EvalConfig, model: str) -> None:
    workspace = config.native_workspace(model)
    workspace.mkdir(parents=True, exist_ok=True)
    for name, content in native_watchdog_workspace_files(config.repo_full_name).items():
        (workspace / name).write_text(content, encoding="utf-8")


def ensure_native_eval_agent(config: EvalConfig, model: str) -> None:
    delete_native_agent(config, model)
    write_native_watchdog_workspace(config, model)
    result = run_openclaw(
        [
            "agents",
            "add",
            config.native_eval_agent(model),
            "--workspace",
            str(config.native_workspace(model)),
            "--model",
            model,
            "--non-interactive",
            "--json",
        ],
        timeout_seconds=120.0,
    )
    combined = f"{result.stdout}\n{result.stderr}"
    if result.returncode != 0 and "already" not in combined.lower():
        raise OpenClawPreflightError(combined.strip())


def delete_native_agent(config: EvalConfig, model: str) -> None:
    result = run_openclaw(
        ["agents", "delete", config.native_eval_agent(model), "--force", "--json"],
        timeout_seconds=120.0,
    )
    combined = f"{result.stdout}\n{result.stderr}"
    if result.returncode != 0 and "not found" not in combined.lower():
        raise OpenClawPreflightError(combined.strip())


def preflight(config: EvalConfig) -> None:
    require_kimi_key(config)

    local_http = httpx.Client(timeout=config.request_timeout_seconds, trust_env=False)

    health = local_http.get(f"{config.base_url.rstrip('/')}/healthz")
    if health.status_code != 200:
        raise OpenClawPreflightError(f"OpenClaw health check failed with HTTP {health.status_code}")

    configured = run_openclaw(["models", "list"], timeout_seconds=60)
    if configured.returncode != 0:
        raise OpenClawPreflightError(configured.stderr.strip() or configured.stdout.strip())
    configured_ids = configured_model_ids(configured.stdout)

    catalog = run_openclaw(["models", "list", "--all", "--provider", "deepseek", "--json"], timeout_seconds=60)
    if catalog.returncode != 0:
        raise OpenClawPreflightError(catalog.stderr.strip() or catalog.stdout.strip())
    available_ids = deepseek_catalog_model_ids(catalog.stdout)

    required = {config.model_a, config.model_b}
    missing_from_catalog = required - available_ids
    if missing_from_catalog:
        raise OpenClawPreflightError(f"DeepSeek catalog is missing required models: {sorted(missing_from_catalog)}")

    missing_from_config = required - configured_ids
    if missing_from_config:
        raise OpenClawPreflightError(
            "Configure missing models before running: "
            + ", ".join(sorted(missing_from_config))
            + ". Example: openclaw config set 'agents.defaults.models[\"deepseek/deepseek-v4-pro\"]' "
            + "'{\"alias\":\"DeepSeek-Pro\"}' --strict-json"
        )

    probe = local_http.post(
        config.chat_completions_url,
        headers={"x-openclaw-model": config.model_a, **config.auth_headers},
        json={"model": "openclaw", "messages": [{"role": "user", "content": "Reply with OK only."}]},
    )
    diagnose_chat_endpoint_status(probe.status_code, probe.text)
