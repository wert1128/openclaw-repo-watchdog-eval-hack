from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    pass


BLOCKED_MODEL_PREFIXES = ("openai/", "openai-codex/", "anthropic/", "google/", "gemini/")


def _reject_blocked_model(model: str) -> None:
    if model.startswith(BLOCKED_MODEL_PREFIXES):
        raise ConfigError(f"{model} is not accessible from this China environment")


@dataclass(frozen=True)
class EvalConfig:
    model_a: str = "deepseek/deepseek-v4-flash"
    model_b: str = "deepseek/deepseek-v4-pro"
    base_url: str = "http://127.0.0.1:18789"
    moonshot_base_url: str = "https://api.moonshot.ai/v1"
    judge_model: str = "moonshot/kimi-k2.6"
    kimi_api_key_env: str = "KIMI_API_KEY"
    gateway_token_env: str = "OPENCLAW_GATEWAY_TOKEN"
    eval_agent: str = "eval-watchdog"
    project_root: Path = Path("/Users/michael/OpenClawEvalDemo/openclaw-repo-watchdog-eval")
    repo_full_name: str = "openclaw/openclaw"
    fixture_until: str = "2026-04-27T00:00:00Z"
    request_timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        _reject_blocked_model(self.model_a)
        _reject_blocked_model(self.model_b)

    @property
    def fixture_path(self) -> Path:
        return self.project_root / "fixtures" / "openclaw_commits.json"

    @property
    def scenarios_dir(self) -> Path:
        return self.project_root / "scenarios"

    @property
    def transcripts_dir(self) -> Path:
        return self.project_root / "transcripts"

    @property
    def openclaw_workspace(self) -> Path:
        return self.project_root / "openclaw-workspace"

    @property
    def native_ground_truth_path(self) -> Path:
        return self.project_root / "ground_truth" / "native_memory_ground_truth.json"

    @property
    def native_transcripts_dir(self) -> Path:
        return self.project_root / "transcripts" / "native-memory"

    @property
    def native_results_path(self) -> Path:
        return self.project_root / "native_run_results.json"

    @property
    def native_report_path(self) -> Path:
        return self.project_root / "native_report.md"

    @property
    def native_workspaces_dir(self) -> Path:
        return self.project_root / "openclaw-native-workspaces"

    def native_eval_agent(self, model: str) -> str:
        safe_model = model.replace("/", "-").replace("_", "-")
        return f"{self.eval_agent}-native-{safe_model}"

    def native_workspace(self, model: str) -> Path:
        return self.native_workspaces_dir / self.native_eval_agent(model)

    @property
    def chat_completions_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/v1/chat/completions"

    @property
    def gateway_token(self) -> str:
        return os.environ.get(self.gateway_token_env, "").strip()

    @property
    def auth_headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self.gateway_token}"} if self.gateway_token else {}

    @classmethod
    def from_env(cls) -> "EvalConfig":
        return cls(
            model_a=os.environ.get("EVAL_MODEL_A", cls.model_a),
            model_b=os.environ.get("EVAL_MODEL_B", cls.model_b),
            judge_model=os.environ.get("JUDGE_MODEL", cls.judge_model),
            base_url=os.environ.get("OPENCLAW_BASE_URL", cls.base_url),
            moonshot_base_url=os.environ.get("MOONSHOT_BASE_URL", cls.moonshot_base_url),
        )
