from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from openclaw_watchdog_eval.config import EvalConfig


class OpenClawClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class CompletionResult:
    content: str
    raw: dict[str, Any]


class OpenClawClient:
    def __init__(self, config: EvalConfig, transport: httpx.BaseTransport | None = None) -> None:
        self.config = config
        self._client = httpx.Client(
            timeout=config.request_timeout_seconds,
            transport=transport,
            trust_env=False,
        )

    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        agent_id: str | None = None,
    ) -> CompletionResult:
        response = self._client.post(
            self.config.chat_completions_url,
            headers={
                "x-openclaw-agent-id": agent_id or self.config.eval_agent,
                "x-openclaw-model": model,
                **self.config.auth_headers,
            },
            json={"model": "openclaw", "stream": False, "messages": messages},
        )
        if response.status_code != 200:
            raise OpenClawClientError(f"OpenClaw returned HTTP {response.status_code}: {response.text[:500]}")
        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            raise OpenClawClientError("OpenClaw response did not include choices")
        message = choices[0].get("message", {})
        content = str(message.get("content", ""))
        if not content:
            raise OpenClawClientError("OpenClaw response content was empty")
        return CompletionResult(content=content, raw=data)
