from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

import httpx

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.parser import extract_json_text


class JudgeError(RuntimeError):
    pass


@dataclass(frozen=True)
class KimiJudgeScore:
    score: float
    reason: str


class ExpectedCommitLike(Protocol):
    title: str
    message: str


class ActualCommitLike(Protocol):
    title: str
    summary: str


class KimiJudge:
    def __init__(
        self,
        config: EvalConfig,
        api_key: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self.api_key = api_key
        self._client = httpx.Client(timeout=60, transport=transport, trust_env=False)

    def score_summary(self, expected: ExpectedCommitLike, actual: ActualCommitLike) -> KimiJudgeScore:
        prompt = (
            "Score whether the actual summary faithfully and concisely summarizes the expected commit. "
            "Return strict JSON only: {\"score\": number between 0 and 1, \"reason\": string}.\n\n"
            f"Expected commit title: {expected.title}\n"
            f"Expected commit message:\n{expected.message}\n\n"
            f"Actual title: {actual.title}\n"
            f"Actual summary: {actual.summary}\n"
        )
        response = self._client.post(
            f"{self.config.moonshot_base_url.rstrip('/')}/chat/completions",
            headers={"authorization": f"Bearer {self.api_key}", "content-type": "application/json"},
            json={
                "model": self.config.judge_model.removeprefix("moonshot/"),
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 1,
            },
        )
        if response.status_code != 200:
            raise JudgeError(f"Kimi judge returned HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(extract_json_text(content))
        score = max(0.0, min(1.0, float(parsed["score"])))
        return KimiJudgeScore(score=score, reason=str(parsed.get("reason", "")))
