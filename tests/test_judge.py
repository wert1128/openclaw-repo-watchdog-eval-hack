from __future__ import annotations

import httpx

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.fixture import Commit
from openclaw_watchdog_eval.judge import KimiJudge
from openclaw_watchdog_eval.parser import WatchdogCommit


def test_kimi_judge_posts_without_leaking_key() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{\"score\":0.75,\"reason\":\"faithful\"}"}}]},
        )

    judge = KimiJudge(
        config=EvalConfig(),
        api_key="secret-key",
        transport=httpx.MockTransport(handler),
    )
    result = judge.score_summary(
        expected=Commit(sha="abc", title="Fix bug", message="Fix bug\n\nBody"),
        actual=WatchdogCommit(sha="abc", title="Fix bug", summary="Faithfully summarizes the bug fix."),
    )
    assert result.score == 0.75
    assert requests[0].headers["authorization"] == "Bearer secret-key"
    assert "secret-key" not in requests[0].content.decode()
