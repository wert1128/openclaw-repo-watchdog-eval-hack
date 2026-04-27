from __future__ import annotations

import httpx

from openclaw_watchdog_eval.client import OpenClawClient
from openclaw_watchdog_eval.config import EvalConfig


def test_client_posts_model_override_and_agent_header() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "{\"new_commits\":[]}"}}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    transport = httpx.MockTransport(handler)
    client = OpenClawClient(EvalConfig(), transport=transport)
    response = client.complete(
        model="deepseek/deepseek-v4-pro",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response.content == "{\"new_commits\":[]}"
    body = requests[0].read().decode()
    assert "\"model\":\"openclaw\"" in body
    assert requests[0].headers["x-openclaw-model"] == "deepseek/deepseek-v4-pro"
    assert requests[0].headers["x-openclaw-agent-id"] == "eval-watchdog"


def test_client_adds_gateway_token_header(monkeypatch) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "{\"new_commits\":[]}"}}]},
        )

    monkeypatch.setenv("OPENCLAW_GATEWAY_TOKEN", "gateway-secret")
    client = OpenClawClient(EvalConfig(), transport=httpx.MockTransport(handler))
    client.complete(model="deepseek/deepseek-v4-flash", messages=[{"role": "user", "content": "hi"}])
    assert requests[0].headers["authorization"] == "Bearer gateway-secret"


def test_complete_accepts_agent_override() -> None:
    captured = {}

    def handler(request):
        captured["agent"] = request.headers["x-openclaw-agent-id"]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"new_commits":[]}'}}]},
        )

    config = EvalConfig()
    client = OpenClawClient(config, transport=httpx.MockTransport(handler))
    client.complete(
        model="deepseek/deepseek-v4-flash",
        messages=[{"role": "user", "content": "hi"}],
        agent_id="eval-watchdog-native-deepseek-deepseek-v4-flash",
    )

    assert captured["agent"] == "eval-watchdog-native-deepseek-deepseek-v4-flash"
