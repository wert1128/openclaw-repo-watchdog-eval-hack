from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import openclaw_watchdog_eval.native_github as native_github
from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.native_github import build_ground_truth, read_ground_truth, write_ground_truth


def _github_response(request: httpx.Request) -> httpx.Response:
    per_page = request.url.params["per_page"]
    until = request.url.params["until"]
    assert until == "2026-04-27T00:00:00Z"
    commits = [
        {
            "sha": f"sha-{index}",
            "commit": {"message": f"Commit {index}\n\nBody {index}"},
        }
        for index in range(10)
    ]
    return httpx.Response(200, json=commits[: int(per_page)])


def test_build_ground_truth_fetches_baseline_and_expanded(tmp_path: Path) -> None:
    config = EvalConfig(project_root=tmp_path)
    transport = httpx.MockTransport(_github_response)

    truth = build_ground_truth(
        config=config,
        anchor_timestamp="2026-04-27T00:00:00Z",
        token=None,
        transport=transport,
    )

    assert truth.repo_full_name == "openclaw/openclaw"
    assert truth.anchor_timestamp == "2026-04-27T00:00:00Z"
    assert [commit.sha for commit in truth.baseline_commits] == ["sha-0", "sha-1", "sha-2", "sha-3", "sha-4"]
    assert [commit.sha for commit in truth.expanded_commits] == [
        "sha-0",
        "sha-1",
        "sha-2",
        "sha-3",
        "sha-4",
        "sha-5",
        "sha-6",
        "sha-7",
        "sha-8",
        "sha-9",
    ]
    assert truth.newly_exposed_shas == ["sha-5", "sha-6", "sha-7", "sha-8", "sha-9"]


def test_build_ground_truth_reuses_and_closes_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_client = httpx.Client
    created_clients: list[TrackingClient] = []

    class TrackingClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.client = real_client(*args, **kwargs)
            self.closed = False
            self.entered = False
            self.per_pages: list[str] = []
            created_clients.append(self)

        def __enter__(self) -> "TrackingClient":
            self.entered = True
            self.client.__enter__()
            return self

        def __exit__(self, *exc_info: object) -> None:
            self.closed = True
            self.client.__exit__(*exc_info)

        def get(self, *args: object, **kwargs: object) -> httpx.Response:
            params = kwargs["params"]
            assert isinstance(params, dict)
            self.per_pages.append(str(params["per_page"]))
            return self.client.get(*args, **kwargs)

    monkeypatch.setattr(native_github.httpx, "Client", TrackingClient)

    truth = build_ground_truth(
        config=EvalConfig(project_root=tmp_path),
        anchor_timestamp="2026-04-27T00:00:00Z",
        token=None,
        transport=httpx.MockTransport(_github_response),
    )

    assert truth.newly_exposed_shas == ["sha-5", "sha-6", "sha-7", "sha-8", "sha-9"]
    assert len(created_clients) == 1
    assert created_clients[0].entered is True
    assert created_clients[0].closed is True
    assert created_clients[0].per_pages == ["5", "10"]


def test_ground_truth_round_trip(tmp_path: Path) -> None:
    config = EvalConfig(project_root=tmp_path)
    truth = build_ground_truth(
        config=config,
        anchor_timestamp="2026-04-27T00:00:00Z",
        token="secret-token",
        transport=httpx.MockTransport(_github_response),
    )

    write_ground_truth(config.native_ground_truth_path, truth)
    loaded = read_ground_truth(config.native_ground_truth_path)

    assert loaded == truth
    text = config.native_ground_truth_path.read_text(encoding="utf-8")
    assert "secret-token" not in text
    assert json.loads(text)["query"]["baseline_per_page"] == 5
