from __future__ import annotations

import json
from pathlib import Path

import httpx
from pydantic import BaseModel

from openclaw_watchdog_eval.config import EvalConfig


class GitHubCommit(BaseModel):
    sha: str
    title: str
    message: str


class GitHubQuery(BaseModel):
    baseline_per_page: int
    expanded_per_page: int
    until: str


class NativeGroundTruth(BaseModel):
    repo_full_name: str
    anchor_timestamp: str
    query: GitHubQuery
    baseline_commits: list[GitHubCommit]
    expanded_commits: list[GitHubCommit]
    newly_exposed_shas: list[str]


def _commit_from_github(item: dict) -> GitHubCommit:
    message = str(item["commit"]["message"])
    return GitHubCommit(
        sha=str(item["sha"]),
        title=message.splitlines()[0],
        message=message,
    )


def _fetch_window(
    config: EvalConfig,
    client: httpx.Client,
    per_page: int,
    anchor_timestamp: str,
) -> list[GitHubCommit]:
    owner, repo = config.repo_full_name.split("/", 1)
    response = client.get(
        f"https://api.github.com/repos/{owner}/{repo}/commits",
        params={"per_page": per_page, "until": anchor_timestamp},
    )
    response.raise_for_status()
    return [_commit_from_github(item) for item in response.json()]


def build_ground_truth(
    config: EvalConfig,
    anchor_timestamp: str,
    token: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> NativeGroundTruth:
    headers = {"accept": "application/vnd.github+json"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    with httpx.Client(timeout=30, transport=transport, trust_env=False, headers=headers) as client:
        baseline = _fetch_window(config, client, 5, anchor_timestamp)
        expanded = _fetch_window(config, client, 10, anchor_timestamp)
    baseline_shas = {commit.sha for commit in baseline}
    newly_exposed = [commit.sha for commit in expanded if commit.sha not in baseline_shas]
    return NativeGroundTruth(
        repo_full_name=config.repo_full_name,
        anchor_timestamp=anchor_timestamp,
        query=GitHubQuery(baseline_per_page=5, expanded_per_page=10, until=anchor_timestamp),
        baseline_commits=baseline,
        expanded_commits=expanded,
        newly_exposed_shas=newly_exposed,
    )


def write_ground_truth(path: Path, truth: NativeGroundTruth) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(truth.model_dump_json(indent=2) + "\n", encoding="utf-8")


def read_ground_truth(path: Path) -> NativeGroundTruth:
    return NativeGroundTruth.model_validate(json.loads(path.read_text(encoding="utf-8")))
