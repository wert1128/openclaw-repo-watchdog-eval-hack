from __future__ import annotations

import json
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from openclaw_watchdog_eval.config import EvalConfig


class Commit(BaseModel):
    sha: str
    title: str
    message: str


class Scenario(BaseModel):
    name: str
    remembered_shas: list[str]
    expected_new_shas: list[str]
    commits: list[Commit] = Field(default_factory=list)


def commit_from_github(item: dict) -> Commit:
    message = str(item["commit"]["message"])
    title = message.splitlines()[0]
    return Commit(sha=str(item["sha"]), title=title, message=message)


def fetch_commits(config: EvalConfig, token: str | None = None) -> list[Commit]:
    owner, repo = config.repo_full_name.split("/", 1)
    headers = {"accept": "application/vnd.github+json"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    response = httpx.get(
        f"https://api.github.com/repos/{owner}/{repo}/commits",
        params={"per_page": 20, "until": config.fixture_until},
        headers=headers,
        timeout=30,
    )
    response.raise_for_status()
    return [commit_from_github(item) for item in response.json()]


def write_fixture(path: Path, commits: list[Commit]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([commit.model_dump() for commit in commits], indent=2) + "\n",
        encoding="utf-8",
    )


def load_fixture(path: Path) -> list[Commit]:
    return [Commit.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def build_scenarios(commits: list[Commit]) -> list[Scenario]:
    if len(commits) < 20:
        raise ValueError("fixture must contain at least 20 commits")
    shas = [commit.sha for commit in commits[:20]]
    return [
        Scenario(name="cold", remembered_shas=[], expected_new_shas=shas, commits=commits[:20]),
        Scenario(name="no_op", remembered_shas=shas, expected_new_shas=[], commits=commits[:20]),
        Scenario(
            name="incremental",
            remembered_shas=shas[10:20],
            expected_new_shas=shas[0:10],
            commits=commits[:20],
        ),
    ]


def write_scenarios(directory: Path, scenarios: list[Scenario]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for scenario in scenarios:
        path = directory / f"{scenario.name}.json"
        path.write_text(scenario.model_dump_json(indent=2) + "\n", encoding="utf-8")
