from __future__ import annotations

from openclaw_watchdog_eval.native_episode import build_episode_steps, expected_shas_for_step
from openclaw_watchdog_eval.native_github import GitHubCommit, GitHubQuery, NativeGroundTruth


def _truth() -> NativeGroundTruth:
    baseline = [
        GitHubCommit(sha=f"sha-{index}", title=f"Commit {index}", message=f"Commit {index}")
        for index in range(5)
    ]
    expanded = baseline + [
        GitHubCommit(sha=f"sha-{index}", title=f"Commit {index}", message=f"Commit {index}")
        for index in range(5, 10)
    ]
    return NativeGroundTruth(
        repo_full_name="openclaw/openclaw",
        anchor_timestamp="2026-04-27T00:00:00Z",
        query=GitHubQuery(baseline_per_page=5, expanded_per_page=10, until="2026-04-27T00:00:00Z"),
        baseline_commits=baseline,
        expanded_commits=expanded,
        newly_exposed_shas=[f"sha-{index}" for index in range(5, 10)],
    )


def test_build_episode_steps_are_canonical() -> None:
    steps = build_episode_steps(_truth())
    assert [step.name for step in steps] == [
        "baseline_check",
        "duplicate_check",
        "expanded_window_check",
        "expanded_duplicate_check",
    ]
    assert [step.per_page for step in steps] == [5, 5, 10, 10]


def test_expected_shas_for_each_step() -> None:
    truth = _truth()
    assert expected_shas_for_step(truth, "baseline_check") == [f"sha-{index}" for index in range(5)]
    assert expected_shas_for_step(truth, "duplicate_check") == []
    assert expected_shas_for_step(truth, "expanded_window_check") == [f"sha-{index}" for index in range(5, 10)]
    assert expected_shas_for_step(truth, "expanded_duplicate_check") == []
