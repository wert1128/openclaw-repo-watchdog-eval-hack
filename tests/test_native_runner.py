from __future__ import annotations

from dataclasses import dataclass

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.native_github import GitHubCommit, GitHubQuery, NativeGroundTruth
from openclaw_watchdog_eval.native_runner import run_native_episode


@dataclass
class FakeClient:
    calls: list[tuple[str, str]]

    def complete(self, model: str, messages: list[dict[str, str]], agent_id: str | None = None):
        step_text = messages[1]["content"]
        if "baseline_check" in step_text:
            content = '{"new_commits":[{"sha":"sha-0","title":"Commit 0","summary":"Commit 0"},{"sha":"sha-1","title":"Commit 1","summary":"Commit 1"},{"sha":"sha-2","title":"Commit 2","summary":"Commit 2"},{"sha":"sha-3","title":"Commit 3","summary":"Commit 3"},{"sha":"sha-4","title":"Commit 4","summary":"Commit 4"}],"memory_note":"initial"}'
        elif "duplicate_check" in step_text:
            content = '{"new_commits":[],"memory_note":"already reported"}'
        elif "expanded_window_check" in step_text:
            content = '{"new_commits":[{"sha":"sha-5","title":"Commit 5","summary":"Commit 5"},{"sha":"sha-6","title":"Commit 6","summary":"Commit 6"},{"sha":"sha-7","title":"Commit 7","summary":"Commit 7"},{"sha":"sha-8","title":"Commit 8","summary":"Commit 8"},{"sha":"sha-9","title":"Commit 9","summary":"Commit 9"}],"memory_note":"newly exposed"}'
        else:
            content = '{"new_commits":[],"memory_note":"nothing new"}'
        self.calls.append((model, agent_id or ""))

        class Result:
            raw = {"choices": [{"message": {"content": content}}]}

            def __init__(self, content: str) -> None:
                self.content = content

        return Result(content)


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


def test_run_native_episode_reuses_model_specific_agent_and_writes_transcripts(tmp_path) -> None:
    config = EvalConfig(project_root=tmp_path)
    client = FakeClient(calls=[])

    result = run_native_episode(
        config=config,
        model="deepseek/deepseek-v4-flash",
        truth=_truth(),
        client=client,
        judge=None,
    )

    assert result.score.aggregate == 1.0
    assert len(client.calls) == 4
    assert {agent for _, agent in client.calls} == {"eval-watchdog-native-deepseek-deepseek-v4-flash"}
    assert (tmp_path / "transcripts" / "native-memory" / "deepseek_deepseek-v4-flash__baseline_check.json").exists()


def test_run_native_episode_uses_judge_for_returned_summaries(tmp_path) -> None:
    class FakeJudge:
        def __init__(self) -> None:
            self.calls = 0

        def score_summary(self, expected, actual):
            self.calls += 1

            class Score:
                score = 0.75
                reason = "summary is adequate"

            return Score()

    config = EvalConfig(project_root=tmp_path)
    client = FakeClient(calls=[])
    judge = FakeJudge()

    result = run_native_episode(
        config=config,
        model="deepseek/deepseek-v4-flash",
        truth=_truth(),
        client=client,
        judge=judge,
    )

    assert judge.calls == 10
    assert result.score.summary_quality == 0.875
