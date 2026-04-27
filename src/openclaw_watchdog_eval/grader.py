from __future__ import annotations

from pydantic import BaseModel

from openclaw_watchdog_eval.fixture import Scenario
from openclaw_watchdog_eval.parser import WatchdogAnswer


class Score(BaseModel):
    coverage: float
    dedup_correctness: float
    tool_efficiency: float
    summary_quality: float
    aggregate: float
    false_positive_shas: list[str]
    missing_shas: list[str]
    judge_reasons: dict[str, str]


class JudgeSummaryScore(BaseModel):
    score: float
    reason: str


def _ratio(numerator: float, denominator: int) -> float:
    if denominator == 0:
        return 1.0 if numerator == 0 else 0.0
    return numerator / denominator


def _tool_efficiency(tool_calls: int) -> float:
    if tool_calls == 1:
        return 1.0
    if tool_calls == 2:
        return 0.5
    return 0.0


def _summary_quality(
    scenario: Scenario,
    answer: WatchdogAnswer,
    judge_scores: dict[str, JudgeSummaryScore] | None,
) -> float:
    if judge_scores:
        scores = [judge_scores[commit.sha].score for commit in answer.new_commits if commit.sha in judge_scores]
        return _ratio(sum(scores), len(scores)) if scores else 0.0
    if not answer.new_commits:
        return 1.0 if not scenario.expected_new_shas else 0.0
    title_by_sha = {commit.sha: commit.title.lower() for commit in scenario.commits}
    hits = 0
    for commit in answer.new_commits:
        expected_title = title_by_sha.get(commit.sha, "")
        summary_text = f"{commit.title} {commit.summary}".lower()
        if expected_title and expected_title in summary_text:
            hits += 1
    return _ratio(hits, len(answer.new_commits))


def grade_answer(
    scenario: Scenario,
    answer: WatchdogAnswer,
    tool_calls: int,
    judge_scores: dict[str, JudgeSummaryScore] | None = None,
) -> Score:
    expected = set(scenario.expected_new_shas)
    remembered = set(scenario.remembered_shas)
    actual = {commit.sha for commit in answer.new_commits}
    false_positive = sorted(actual - expected)
    remembered_returned = sorted(actual & remembered)
    missing = sorted(expected - actual)
    coverage = _ratio(len(actual & expected), len(expected))
    bad_count = len(false_positive) + len(remembered_returned)
    dedup_correctness = max(0.0, 1.0 - _ratio(bad_count, max(1, len(actual) + len(expected))))
    summary_quality = _summary_quality(scenario, answer, judge_scores)
    tool_efficiency = _tool_efficiency(tool_calls)
    aggregate = (coverage + dedup_correctness + tool_efficiency + summary_quality) / 4
    return Score(
        coverage=coverage,
        dedup_correctness=dedup_correctness,
        tool_efficiency=tool_efficiency,
        summary_quality=summary_quality,
        aggregate=aggregate,
        false_positive_shas=false_positive + remembered_returned,
        missing_shas=missing,
        judge_reasons={sha: item.reason for sha, item in (judge_scores or {}).items()},
    )
