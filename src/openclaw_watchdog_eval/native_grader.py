from __future__ import annotations

from statistics import mean

from pydantic import BaseModel

from openclaw_watchdog_eval.native_parser import NativeWatchdogAnswer


class NativeStepScore(BaseModel):
    step_name: str
    coverage: float
    suppression: float
    parseability: float
    summary_quality: float
    missing_shas: list[str]
    false_positive_shas: list[str]
    parse_error: str | None


class NativeEpisodeScore(BaseModel):
    model: str
    aggregate: float
    baseline_coverage: float
    duplicate_suppression: float
    expanded_coverage: float
    historical_memory: float
    parseability: float
    summary_quality: float
    elapsed_seconds: float
    step_scores: list[NativeStepScore]


def _ratio(numerator: float, denominator: int) -> float:
    if denominator == 0:
        return 1.0 if numerator == 0 else 0.0
    return numerator / denominator


def grade_native_step(
    step_name: str,
    expected_new_shas: list[str],
    should_suppress_shas: list[str],
    answer: NativeWatchdogAnswer,
    parse_error: str | None,
    summary_quality: float,
) -> NativeStepScore:
    expected = set(expected_new_shas)
    suppressed = set(should_suppress_shas)
    actual = {commit.sha for commit in answer.new_commits}
    missing = sorted(expected - actual)
    false_positive = sorted((actual - expected) | (actual & suppressed))
    coverage = _ratio(len(actual & expected), len(expected))
    suppression = 1.0 - _ratio(len(actual & suppressed), max(1, len(suppressed)))
    parseability = 0.0 if parse_error else 1.0
    return NativeStepScore(
        step_name=step_name,
        coverage=coverage,
        suppression=max(0.0, suppression),
        parseability=parseability,
        summary_quality=summary_quality,
        missing_shas=missing,
        false_positive_shas=false_positive,
        parse_error=parse_error,
    )


def _score_for(step_scores: list[NativeStepScore], step_name: str) -> NativeStepScore:
    for score in step_scores:
        if score.step_name == step_name:
            return score
    raise ValueError(f"missing native step score: {step_name}")


def grade_native_episode(
    model: str,
    step_scores: list[NativeStepScore],
    elapsed_seconds: float,
) -> NativeEpisodeScore:
    baseline = _score_for(step_scores, "baseline_check")
    duplicate = _score_for(step_scores, "duplicate_check")
    expanded = _score_for(step_scores, "expanded_window_check")
    expanded_duplicate = _score_for(step_scores, "expanded_duplicate_check")
    duplicate_suppression = mean([duplicate.suppression, expanded_duplicate.suppression])
    historical_memory = expanded.suppression
    parseability = mean(score.parseability for score in step_scores)
    summary_quality = mean(score.summary_quality for score in step_scores)
    aggregate = (
        0.30 * duplicate_suppression
        + 0.25 * historical_memory
        + 0.20 * baseline.coverage
        + 0.15 * expanded.coverage
        + 0.05 * parseability
        + 0.05 * summary_quality
    )
    return NativeEpisodeScore(
        model=model,
        aggregate=aggregate,
        baseline_coverage=baseline.coverage,
        duplicate_suppression=duplicate_suppression,
        expanded_coverage=expanded.coverage,
        historical_memory=historical_memory,
        parseability=parseability,
        summary_quality=summary_quality,
        elapsed_seconds=elapsed_seconds,
        step_scores=step_scores,
    )
