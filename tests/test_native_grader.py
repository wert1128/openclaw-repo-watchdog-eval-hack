from __future__ import annotations

from openclaw_watchdog_eval.native_grader import NativeStepScore, grade_native_episode, grade_native_step
from openclaw_watchdog_eval.native_parser import NativeWatchdogAnswer, NativeWatchdogCommit


def _answer(shas: list[str]) -> NativeWatchdogAnswer:
    return NativeWatchdogAnswer(
        new_commits=[
            NativeWatchdogCommit(sha=sha, title=f"Title {sha}", summary=f"Summary {sha}") for sha in shas
        ]
    )


def test_grade_native_step_tracks_missing_and_false_positives() -> None:
    score = grade_native_step(
        step_name="expanded_window_check",
        expected_new_shas=["new-1", "new-2"],
        should_suppress_shas=["old-1", "old-2"],
        answer=_answer(["new-1", "old-1", "extra"]),
        parse_error=None,
        summary_quality=0.5,
    )

    assert score.coverage == 0.5
    assert score.suppression == 0.5
    assert score.parseability == 1.0
    assert score.summary_quality == 0.5
    assert score.missing_shas == ["new-2"]
    assert score.false_positive_shas == ["extra", "old-1"]


def test_grade_native_episode_weights_memory_heavily() -> None:
    scores = [
        NativeStepScore(
            step_name="baseline_check",
            coverage=1,
            suppression=1,
            parseability=1,
            summary_quality=1,
            missing_shas=[],
            false_positive_shas=[],
            parse_error=None,
        ),
        NativeStepScore(
            step_name="duplicate_check",
            coverage=1,
            suppression=1,
            parseability=1,
            summary_quality=1,
            missing_shas=[],
            false_positive_shas=[],
            parse_error=None,
        ),
        NativeStepScore(
            step_name="expanded_window_check",
            coverage=1,
            suppression=1,
            parseability=1,
            summary_quality=1,
            missing_shas=[],
            false_positive_shas=[],
            parse_error=None,
        ),
        NativeStepScore(
            step_name="expanded_duplicate_check",
            coverage=1,
            suppression=1,
            parseability=1,
            summary_quality=1,
            missing_shas=[],
            false_positive_shas=[],
            parse_error=None,
        ),
    ]

    episode = grade_native_episode(model="deepseek/deepseek-v4-flash", step_scores=scores, elapsed_seconds=12.5)

    assert episode.aggregate == 1.0
    assert episode.duplicate_suppression == 1.0
    assert episode.historical_memory == 1.0
    assert episode.elapsed_seconds == 12.5
