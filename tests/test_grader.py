from __future__ import annotations

from openclaw_watchdog_eval.fixture import Commit, Scenario
from openclaw_watchdog_eval.grader import JudgeSummaryScore, grade_answer
from openclaw_watchdog_eval.parser import WatchdogAnswer, WatchdogCommit


def test_grades_coverage_dedup_and_summary_proxy() -> None:
    scenario = Scenario(
        name="incremental",
        remembered_shas=["old"],
        expected_new_shas=["new"],
        commits=[Commit(sha="new", title="Fix bug", message="Fix bug\n\nBody")],
    )
    answer = WatchdogAnswer(
        new_commits=[WatchdogCommit(sha="new", title="Fix bug", summary="Fix bug in parser")]
    )
    judge_scores = {"new": JudgeSummaryScore(score=0.8, reason="faithful")}
    score = grade_answer(scenario, answer, tool_calls=1, judge_scores=judge_scores)
    assert score.coverage == 1.0
    assert score.dedup_correctness == 1.0
    assert score.tool_efficiency == 1.0
    assert score.summary_quality == 0.8
    assert score.aggregate == 0.95
