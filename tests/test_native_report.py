from __future__ import annotations

from openclaw_watchdog_eval.native_grader import NativeEpisodeScore, NativeStepScore
from openclaw_watchdog_eval.native_report import render_native_report
from openclaw_watchdog_eval.native_runner import NativeRunResult


def test_render_native_report_contains_memory_columns() -> None:
    step = NativeStepScore(
        step_name="baseline_check",
        coverage=1,
        suppression=1,
        parseability=1,
        summary_quality=1,
        missing_shas=[],
        false_positive_shas=[],
        parse_error=None,
    )
    result = NativeRunResult(
        model="deepseek/deepseek-v4-flash",
        score=NativeEpisodeScore(
            model="deepseek/deepseek-v4-flash",
            aggregate=1,
            baseline_coverage=1,
            duplicate_suppression=1,
            expanded_coverage=1,
            historical_memory=1,
            parseability=1,
            summary_quality=1,
            elapsed_seconds=3.5,
            step_scores=[step, step.model_copy(update={"step_name": "duplicate_check"})],
        ),
    )

    report = render_native_report([result])

    assert "# OpenClaw Native Memory Eval Report" in report
    assert "| Model | Aggregate | Baseline | Duplicate Suppression | Expanded | Historical Memory | Parseability | Summary | Seconds |" in report
    assert "| deepseek/deepseek-v4-flash | 1.000 | 1.000 | 1.000 |" in report
