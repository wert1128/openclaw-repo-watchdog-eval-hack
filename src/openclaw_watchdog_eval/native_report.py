from __future__ import annotations

from openclaw_watchdog_eval.native_runner import NativeRunResult


def render_native_report(results: list[NativeRunResult]) -> str:
    lines = [
        "# OpenClaw Native Memory Eval Report",
        "",
        "This report evaluates live GitHub watchdog behavior with OpenClaw-native agent memory.",
        "",
        "| Model | Aggregate | Baseline | Duplicate Suppression | Expanded | Historical Memory | Parseability | Summary | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        score = result.score
        lines.append(
            f"| {result.model} | {score.aggregate:.3f} | {score.baseline_coverage:.3f} | "
            f"{score.duplicate_suppression:.3f} | {score.expanded_coverage:.3f} | "
            f"{score.historical_memory:.3f} | {score.parseability:.3f} | "
            f"{score.summary_quality:.3f} | {score.elapsed_seconds:.2f} |"
        )
    lines.extend(["", "## Step Details", ""])
    for result in results:
        lines.append(f"### {result.model}")
        lines.append("")
        lines.append("| Step | Coverage | Suppression | Parseability | Missing | False Positives | Parse Error |")
        lines.append("|---|---:|---:|---:|---|---|---|")
        for step in result.score.step_scores:
            lines.append(
                f"| {step.step_name} | {step.coverage:.3f} | {step.suppression:.3f} | "
                f"{step.parseability:.3f} | {', '.join(step.missing_shas)} | "
                f"{', '.join(step.false_positive_shas)} | {step.parse_error or ''} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
