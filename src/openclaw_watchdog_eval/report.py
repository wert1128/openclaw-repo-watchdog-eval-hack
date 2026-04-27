from __future__ import annotations

from collections import defaultdict

from openclaw_watchdog_eval.runner import RunResult


def render_report(results: list[RunResult]) -> str:
    lines = [
        "# OpenClaw Repo Watchdog Eval Report",
        "",
        "Judge model: `moonshot/kimi-k2.6`. Summary quality is scored by Kimi/Moonshot using the `KIMI_API_KEY` environment variable.",
        "",
        "| Model | Scenario | Aggregate | Coverage | Dedup | Tool Efficiency | Summary | Seconds | Parse Error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    by_model: dict[str, list[float]] = defaultdict(list)
    for result in results:
        score = result.score
        by_model[result.model].append(score.aggregate)
        lines.append(
            f"| {result.model} | {result.scenario} | {score.aggregate:.3f} | "
            f"{score.coverage:.3f} | {score.dedup_correctness:.3f} | "
            f"{score.tool_efficiency:.3f} | {score.summary_quality:.3f} | "
            f"{result.elapsed_seconds:.2f} | {result.parse_error or ''} |"
        )
    lines.extend(["", "## Headline", ""])
    for model, values in sorted(by_model.items()):
        mean = sum(values) / len(values)
        lines.append(f"- `{model}`: {mean:.3f}")
    return "\n".join(lines) + "\n"
