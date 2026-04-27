from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime

from openclaw_watchdog_eval.client import OpenClawClient
from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.fixture import (
    build_scenarios,
    fetch_commits,
    load_fixture,
    write_fixture,
    write_scenarios,
)
from openclaw_watchdog_eval.judge import KimiJudge
from openclaw_watchdog_eval.native_github import build_ground_truth, write_ground_truth
from openclaw_watchdog_eval.native_report import render_native_report
from openclaw_watchdog_eval.native_runner import NativeRunResult, run_native_matrix
from openclaw_watchdog_eval.openclaw_setup import (
    delete_native_agent,
    ensure_native_eval_agent,
    ensure_eval_agent,
    preflight,
    require_kimi_key,
    write_watchdog_workspace,
)
from openclaw_watchdog_eval.report import render_report
from openclaw_watchdog_eval.runner import run_matrix


def cmd_preflight(config: EvalConfig) -> None:
    preflight(config)
    print("OpenClaw preflight passed")


def cmd_setup_openclaw(config: EvalConfig) -> None:
    write_watchdog_workspace(config)
    ensure_eval_agent(config)
    print(f"OpenClaw eval agent ready: {config.eval_agent}")


def cmd_setup_fixture(config: EvalConfig) -> None:
    token = os.environ.get("GITHUB_TOKEN")
    if config.fixture_path.exists():
        commits = load_fixture(config.fixture_path)
    else:
        commits = fetch_commits(config, token=token)
        write_fixture(config.fixture_path, commits)
    scenarios = build_scenarios(commits)
    write_scenarios(config.scenarios_dir, scenarios)
    print(f"Wrote fixture and {len(scenarios)} scenarios")


def cmd_run(config: EvalConfig) -> None:
    commits = load_fixture(config.fixture_path)
    scenarios = build_scenarios(commits)
    client = OpenClawClient(config)
    judge = KimiJudge(config=config, api_key=require_kimi_key(config))
    results = run_matrix(config, scenarios, client, judge=judge)
    result_path = config.project_root / "run_results.json"
    result_path.write_text(
        json.dumps(
            [result.__dict__ | {"score": result.score.model_dump()} for result in results],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {result_path}")


def cmd_report(config: EvalConfig) -> None:
    data = json.loads((config.project_root / "run_results.json").read_text(encoding="utf-8"))
    from openclaw_watchdog_eval.grader import Score
    from openclaw_watchdog_eval.runner import RunResult

    results = [
        RunResult(
            model=item["model"],
            scenario=item["scenario"],
            score=Score.model_validate(item["score"]),
            parse_error=item["parse_error"],
            elapsed_seconds=item["elapsed_seconds"],
        )
        for item in data
    ]
    report = render_report(results)
    (config.project_root / "report.md").write_text(report, encoding="utf-8")
    print("Wrote report.md")


def cmd_setup_native(config: EvalConfig) -> None:
    ensure_native_eval_agent(config, config.model_a)
    ensure_native_eval_agent(config, config.model_b)
    print("OpenClaw native memory eval agents ready")


def cmd_native_run(config: EvalConfig) -> None:
    token = os.environ.get("GITHUB_TOKEN")
    anchor = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    truth = build_ground_truth(config=config, anchor_timestamp=anchor, token=token)
    write_ground_truth(config.native_ground_truth_path, truth)
    client = OpenClawClient(config)
    judge = KimiJudge(config=config, api_key=require_kimi_key(config))
    results = []
    try:
        results = run_native_matrix(config=config, truth=truth, client=client, judge=judge)
    finally:
        for model in (config.model_a, config.model_b):
            delete_native_agent(config, model)
    config.native_results_path.write_text(
        json.dumps([{"model": result.model, "score": result.score.model_dump()} for result in results], indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {config.native_results_path}")


def cmd_native_report(config: EvalConfig) -> None:
    data = json.loads(config.native_results_path.read_text(encoding="utf-8"))
    from openclaw_watchdog_eval.native_grader import NativeEpisodeScore

    results = [
        NativeRunResult(model=item["model"], score=NativeEpisodeScore.model_validate(item["score"])) for item in data
    ]
    config.native_report_path.write_text(render_native_report(results), encoding="utf-8")
    print(f"Wrote {config.native_report_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "preflight",
            "setup-openclaw",
            "setup-fixture",
            "run",
            "report",
            "setup-native",
            "native-run",
            "native-report",
        ],
    )
    args = parser.parse_args()
    config = EvalConfig.from_env()
    commands = {
        "preflight": cmd_preflight,
        "setup-openclaw": cmd_setup_openclaw,
        "setup-fixture": cmd_setup_fixture,
        "run": cmd_run,
        "report": cmd_report,
        "setup-native": cmd_setup_native,
        "native-run": cmd_native_run,
        "native-report": cmd_native_report,
    }
    commands[args.command](config)
