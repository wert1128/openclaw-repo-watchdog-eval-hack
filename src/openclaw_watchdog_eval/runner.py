from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Protocol

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.fixture import Scenario
from openclaw_watchdog_eval.grader import JudgeSummaryScore, Score, grade_answer
from openclaw_watchdog_eval.judge import KimiJudgeScore
from openclaw_watchdog_eval.parser import ParseError, WatchdogAnswer, parse_watchdog_answer
from openclaw_watchdog_eval.prompt import build_messages


class CompletionLike(Protocol):
    content: str
    raw: dict


class ClientLike(Protocol):
    def complete(self, model: str, messages: list[dict[str, str]]) -> CompletionLike:
        ...


class JudgeLike(Protocol):
    def score_summary(self, expected, actual) -> KimiJudgeScore:
        ...


@dataclass(frozen=True)
class RunResult:
    model: str
    scenario: str
    score: Score
    parse_error: str | None
    elapsed_seconds: float


def transcript_name(model: str, scenario: str) -> str:
    safe_model = model.replace("/", "_")
    return f"{scenario}__{safe_model}.json"


def infer_tool_calls(raw: dict) -> int:
    text = json.dumps(raw)
    return text.count('"tool_calls"')


def build_judge_scores(
    scenario: Scenario,
    answer: WatchdogAnswer,
    judge: JudgeLike | None,
) -> dict[str, JudgeSummaryScore] | None:
    if judge is None:
        return None
    expected_by_sha = {commit.sha: commit for commit in scenario.commits}
    scores: dict[str, JudgeSummaryScore] = {}
    for actual in answer.new_commits:
        expected = expected_by_sha.get(actual.sha)
        if expected is None:
            continue
        judged = judge.score_summary(expected=expected, actual=actual)
        scores[actual.sha] = JudgeSummaryScore(score=judged.score, reason=judged.reason)
    return scores


def run_one(
    config: EvalConfig,
    scenario: Scenario,
    model: str,
    client: ClientLike,
    judge: JudgeLike | None = None,
) -> RunResult:
    messages = build_messages(config.fixture_path, scenario)
    started = time.monotonic()
    completion = client.complete(model=model, messages=messages)
    elapsed = time.monotonic() - started
    parse_error = None
    try:
        answer = parse_watchdog_answer(completion.content)
    except ParseError as exc:
        parse_error = str(exc)
        answer = WatchdogAnswer(new_commits=[])
    tool_calls = infer_tool_calls(completion.raw)
    if tool_calls == 0:
        tool_calls = 1
    judge_scores = build_judge_scores(scenario, answer, judge)
    score = grade_answer(scenario, answer, tool_calls=tool_calls, judge_scores=judge_scores)
    config.transcripts_dir.mkdir(parents=True, exist_ok=True)
    transcript = {
        "model": model,
        "scenario": scenario.model_dump(),
        "messages": messages,
        "content": completion.content,
        "raw": completion.raw,
        "parse_error": parse_error,
        "score": score.model_dump(),
        "judge_model": config.judge_model if judge else None,
        "elapsed_seconds": elapsed,
    }
    (config.transcripts_dir / transcript_name(model, scenario.name)).write_text(
        json.dumps(transcript, indent=2) + "\n",
        encoding="utf-8",
    )
    return RunResult(
        model=model,
        scenario=scenario.name,
        score=score,
        parse_error=parse_error,
        elapsed_seconds=elapsed,
    )


def run_matrix(
    config: EvalConfig,
    scenarios: list[Scenario],
    client: ClientLike,
    judge: JudgeLike | None = None,
) -> list[RunResult]:
    results: list[RunResult] = []
    for scenario in scenarios:
        for model in (config.model_a, config.model_b):
            results.append(run_one(config, scenario, model, client, judge=judge))
    return results
