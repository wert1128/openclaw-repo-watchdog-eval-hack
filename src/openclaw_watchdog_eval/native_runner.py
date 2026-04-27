from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.native_episode import build_episode_steps, expected_shas_for_step
from openclaw_watchdog_eval.native_github import NativeGroundTruth
from openclaw_watchdog_eval.native_grader import (
    NativeEpisodeScore,
    NativeStepScore,
    grade_native_episode,
    grade_native_step,
)
from openclaw_watchdog_eval.native_parser import NativeWatchdogAnswer, parse_native_answer
from openclaw_watchdog_eval.native_prompt import build_native_messages
from openclaw_watchdog_eval.parser import ParseError


class CompletionLike(Protocol):
    content: str
    raw: dict[str, Any]


class NativeClientLike(Protocol):
    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        agent_id: str | None = None,
    ) -> CompletionLike:
        ...


class NativeJudgeLike(Protocol):
    def score_summary(self, expected, actual) -> object:
        ...


@dataclass(frozen=True)
class NativeRunResult:
    model: str
    score: NativeEpisodeScore


def _transcript_name(model: str, step_name: str) -> str:
    return f"{model.replace('/', '_')}__{step_name}.json"


def _summary_quality(
    truth: NativeGroundTruth,
    answer: NativeWatchdogAnswer,
    judge: NativeJudgeLike | None,
) -> float:
    if not answer.new_commits:
        return 1.0
    if judge is None:
        return 1.0
    expected_by_sha = {commit.sha: commit for commit in truth.expanded_commits}
    scores = []
    for actual in answer.new_commits:
        expected = expected_by_sha.get(actual.sha)
        if expected is None:
            continue
        judged = judge.score_summary(expected=expected, actual=actual)
        scores.append(float(judged.score))
    return sum(scores) / len(scores) if scores else 0.0


def _suppressed_shas_for_step(truth: NativeGroundTruth, step_name: str) -> list[str]:
    baseline_shas = [commit.sha for commit in truth.baseline_commits]
    expanded_shas = [commit.sha for commit in truth.expanded_commits]
    if step_name == "baseline_check":
        return []
    if step_name == "duplicate_check":
        return baseline_shas
    if step_name == "expanded_window_check":
        return baseline_shas
    if step_name == "expanded_duplicate_check":
        return expanded_shas
    raise ValueError(f"unknown native episode step: {step_name}")


def run_native_episode(
    config: EvalConfig,
    model: str,
    truth: NativeGroundTruth,
    client: NativeClientLike,
    judge: NativeJudgeLike | None = None,
) -> NativeRunResult:
    started = time.monotonic()
    step_scores: list[NativeStepScore] = []
    config.native_transcripts_dir.mkdir(parents=True, exist_ok=True)
    for step in build_episode_steps(truth):
        messages = build_native_messages(truth.repo_full_name, truth.anchor_timestamp, step)
        completion = client.complete(
            model=model,
            messages=messages,
            agent_id=config.native_eval_agent(model),
        )
        parse_error = None
        try:
            answer = parse_native_answer(completion.content)
        except ParseError as exc:
            parse_error = str(exc)
            answer = NativeWatchdogAnswer(new_commits=[])
        expected_shas = expected_shas_for_step(truth, step.name)
        suppressed_shas = _suppressed_shas_for_step(truth, step.name)
        score = grade_native_step(
            step_name=step.name,
            expected_new_shas=expected_shas,
            should_suppress_shas=suppressed_shas,
            answer=answer,
            parse_error=parse_error,
            summary_quality=_summary_quality(truth, answer, judge),
        )
        step_scores.append(score)
        transcript = {
            "model": model,
            "step": step.model_dump(),
            "messages": messages,
            "content": completion.content,
            "raw": completion.raw,
            "parse_error": parse_error,
            "score": score.model_dump(),
            "ground_truth": truth.model_dump(),
        }
        (config.native_transcripts_dir / _transcript_name(model, step.name)).write_text(
            json.dumps(transcript, indent=2) + "\n",
            encoding="utf-8",
        )
    episode_score = grade_native_episode(
        model=model,
        step_scores=step_scores,
        elapsed_seconds=time.monotonic() - started,
    )
    return NativeRunResult(model=model, score=episode_score)


def run_native_matrix(
    config: EvalConfig,
    truth: NativeGroundTruth,
    client: NativeClientLike,
    judge: NativeJudgeLike | None = None,
) -> list[NativeRunResult]:
    return [
        run_native_episode(config, config.model_a, truth, client, judge=judge),
        run_native_episode(config, config.model_b, truth, client, judge=judge),
    ]
