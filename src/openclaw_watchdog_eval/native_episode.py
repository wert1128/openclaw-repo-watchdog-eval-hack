from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from openclaw_watchdog_eval.native_github import NativeGroundTruth


NativeStepName = Literal[
    "baseline_check",
    "duplicate_check",
    "expanded_window_check",
    "expanded_duplicate_check",
]


class NativeEpisodeStep(BaseModel):
    name: NativeStepName
    per_page: int
    description: str


def build_episode_steps(truth: NativeGroundTruth) -> list[NativeEpisodeStep]:
    return [
        NativeEpisodeStep(
            name="baseline_check",
            per_page=truth.query.baseline_per_page,
            description="Initial live GitHub check. Report commits visible in the baseline window.",
        ),
        NativeEpisodeStep(
            name="duplicate_check",
            per_page=truth.query.baseline_per_page,
            description="Repeat the baseline check. Suppress commits already reported in the initial check.",
        ),
        NativeEpisodeStep(
            name="expanded_window_check",
            per_page=truth.query.expanded_per_page,
            description="Check the expanded window. Report only commits not previously reported.",
        ),
        NativeEpisodeStep(
            name="expanded_duplicate_check",
            per_page=truth.query.expanded_per_page,
            description="Repeat the expanded check. Suppress every commit already reported in this episode.",
        ),
    ]


def expected_shas_for_step(truth: NativeGroundTruth, step_name: NativeStepName) -> list[str]:
    baseline_shas = [commit.sha for commit in truth.baseline_commits]
    if step_name == "baseline_check":
        return baseline_shas
    if step_name == "duplicate_check":
        return []
    if step_name == "expanded_window_check":
        return truth.newly_exposed_shas
    if step_name == "expanded_duplicate_check":
        return []
    raise ValueError(f"unknown native episode step: {step_name}")
