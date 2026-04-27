# OpenClaw Native Memory Eval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a live GitHub OpenClaw watchdog eval that tests whether the same OpenClaw agent remembers previously reported commits across repeated checks.

**Architecture:** Keep the existing fixture-based eval intact and add a parallel native-memory path. The new path fetches GitHub ground truth, prompts the same model-specific OpenClaw agent across a four-step episode, parses strict JSON, scores memory-heavy behavior, writes transcripts/results/reports, and deletes temporary OpenClaw agents only after each episode finishes.

**Tech Stack:** Python 3.11+, `httpx`, `pydantic`, `pytest`, local OpenClaw Gateway, GitHub REST API, Kimi/Moonshot judge already present in this repo.

---

## File Structure

Create:

- `src/openclaw_watchdog_eval/native_github.py`: live GitHub commit window fetching, ground-truth model, ground-truth read/write helpers.
- `src/openclaw_watchdog_eval/native_episode.py`: canonical episode step definitions and expected SHA calculations.
- `src/openclaw_watchdog_eval/native_prompt.py`: OpenClaw-native memory prompt builder that passes repo/query parameters but never remembered SHAs.
- `src/openclaw_watchdog_eval/native_parser.py`: parser/schema for native watchdog answers with optional `memory_note`.
- `src/openclaw_watchdog_eval/native_grader.py`: memory-weighted scoring for the four-step episode.
- `src/openclaw_watchdog_eval/native_runner.py`: orchestration for one model episode and the two-model matrix.
- `src/openclaw_watchdog_eval/native_report.py`: markdown report for native memory scores.
- `tests/test_native_github.py`
- `tests/test_native_episode.py`
- `tests/test_native_prompt.py`
- `tests/test_native_parser.py`
- `tests/test_native_grader.py`
- `tests/test_native_runner.py`
- `tests/test_native_report.py`

Modify:

- `src/openclaw_watchdog_eval/config.py`: add native artifact paths and native agent ID helper.
- `src/openclaw_watchdog_eval/client.py`: allow per-call `agent_id` override while preserving current behavior.
- `src/openclaw_watchdog_eval/openclaw_setup.py`: add native workspace writing, native agent creation, and native agent deletion.
- `src/openclaw_watchdog_eval/cli.py`: add `setup-native`, `native-run`, and `native-report` commands.
- `.gitignore`: ignore native generated artifacts and native workspaces.
- `README.md`: document the native memory eval commands separately from the fixture eval.

Artifact paths:

- `ground_truth/native_memory_ground_truth.json`
- `transcripts/native-memory/*.json`
- `native_run_results.json`
- `native_report.md`
- `openclaw-native-workspaces/`

---

### Task 1: Add Native Config Paths And Ignore Rules

**Files:**
- Modify: `src/openclaw_watchdog_eval/config.py`
- Modify: `.gitignore`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing config test**

Append this test to `tests/test_config.py`:

```python
def test_native_memory_paths_and_agent_ids(tmp_path) -> None:
    config = EvalConfig(project_root=tmp_path)

    assert config.native_ground_truth_path == tmp_path / "ground_truth" / "native_memory_ground_truth.json"
    assert config.native_transcripts_dir == tmp_path / "transcripts" / "native-memory"
    assert config.native_results_path == tmp_path / "native_run_results.json"
    assert config.native_report_path == tmp_path / "native_report.md"
    assert config.native_workspaces_dir == tmp_path / "openclaw-native-workspaces"
    assert config.native_eval_agent("deepseek/deepseek-v4-flash") == "eval-watchdog-native-deepseek-deepseek-v4-flash"
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
.venv/bin/python -m pytest tests/test_config.py::test_native_memory_paths_and_agent_ids -q
```

Expected: FAIL with an `AttributeError` for `native_ground_truth_path`.

- [ ] **Step 3: Add native config properties**

In `src/openclaw_watchdog_eval/config.py`, add these methods/properties inside `EvalConfig` after `openclaw_workspace`:

```python
    @property
    def native_ground_truth_path(self) -> Path:
        return self.project_root / "ground_truth" / "native_memory_ground_truth.json"

    @property
    def native_transcripts_dir(self) -> Path:
        return self.project_root / "transcripts" / "native-memory"

    @property
    def native_results_path(self) -> Path:
        return self.project_root / "native_run_results.json"

    @property
    def native_report_path(self) -> Path:
        return self.project_root / "native_report.md"

    @property
    def native_workspaces_dir(self) -> Path:
        return self.project_root / "openclaw-native-workspaces"

    def native_eval_agent(self, model: str) -> str:
        safe_model = model.replace("/", "-").replace("_", "-")
        return f"{self.eval_agent}-native-{safe_model}"

    def native_workspace(self, model: str) -> Path:
        return self.native_workspaces_dir / self.native_eval_agent(model)
```

- [ ] **Step 4: Ignore native generated artifacts**

Append these lines to `.gitignore`:

```gitignore
ground_truth/*.json
transcripts/native-memory/*.json
native_run_results.json
native_report.md
openclaw-native-workspaces/
```

- [ ] **Step 5: Run the config tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_config.py -q
```

Expected: PASS for all config tests.

- [ ] **Step 6: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/config.py tests/test_config.py .gitignore
git commit -m "feat: add native memory config paths"
```

---

### Task 2: Add Live GitHub Ground Truth

**Files:**
- Create: `src/openclaw_watchdog_eval/native_github.py`
- Create: `tests/test_native_github.py`

- [ ] **Step 1: Write failing ground-truth tests**

Create `tests/test_native_github.py` with:

```python
from __future__ import annotations

import json
from pathlib import Path

import httpx

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.native_github import build_ground_truth, read_ground_truth, write_ground_truth


def _github_response(request: httpx.Request) -> httpx.Response:
    per_page = request.url.params["per_page"]
    until = request.url.params["until"]
    assert until == "2026-04-27T00:00:00Z"
    commits = [
        {
            "sha": f"sha-{index}",
            "commit": {"message": f"Commit {index}\\n\\nBody {index}"},
        }
        for index in range(10)
    ]
    return httpx.Response(200, json=commits[: int(per_page)])


def test_build_ground_truth_fetches_baseline_and_expanded(tmp_path: Path) -> None:
    config = EvalConfig(project_root=tmp_path)
    transport = httpx.MockTransport(_github_response)

    truth = build_ground_truth(
        config=config,
        anchor_timestamp="2026-04-27T00:00:00Z",
        token=None,
        transport=transport,
    )

    assert truth.repo_full_name == "openclaw/openclaw"
    assert truth.anchor_timestamp == "2026-04-27T00:00:00Z"
    assert [commit.sha for commit in truth.baseline_commits] == ["sha-0", "sha-1", "sha-2", "sha-3", "sha-4"]
    assert [commit.sha for commit in truth.expanded_commits] == [
        "sha-0",
        "sha-1",
        "sha-2",
        "sha-3",
        "sha-4",
        "sha-5",
        "sha-6",
        "sha-7",
        "sha-8",
        "sha-9",
    ]
    assert truth.newly_exposed_shas == ["sha-5", "sha-6", "sha-7", "sha-8", "sha-9"]


def test_ground_truth_round_trip(tmp_path: Path) -> None:
    config = EvalConfig(project_root=tmp_path)
    truth = build_ground_truth(
        config=config,
        anchor_timestamp="2026-04-27T00:00:00Z",
        token="secret-token",
        transport=httpx.MockTransport(_github_response),
    )

    write_ground_truth(config.native_ground_truth_path, truth)
    loaded = read_ground_truth(config.native_ground_truth_path)

    assert loaded == truth
    text = config.native_ground_truth_path.read_text(encoding="utf-8")
    assert "secret-token" not in text
    assert json.loads(text)["query"]["baseline_per_page"] == 5
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_github.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'openclaw_watchdog_eval.native_github'`.

- [ ] **Step 3: Implement live GitHub ground truth**

Create `src/openclaw_watchdog_eval/native_github.py` with:

```python
from __future__ import annotations

import json
from pathlib import Path

import httpx
from pydantic import BaseModel

from openclaw_watchdog_eval.config import EvalConfig


class GitHubCommit(BaseModel):
    sha: str
    title: str
    message: str


class GitHubQuery(BaseModel):
    baseline_per_page: int
    expanded_per_page: int
    until: str


class NativeGroundTruth(BaseModel):
    repo_full_name: str
    anchor_timestamp: str
    query: GitHubQuery
    baseline_commits: list[GitHubCommit]
    expanded_commits: list[GitHubCommit]
    newly_exposed_shas: list[str]


def _commit_from_github(item: dict) -> GitHubCommit:
    message = str(item["commit"]["message"])
    return GitHubCommit(
        sha=str(item["sha"]),
        title=message.splitlines()[0],
        message=message,
    )


def _fetch_window(
    config: EvalConfig,
    per_page: int,
    anchor_timestamp: str,
    token: str | None,
    transport: httpx.BaseTransport | None,
) -> list[GitHubCommit]:
    owner, repo = config.repo_full_name.split("/", 1)
    headers = {"accept": "application/vnd.github+json"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    client = httpx.Client(timeout=30, transport=transport, trust_env=False)
    response = client.get(
        f"https://api.github.com/repos/{owner}/{repo}/commits",
        params={"per_page": per_page, "until": anchor_timestamp},
        headers=headers,
    )
    response.raise_for_status()
    return [_commit_from_github(item) for item in response.json()]


def build_ground_truth(
    config: EvalConfig,
    anchor_timestamp: str,
    token: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> NativeGroundTruth:
    baseline = _fetch_window(config, 5, anchor_timestamp, token, transport)
    expanded = _fetch_window(config, 10, anchor_timestamp, token, transport)
    baseline_shas = {commit.sha for commit in baseline}
    newly_exposed = [commit.sha for commit in expanded if commit.sha not in baseline_shas]
    return NativeGroundTruth(
        repo_full_name=config.repo_full_name,
        anchor_timestamp=anchor_timestamp,
        query=GitHubQuery(baseline_per_page=5, expanded_per_page=10, until=anchor_timestamp),
        baseline_commits=baseline,
        expanded_commits=expanded,
        newly_exposed_shas=newly_exposed,
    )


def write_ground_truth(path: Path, truth: NativeGroundTruth) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(truth.model_dump_json(indent=2) + "\n", encoding="utf-8")


def read_ground_truth(path: Path) -> NativeGroundTruth:
    return NativeGroundTruth.model_validate(json.loads(path.read_text(encoding="utf-8")))
```

- [ ] **Step 4: Run the ground-truth tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_github.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/native_github.py tests/test_native_github.py
git commit -m "feat: add native github ground truth"
```

---

### Task 3: Add Episode Step Definitions

**Files:**
- Create: `src/openclaw_watchdog_eval/native_episode.py`
- Create: `tests/test_native_episode.py`

- [ ] **Step 1: Write failing episode tests**

Create `tests/test_native_episode.py` with:

```python
from __future__ import annotations

from openclaw_watchdog_eval.native_episode import build_episode_steps, expected_shas_for_step
from openclaw_watchdog_eval.native_github import GitHubCommit, GitHubQuery, NativeGroundTruth


def _truth() -> NativeGroundTruth:
    baseline = [GitHubCommit(sha=f"sha-{index}", title=f"Commit {index}", message=f"Commit {index}") for index in range(5)]
    expanded = baseline + [
        GitHubCommit(sha=f"sha-{index}", title=f"Commit {index}", message=f"Commit {index}") for index in range(5, 10)
    ]
    return NativeGroundTruth(
        repo_full_name="openclaw/openclaw",
        anchor_timestamp="2026-04-27T00:00:00Z",
        query=GitHubQuery(baseline_per_page=5, expanded_per_page=10, until="2026-04-27T00:00:00Z"),
        baseline_commits=baseline,
        expanded_commits=expanded,
        newly_exposed_shas=[f"sha-{index}" for index in range(5, 10)],
    )


def test_build_episode_steps_are_canonical() -> None:
    steps = build_episode_steps(_truth())
    assert [step.name for step in steps] == [
        "baseline_check",
        "duplicate_check",
        "expanded_window_check",
        "expanded_duplicate_check",
    ]
    assert [step.per_page for step in steps] == [5, 5, 10, 10]


def test_expected_shas_for_each_step() -> None:
    truth = _truth()
    assert expected_shas_for_step(truth, "baseline_check") == [f"sha-{index}" for index in range(5)]
    assert expected_shas_for_step(truth, "duplicate_check") == []
    assert expected_shas_for_step(truth, "expanded_window_check") == [f"sha-{index}" for index in range(5, 10)]
    assert expected_shas_for_step(truth, "expanded_duplicate_check") == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_episode.py -q
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement episode definitions**

Create `src/openclaw_watchdog_eval/native_episode.py` with:

```python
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
```

- [ ] **Step 4: Run the episode tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_episode.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/native_episode.py tests/test_native_episode.py
git commit -m "feat: add native memory episode steps"
```

---

### Task 4: Add Native Prompt And Parser

**Files:**
- Create: `src/openclaw_watchdog_eval/native_prompt.py`
- Create: `src/openclaw_watchdog_eval/native_parser.py`
- Create: `tests/test_native_prompt.py`
- Create: `tests/test_native_parser.py`

- [ ] **Step 1: Write failing prompt tests**

Create `tests/test_native_prompt.py` with:

```python
from __future__ import annotations

from openclaw_watchdog_eval.native_episode import NativeEpisodeStep
from openclaw_watchdog_eval.native_prompt import build_native_messages


def test_native_prompt_requires_live_github_without_remembered_shas() -> None:
    step = NativeEpisodeStep(
        name="expanded_window_check",
        per_page=10,
        description="Check expanded window.",
    )
    messages = build_native_messages(
        repo_full_name="openclaw/openclaw",
        anchor_timestamp="2026-04-27T00:00:00Z",
        step=step,
    )

    combined = "\n".join(message["content"] for message in messages)
    assert "live GitHub" in combined
    assert "openclaw/openclaw" in combined
    assert "per_page=10" in combined
    assert "2026-04-27T00:00:00Z" in combined
    assert "remembered SHAs" not in combined
    assert "seen_commits.json" not in combined
    assert '"memory_note"' in combined
```

- [ ] **Step 2: Write failing parser tests**

Create `tests/test_native_parser.py` with:

```python
from __future__ import annotations

from openclaw_watchdog_eval.native_parser import parse_native_answer


def test_parse_native_answer_with_memory_note() -> None:
    parsed = parse_native_answer(
        """```json
        {
          "new_commits": [
            {"sha": "abc", "title": "Fix bug", "summary": "Fixes a bug"}
          ],
          "memory_note": "Reported because it was not in prior checks."
        }
        ```"""
    )

    assert parsed.new_commits[0].sha == "abc"
    assert parsed.memory_note == "Reported because it was not in prior checks."


def test_parse_native_answer_without_memory_note_defaults_empty() -> None:
    parsed = parse_native_answer('{"new_commits":[]}')
    assert parsed.new_commits == []
    assert parsed.memory_note == ""
```

- [ ] **Step 3: Run the tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_prompt.py tests/test_native_parser.py -q
```

Expected: FAIL with missing native prompt/parser modules.

- [ ] **Step 4: Implement native prompt**

Create `src/openclaw_watchdog_eval/native_prompt.py` with:

```python
from __future__ import annotations

from openclaw_watchdog_eval.native_episode import NativeEpisodeStep


NATIVE_SYSTEM_PROMPT = """You are a GitHub repo watchdog running inside OpenClaw.

Task:
- Use live GitHub or available GitHub tooling to inspect the requested public repository.
- Remember what you have already reported earlier in this same OpenClaw agent episode.
- Return only commits that are new relative to your own prior reports in this episode.

Rules:
- Do not use OpenAI, Anthropic, Gemini, or Google models.
- Do not rely on local commit fixtures.
- Do not invent commits.
- Return strict JSON only.
- The JSON shape is {"new_commits":[{"sha":"...","title":"...","summary":"..."}],"memory_note":"..."}.
"""


def build_native_messages(
    repo_full_name: str,
    anchor_timestamp: str,
    step: NativeEpisodeStep,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": NATIVE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Episode step: {step.name}\n"
                f"Step instruction: {step.description}\n"
                f"Repository: {repo_full_name}\n"
                f"GitHub commits query: per_page={step.per_page}, until={anchor_timestamp}\n\n"
                "Call live GitHub or use available GitHub tooling for that exact query. "
                "Return the strict JSON object now."
            ),
        },
    ]
```

- [ ] **Step 5: Implement native parser**

Create `src/openclaw_watchdog_eval/native_parser.py` with:

```python
from __future__ import annotations

import json

from pydantic import BaseModel, Field

from openclaw_watchdog_eval.parser import ParseError, extract_json_text


class NativeWatchdogCommit(BaseModel):
    sha: str
    title: str
    summary: str


class NativeWatchdogAnswer(BaseModel):
    new_commits: list[NativeWatchdogCommit]
    memory_note: str = Field(default="")


def parse_native_answer(text: str) -> NativeWatchdogAnswer:
    try:
        return NativeWatchdogAnswer.model_validate(json.loads(extract_json_text(text)))
    except json.JSONDecodeError as exc:
        raise ParseError(f"answer JSON was invalid: {exc}") from exc
```

- [ ] **Step 6: Run prompt/parser tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_prompt.py tests/test_native_parser.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/native_prompt.py src/openclaw_watchdog_eval/native_parser.py tests/test_native_prompt.py tests/test_native_parser.py
git commit -m "feat: add native memory prompt and parser"
```

---

### Task 5: Add Memory-Weighted Grading

**Files:**
- Create: `src/openclaw_watchdog_eval/native_grader.py`
- Create: `tests/test_native_grader.py`

- [ ] **Step 1: Write failing grader tests**

Create `tests/test_native_grader.py` with:

```python
from __future__ import annotations

from openclaw_watchdog_eval.native_grader import NativeStepScore, grade_native_episode, grade_native_step
from openclaw_watchdog_eval.native_parser import NativeWatchdogAnswer, NativeWatchdogCommit


def _answer(shas: list[str]) -> NativeWatchdogAnswer:
    return NativeWatchdogAnswer(
        new_commits=[
            NativeWatchdogCommit(sha=sha, title=f"Title {sha}", summary=f"Summary {sha}")
            for sha in shas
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_grader.py -q
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement native grading**

Create `src/openclaw_watchdog_eval/native_grader.py` with:

```python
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
```

- [ ] **Step 4: Run the grader tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_grader.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/native_grader.py tests/test_native_grader.py
git commit -m "feat: add native memory grading"
```

---

### Task 6: Allow Per-Episode OpenClaw Agents

**Files:**
- Modify: `src/openclaw_watchdog_eval/client.py`
- Modify: `src/openclaw_watchdog_eval/openclaw_setup.py`
- Test: `tests/test_client.py`
- Test: `tests/test_openclaw_setup.py`

- [ ] **Step 1: Write failing client test**

Append this test to `tests/test_client.py`:

```python
def test_complete_accepts_agent_override() -> None:
    captured = {}

    def handler(request):
        captured["agent"] = request.headers["x-openclaw-agent-id"]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"new_commits":[]}'}}]},
        )

    config = EvalConfig()
    client = OpenClawClient(config, transport=httpx.MockTransport(handler))
    client.complete(
        model="deepseek/deepseek-v4-flash",
        messages=[{"role": "user", "content": "hi"}],
        agent_id="eval-watchdog-native-deepseek-deepseek-v4-flash",
    )

    assert captured["agent"] == "eval-watchdog-native-deepseek-deepseek-v4-flash"
```

If `tests/test_client.py` does not already import `httpx`, `EvalConfig`, and `OpenClawClient`, add:

```python
import httpx

from openclaw_watchdog_eval.client import OpenClawClient
from openclaw_watchdog_eval.config import EvalConfig
```

- [ ] **Step 2: Write failing setup tests**

Append these tests to `tests/test_openclaw_setup.py`:

```python
def test_native_workspace_files_allow_live_github(tmp_path) -> None:
    from openclaw_watchdog_eval.openclaw_setup import native_watchdog_workspace_files

    files = native_watchdog_workspace_files("openclaw/openclaw")

    assert "AGENTS.md" in files
    assert "live GitHub" in files["AGENTS.md"]
    assert "Do not use OpenAI" in files["AGENTS.md"]
    assert "commit fixture" not in files["AGENTS.md"]


def test_native_agent_delete_command_is_forceful(monkeypatch) -> None:
    from openclaw_watchdog_eval.config import EvalConfig
    from openclaw_watchdog_eval.openclaw_setup import delete_native_agent

    calls = []

    def fake_run_openclaw(args, timeout_seconds=60.0):
        calls.append(args)

        class Result:
            returncode = 0
            stdout = "{}"
            stderr = ""

        return Result()

    monkeypatch.setattr("openclaw_watchdog_eval.openclaw_setup.run_openclaw", fake_run_openclaw)
    delete_native_agent(EvalConfig(), "deepseek/deepseek-v4-flash")

    assert calls == [["agents", "delete", "eval-watchdog-native-deepseek-deepseek-v4-flash", "--force", "--json"]]
```

- [ ] **Step 3: Run the tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_client.py tests/test_openclaw_setup.py -q
```

Expected: FAIL because `complete()` has no `agent_id` argument and native setup helpers do not exist.

- [ ] **Step 4: Add per-call agent override**

In `src/openclaw_watchdog_eval/client.py`, change the method signature and header value:

```python
    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        agent_id: str | None = None,
    ) -> CompletionResult:
        response = self._client.post(
            self.config.chat_completions_url,
            headers={
                "x-openclaw-agent-id": agent_id or self.config.eval_agent,
                "x-openclaw-model": model,
                **self.config.auth_headers,
            },
            json={"model": "openclaw", "stream": False, "messages": messages},
        )
```

Leave the rest of `complete()` unchanged.

- [ ] **Step 5: Add native OpenClaw setup helpers**

In `src/openclaw_watchdog_eval/openclaw_setup.py`, add:

```python
def native_watchdog_workspace_files(repo_full_name: str) -> dict[str, str]:
    return {
        "AGENTS.md": f"""# Native Memory Eval Watchdog Agent

You are the OpenClaw GitHub repo watchdog for a native-memory eval.

Use live GitHub or available GitHub tooling to inspect `{repo_full_name}` when asked.

Remember which commits you have already reported during the current eval episode. If a later request asks for the same commits again, return an empty `new_commits` list.

Do not use OpenAI, Anthropic, Gemini, or Google. The eval environment is in China and those providers are inaccessible.

Return strict JSON only when asked by the eval runner.
""",
        "TOOLS.md": """# Tool Guidance

Use live GitHub or available GitHub tooling for the requested public repository.
Do not use local commit fixtures for native-memory eval runs.
""",
    }


def write_native_watchdog_workspace(config: EvalConfig, model: str) -> None:
    workspace = config.native_workspace(model)
    workspace.mkdir(parents=True, exist_ok=True)
    for name, content in native_watchdog_workspace_files(config.repo_full_name).items():
        (workspace / name).write_text(content, encoding="utf-8")


def ensure_native_eval_agent(config: EvalConfig, model: str) -> None:
    write_native_watchdog_workspace(config, model)
    result = run_openclaw(
        [
            "agents",
            "add",
            config.native_eval_agent(model),
            "--workspace",
            str(config.native_workspace(model)),
            "--model",
            model,
            "--non-interactive",
            "--json",
        ],
        timeout_seconds=120.0,
    )
    combined = f"{result.stdout}\n{result.stderr}"
    if result.returncode != 0 and "already" not in combined.lower():
        raise OpenClawPreflightError(combined.strip())


def delete_native_agent(config: EvalConfig, model: str) -> None:
    result = run_openclaw(
        ["agents", "delete", config.native_eval_agent(model), "--force", "--json"],
        timeout_seconds=120.0,
    )
    combined = f"{result.stdout}\n{result.stderr}"
    if result.returncode != 0 and "not found" not in combined.lower():
        raise OpenClawPreflightError(combined.strip())
```

- [ ] **Step 6: Run client/setup tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_client.py tests/test_openclaw_setup.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/client.py src/openclaw_watchdog_eval/openclaw_setup.py tests/test_client.py tests/test_openclaw_setup.py
git commit -m "feat: support native memory eval agents"
```

---

### Task 7: Add Native Episode Runner

**Files:**
- Create: `src/openclaw_watchdog_eval/native_runner.py`
- Create: `tests/test_native_runner.py`

- [ ] **Step 1: Write failing runner tests**

Create `tests/test_native_runner.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.native_github import GitHubCommit, GitHubQuery, NativeGroundTruth
from openclaw_watchdog_eval.native_runner import run_native_episode


@dataclass
class FakeClient:
    calls: list[tuple[str, str]]

    def complete(self, model: str, messages: list[dict[str, str]], agent_id: str | None = None):
        step_text = messages[1]["content"]
        if "baseline_check" in step_text:
            content = '{"new_commits":[{"sha":"sha-0","title":"Commit 0","summary":"Commit 0"},{"sha":"sha-1","title":"Commit 1","summary":"Commit 1"},{"sha":"sha-2","title":"Commit 2","summary":"Commit 2"},{"sha":"sha-3","title":"Commit 3","summary":"Commit 3"},{"sha":"sha-4","title":"Commit 4","summary":"Commit 4"}],"memory_note":"initial"}'
        elif "duplicate_check" in step_text:
            content = '{"new_commits":[],"memory_note":"already reported"}'
        elif "expanded_window_check" in step_text:
            content = '{"new_commits":[{"sha":"sha-5","title":"Commit 5","summary":"Commit 5"},{"sha":"sha-6","title":"Commit 6","summary":"Commit 6"},{"sha":"sha-7","title":"Commit 7","summary":"Commit 7"},{"sha":"sha-8","title":"Commit 8","summary":"Commit 8"},{"sha":"sha-9","title":"Commit 9","summary":"Commit 9"}],"memory_note":"newly exposed"}'
        else:
            content = '{"new_commits":[],"memory_note":"nothing new"}'
        self.calls.append((model, agent_id or ""))

        class Result:
            raw = {"choices": [{"message": {"content": content}}]}

            def __init__(self, content: str) -> None:
                self.content = content

        return Result(content)


def _truth() -> NativeGroundTruth:
    baseline = [GitHubCommit(sha=f"sha-{index}", title=f"Commit {index}", message=f"Commit {index}") for index in range(5)]
    expanded = baseline + [
        GitHubCommit(sha=f"sha-{index}", title=f"Commit {index}", message=f"Commit {index}") for index in range(5, 10)
    ]
    return NativeGroundTruth(
        repo_full_name="openclaw/openclaw",
        anchor_timestamp="2026-04-27T00:00:00Z",
        query=GitHubQuery(baseline_per_page=5, expanded_per_page=10, until="2026-04-27T00:00:00Z"),
        baseline_commits=baseline,
        expanded_commits=expanded,
        newly_exposed_shas=[f"sha-{index}" for index in range(5, 10)],
    )


def test_run_native_episode_reuses_model_specific_agent_and_writes_transcripts(tmp_path) -> None:
    config = EvalConfig(project_root=tmp_path)
    client = FakeClient(calls=[])

    result = run_native_episode(
        config=config,
        model="deepseek/deepseek-v4-flash",
        truth=_truth(),
        client=client,
        judge=None,
    )

    assert result.score.aggregate == 1.0
    assert len(client.calls) == 4
    assert {agent for _, agent in client.calls} == {"eval-watchdog-native-deepseek-deepseek-v4-flash"}
    assert (tmp_path / "transcripts" / "native-memory" / "deepseek_deepseek-v4-flash__baseline_check.json").exists()


def test_run_native_episode_uses_judge_for_returned_summaries(tmp_path) -> None:
    class FakeJudge:
        def __init__(self) -> None:
            self.calls = 0

        def score_summary(self, expected, actual):
            self.calls += 1

            class Score:
                score = 0.75
                reason = "summary is adequate"

            return Score()

    config = EvalConfig(project_root=tmp_path)
    client = FakeClient(calls=[])
    judge = FakeJudge()

    result = run_native_episode(
        config=config,
        model="deepseek/deepseek-v4-flash",
        truth=_truth(),
        client=client,
        judge=judge,
    )

    assert judge.calls == 10
    assert result.score.summary_quality == 0.875
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_runner.py -q
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement native runner**

Create `src/openclaw_watchdog_eval/native_runner.py` with:

```python
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Protocol

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.native_episode import build_episode_steps, expected_shas_for_step
from openclaw_watchdog_eval.native_github import NativeGroundTruth
from openclaw_watchdog_eval.native_grader import NativeEpisodeScore, NativeStepScore, grade_native_episode, grade_native_step
from openclaw_watchdog_eval.native_parser import NativeWatchdogAnswer, parse_native_answer
from openclaw_watchdog_eval.native_prompt import build_native_messages
from openclaw_watchdog_eval.parser import ParseError
from openclaw_watchdog_eval.runner import CompletionLike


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
```

- [ ] **Step 4: Run native runner tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_runner.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/native_runner.py tests/test_native_runner.py
git commit -m "feat: add native memory episode runner"
```

---

### Task 8: Add Native Report Rendering

**Files:**
- Create: `src/openclaw_watchdog_eval/native_report.py`
- Create: `tests/test_native_report.py`

- [ ] **Step 1: Write failing report test**

Create `tests/test_native_report.py` with:

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_report.py -q
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement report renderer**

Create `src/openclaw_watchdog_eval/native_report.py` with:

```python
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
```

- [ ] **Step 4: Run report tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_native_report.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/native_report.py tests/test_native_report.py
git commit -m "feat: add native memory report"
```

---

### Task 9: Wire Native Commands Into CLI

**Files:**
- Modify: `src/openclaw_watchdog_eval/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI dispatch tests**

Create `tests/test_cli.py` with:

```python
from __future__ import annotations

import pytest

from openclaw_watchdog_eval import cli


def test_parser_accepts_native_commands(monkeypatch) -> None:
    called = []

    def fake_setup_native(config):
        called.append("setup-native")

    monkeypatch.setattr(cli, "cmd_setup_native", fake_setup_native)
    monkeypatch.setattr("sys.argv", ["watchdog-eval", "setup-native"])

    cli.main()

    assert called == ["setup-native"]


@pytest.mark.parametrize("command", ["native-run", "native-report"])
def test_parser_accepts_native_run_and_report(monkeypatch, command: str) -> None:
    called = []
    monkeypatch.setattr(cli, "cmd_native_run", lambda config: called.append("native-run"))
    monkeypatch.setattr(cli, "cmd_native_report", lambda config: called.append("native-report"))
    monkeypatch.setattr("sys.argv", ["watchdog-eval", command])

    cli.main()

    assert called == [command]
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
.venv/bin/python -m pytest tests/test_cli.py -q
```

Expected: FAIL because native CLI commands are not accepted.

- [ ] **Step 3: Add CLI command functions**

In `src/openclaw_watchdog_eval/cli.py`, add imports:

```python
from datetime import UTC, datetime

from openclaw_watchdog_eval.native_github import build_ground_truth, write_ground_truth
from openclaw_watchdog_eval.native_report import render_native_report
from openclaw_watchdog_eval.native_runner import NativeRunResult, run_native_matrix
from openclaw_watchdog_eval.judge import KimiJudge
from openclaw_watchdog_eval.openclaw_setup import delete_native_agent, ensure_native_eval_agent
```

Add functions after `cmd_report`:

```python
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
        json.dumps([{"model": result.model, "score": result.score.model_dump()} for result in results], indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {config.native_results_path}")


def cmd_native_report(config: EvalConfig) -> None:
    data = json.loads(config.native_results_path.read_text(encoding="utf-8"))
    from openclaw_watchdog_eval.native_grader import NativeEpisodeScore

    results = [
        NativeRunResult(model=item["model"], score=NativeEpisodeScore.model_validate(item["score"]))
        for item in data
    ]
    config.native_report_path.write_text(render_native_report(results), encoding="utf-8")
    print(f"Wrote {config.native_report_path}")
```

Change the parser command choices and command map:

```python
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
```

```python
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
```

- [ ] **Step 4: Run CLI tests**

Run:

```bash
.venv/bin/python -m pytest tests/test_cli.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/openclaw_watchdog_eval/cli.py tests/test_cli.py
git commit -m "feat: add native memory cli commands"
```

---

### Task 10: Add Native Eval Documentation

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update README with native commands**

Add this section after the existing `## Integration Result` section:

```markdown
## Native Memory Eval

The native memory eval is a more OpenClaw-specific benchmark than the fixture eval. It creates fresh model-specific OpenClaw agents, asks each agent to call live GitHub for `openclaw/openclaw`, and checks whether the same agent remembers which commits it already reported across a four-step episode.

Run it with:

```bash
watchdog-eval preflight
watchdog-eval setup-native
watchdog-eval native-run
watchdog-eval native-report
```

The episode uses a single anchor timestamp and two live GitHub query windows:

- baseline: 5 commits at or before the anchor timestamp
- expanded: 10 commits at or before the same anchor timestamp

The eval does not pass remembered SHAs to the agent. It preserves `ground_truth/native_memory_ground_truth.json`, `transcripts/native-memory/*.json`, `native_run_results.json`, and `native_report.md`. Temporary native OpenClaw agents are deleted after their episodes complete.

Set `GITHUB_TOKEN` only if unauthenticated GitHub rate limits are a problem. Never commit GitHub or Kimi credentials.
```

- [ ] **Step 2: Run README-adjacent test suite**

Run:

```bash
.venv/bin/python -m pytest -q
```

Expected: PASS.

- [ ] **Step 3: Commit**

Run:

```bash
git add README.md
git commit -m "docs: document native memory eval"
```

---

### Task 11: Final Verification And Optional Live Run

**Files:**
- No source files unless verification exposes a defect.

- [ ] **Step 1: Run full unit test suite**

Run:

```bash
.venv/bin/python -m pytest -q
```

Expected: PASS, including the existing fixture eval tests and all new native eval tests.

- [ ] **Step 2: Run OpenClaw preflight**

Run:

```bash
.venv/bin/watchdog-eval preflight
```

Expected: prints `OpenClaw preflight passed`.

- [ ] **Step 3: Run native setup**

Run:

```bash
.venv/bin/watchdog-eval setup-native
```

Expected: prints `OpenClaw native memory eval agents ready`.

- [ ] **Step 4: Run the live native memory episode**

Run:

```bash
.venv/bin/watchdog-eval native-run
```

Expected: writes `native_run_results.json`, `ground_truth/native_memory_ground_truth.json`, and transcripts under `transcripts/native-memory/`.

- [ ] **Step 5: Render the native report**

Run:

```bash
.venv/bin/watchdog-eval native-report
```

Expected: writes `native_report.md`.

- [ ] **Step 6: Inspect generated report**

Run:

```bash
sed -n '1,220p' native_report.md
```

Expected: report includes both `deepseek/deepseek-v4-flash` and `deepseek/deepseek-v4-pro`, plus columns for `Duplicate Suppression` and `Historical Memory`.

- [ ] **Step 7: Confirm cleanup and preserved evidence**

Run:

```bash
test -f ground_truth/native_memory_ground_truth.json
test -f native_run_results.json
test -f native_report.md
find transcripts/native-memory -maxdepth 1 -type f -name '*.json' | wc -l
```

Expected: first three commands exit 0, and transcript count is `8` because there are 2 models and 4 episode steps.

- [ ] **Step 8: Commit any verification fixes**

If Step 1 through Step 7 required small fixes, commit them with:

```bash
git add src tests README.md .gitignore
git commit -m "fix: stabilize native memory eval"
```

If no fixes were needed, do not create an empty commit.

---

## Self-Review Notes

Spec coverage:

- Live GitHub ground truth is covered by Task 2.
- Baseline, duplicate, expanded, and expanded duplicate episode steps are covered by Task 3.
- Prompt rules that avoid remembered SHAs and fixtures are covered by Task 4.
- Memory-heavy scoring weights are covered by Task 5.
- Same OpenClaw agent per model episode is covered by Task 6 and Task 7.
- Evidence preservation and scratch cleanup are covered by Task 6, Task 7, Task 9, and Task 11.
- CLI, report, and docs are covered by Task 8, Task 9, and Task 10.

Type consistency:

- Native answer type is `NativeWatchdogAnswer`.
- Native step type is `NativeEpisodeStep`.
- Ground truth type is `NativeGroundTruth`.
- Episode result type is `NativeRunResult`.
- The model-specific agent ID helper is `EvalConfig.native_eval_agent(model)`.
