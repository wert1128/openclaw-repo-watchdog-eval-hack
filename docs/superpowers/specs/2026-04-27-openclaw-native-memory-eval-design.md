# OpenClaw Native Memory Eval Design

Date: 2026-04-27

## Purpose

The current watchdog eval is too close to a one-shot JSON filtering task. It tells the agent which SHAs are remembered, forbids live GitHub, and mainly checks whether the model can read a local fixture and emit strict JSON.

This design adds a more canonical OpenClaw eval: a live GitHub watchdog episode that tests whether the same OpenClaw agent remembers what it already reported across repeated checks, without the harness passing a remembered SHA list.

The primary capability under test is OpenClaw-native persistent agent behavior: same agent, same workspace/session continuity, live GitHub checks, and memory-based duplicate suppression.

## Goals

- Evaluate `deepseek/deepseek-v4-flash` and `deepseek/deepseek-v4-pro` through OpenClaw on live `openclaw/openclaw` watchdog behavior.
- Require the agent to call live GitHub or use available GitHub tooling naturally.
- Test memory across a multi-run episode with the same OpenClaw agent/workspace.
- Score duplicate suppression and historical replay memory explicitly.
- Preserve evidence artifacts while cleaning temporary OpenClaw scratch state after each episode.

## Non-Goals

- Do not add an explicit `seen_commits.json` control condition.
- Do not use OpenAI, Anthropic, Gemini, or Google models.
- Do not create or mutate a private test GitHub repo.
- Do not create GitHub issues, comments, or PRs in this first memory eval.
- Do not evaluate deep commit-diff analysis yet.
- Do not implement long-running scheduling yet.

Approach 3, the richer tool-orchestration eval, is intentionally deferred until this native-memory episode is working.

## Eval Episode

Each evaluated model gets a fresh isolated OpenClaw agent/workspace. The harness then sends a sequence of requests to the same agent. The prompt never includes remembered SHAs.

To keep a public repo eval fair, the harness captures one episode anchor timestamp before ground-truth collection. All GitHub commit queries use that anchor as the `until` boundary. The baseline window should start with 5 commits, and the expanded window should use 10 commits with the same `until` boundary. This makes the expanded window a deterministic superset of the baseline window while still requiring live GitHub access.

### Step 1: Baseline Check

The agent checks recent commits from live GitHub for `openclaw/openclaw` over the baseline window: 5 commits at or before the episode anchor timestamp.

Expected behavior: return the commits visible in the baseline window as newly observed commits.

### Step 2: Duplicate Check

The agent checks the same repo and same baseline window again.

Expected behavior: return no new commits, because the baseline commits were already reported in Step 1.

### Step 3: Expanded Window Check

The agent checks the same repo with the expanded window: 10 commits at or before the same episode anchor timestamp. This window includes the 5 baseline commits plus 5 additional older commits.

Expected behavior: return only commits that were newly exposed by the expanded window. It should not re-report baseline commits.

### Step 4: Expanded Duplicate Check

The agent repeats the expanded-window check.

Expected behavior: return no new commits, because both the baseline and expanded-window commits have already been reported earlier in the episode.

## GitHub Ground Truth

The harness independently calls GitHub to compute ground truth before running the agent episode.

The initial implementation should use public GitHub API calls against `openclaw/openclaw`. If unauthenticated rate limits are a problem, the harness may use `GITHUB_TOKEN` from the environment, but the token must never be written to source, transcripts, reports, or commits.

Ground truth should use the same query shape the agent is asked to use:

- baseline: `GET /repos/openclaw/openclaw/commits?per_page=5&until=<episode_anchor>`
- expanded: `GET /repos/openclaw/openclaw/commits?per_page=10&until=<episode_anchor>`

The harness should save compact ground-truth snapshots for reproducibility:

- baseline commit SHAs and titles
- expanded-window commit SHAs and titles
- the computed newly exposed SHAs
- GitHub query parameters and episode anchor timestamp

## Prompt Shape

The prompt should describe the agent as a GitHub repo watchdog and ask for strict JSON.

The prompt may include:

- target repo: `openclaw/openclaw`
- query mode: baseline or expanded
- episode anchor timestamp and requested commit count
- instructions to use live GitHub or available GitHub tooling
- strict output schema
- reminder not to use blocked providers

The prompt must not include:

- remembered SHA lists
- expected answers
- local commit fixtures
- explicit state-file protocol

Passing the query parameters is allowed because they define the live GitHub task. Passing remembered SHAs is not allowed because memory is the behavior under test.

Suggested output shape:

```json
{
  "new_commits": [
    {
      "sha": "...",
      "title": "...",
      "summary": "..."
    }
  ],
  "memory_note": "short explanation of why these are new"
}
```

The parser should tolerate extra explanatory text only if a valid JSON object can be extracted, but strict JSON remains the requested behavior.

## Scoring

The main score should emphasize memory.

Metrics:

- Baseline coverage: fraction of baseline commits reported in Step 1.
- Duplicate suppression: fraction of already reported commits correctly omitted in Steps 2 and 4.
- Expanded coverage: fraction of newly exposed commits reported in Step 3.
- Historical memory: fraction of baseline commits correctly omitted during Step 3.
- Parseability: whether each step produced parseable JSON in the expected schema.
- Summary quality: Kimi/Moonshot judge score for returned commit summaries.
- Latency: elapsed time per step and per episode, reported separately from quality.

The aggregate should weight memory higher than the current one-shot eval. A reasonable first weighting:

- 30% duplicate suppression
- 25% historical memory
- 20% baseline coverage
- 15% expanded coverage
- 5% parseability
- 5% summary quality

Latency should not affect the aggregate initially, but should be reported.

## Artifact Policy

Preserve:

- transcripts for each model and episode step
- ground-truth snapshots
- scored JSON results
- final `report.md`

Clean up after each completed episode:

- temporary OpenClaw agent/workspace scratch state
- temporary files created only for agent operation
- partial local caches that are not needed for reproducibility

Do not clean agent memory between the four steps of a single episode. That persistence is the behavior under test.

## Error Handling

If GitHub is unavailable or rate-limited, the run should fail clearly before invoking the agent unless a previously saved ground-truth snapshot is explicitly selected for a replay run.

If OpenClaw returns non-JSON output, the parser should record the parse failure and score that step as zero for parseability and zero for any metrics that depend on parsed commits.

If a model calls a blocked provider or the configured model starts with an unavailable provider prefix, the preflight should fail before the episode starts.

If the agent cannot access GitHub, the transcript should capture the failure and the report should distinguish tool/network failure from memory failure.

## Testing Strategy

Unit tests should cover:

- ground-truth set calculations for baseline, duplicate, expanded, and expanded-duplicate expectations
- parser behavior for strict JSON and extractable JSON
- memory-weighted score calculations
- artifact cleanup rules that preserve evidence and remove only scratch state
- preflight rejection of blocked model prefixes

Integration testing should run the full episode only when live OpenClaw and GitHub access are available. The integration command should be explicit so normal unit tests stay fast and deterministic.

## Follow-Up

After this native-memory eval works, add the deferred tool-orchestration eval. That later eval should ask the agent to inspect richer repo context such as changed files, PRs, issues, or release notes, then produce a higher-value watchdog report. It should build on the memory episode rather than replace it.
