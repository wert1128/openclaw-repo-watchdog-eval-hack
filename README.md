# OpenClaw Native Memory Watchdog Eval

This project evaluates whether OpenClaw agents can remember previously reported GitHub commits across repeated live checks.

The eval compares:

- `deepseek/deepseek-v4-flash`
- `deepseek/deepseek-v4-pro`

The environment is in China, so OpenAI, Anthropic, Gemini, and Google models are treated as unavailable even if they appear in OpenClaw config.

## What It Tests

The native memory eval creates fresh model-specific OpenClaw agents, asks each agent to call live GitHub for `openclaw/openclaw`, and checks whether the same agent remembers which commits it already reported across a four-step episode.

The episode uses one anchor timestamp and two live GitHub query windows:

- baseline: 5 commits at or before the anchor timestamp
- expanded: 10 commits at or before the same anchor timestamp

The harness does not pass remembered SHAs to the agent. Memory is evaluated through the same OpenClaw agent/workspace episode.

## Commands

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
watchdog-eval preflight
watchdog-eval setup-native
watchdog-eval native-run
watchdog-eval native-report
pytest -q
```

## Required Services

The OpenClaw Gateway must be live at `http://127.0.0.1:18789`.

The OpenAI-compatible chat-completions endpoint must be enabled:

```bash
openclaw config set gateway.http.endpoints.chatCompletions.enabled true --strict-json
openclaw gateway restart
```

Both DeepSeek models must be configured and smoke-testable:

```bash
openclaw models list
openclaw models list --all --provider deepseek --json
```

If `deepseek/deepseek-v4-pro` is available in the catalog but not configured, configure it before running the matrix:

```bash
openclaw config set 'agents.defaults.models["deepseek/deepseek-v4-pro"]' '{"alias":"DeepSeek-Pro"}' --strict-json
```

## Secrets

Summary quality is judged by Kimi/Moonshot, not by either DeepSeek model under test.

Set the key in your shell before running the eval:

```bash
export KIMI_API_KEY="..."
```

Set `GITHUB_TOKEN` only if unauthenticated GitHub rate limits are a problem.

Do not put literal API keys or tokens in source files, `.env` files, transcripts, reports, README examples, or git commits. If a key was shared in chat, rotate it after local runs.

## Artifacts

The native run writes:

- `ground_truth/native_memory_ground_truth.json`
- `transcripts/native-memory/*.json`
- `native_run_results.json`
- `native_report.md`

Temporary native OpenClaw agents and workspaces are recreated by `watchdog-eval setup-native` so stale agent memory does not contaminate future runs.
