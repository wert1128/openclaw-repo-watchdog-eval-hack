# OpenClaw Repo Watchdog Eval

This project evaluates a GitHub repo-watchdog task through local OpenClaw.

The eval compares:

- `deepseek/deepseek-v4-flash`
- `deepseek/deepseek-v4-pro`

The environment is in China, so OpenAI, Anthropic, and Gemini models are treated as unavailable even if they appear in OpenClaw config.

## Flow

1. Preflight the local OpenClaw CLI, Gateway, and DeepSeek model configuration.
2. Set up an OpenClaw eval agent workspace named `eval-watchdog`.
3. Generate or load a deterministic commit fixture.
4. Generate cold, no-op, and incremental memory scenarios.
5. Run each scenario against both DeepSeek models through OpenClaw.
6. Grade deterministic behavior, use Kimi/Moonshot for summary quality, and generate `report.md`.

## Commands

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
watchdog-eval preflight
watchdog-eval setup-openclaw
watchdog-eval setup-fixture
watchdog-eval run
watchdog-eval report
pytest -q
```

## Judge Model

Summary quality is judged by Kimi/Moonshot, not by either DeepSeek model under test.

Set the key in your shell before running the eval:

```bash
export KIMI_API_KEY="..."
```

Do not put the literal key in source files, `.env` files, transcripts, reports, README examples, or git commits. If the key was shared in a chat transcript, rotate it after the local run.

## OpenClaw Requirements

The Gateway must be live at `http://127.0.0.1:18789`.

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

## Eval Agent Workspace

`watchdog-eval setup-openclaw` writes an isolated OpenClaw workspace under `openclaw-workspace/` and creates an `eval-watchdog` agent pointing at that workspace.

The workspace tells OpenClaw to behave as a GitHub repo watchdog and to read the deterministic commit fixture from disk instead of calling live GitHub during eval runs.

## Integration Result

The latest local run writes:

- `run_results.json`
- `report.md`
- `transcripts/*.json`

The report compares `deepseek/deepseek-v4-flash` and `deepseek/deepseek-v4-pro` across cold, no-op, and incremental scenarios. Summary quality is judged by `moonshot/kimi-k2.6` through `KIMI_API_KEY`; the literal API key is never written to disk.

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
