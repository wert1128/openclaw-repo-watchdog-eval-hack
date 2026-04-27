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
