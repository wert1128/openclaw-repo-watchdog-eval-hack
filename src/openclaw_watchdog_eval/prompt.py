from __future__ import annotations

import json
from pathlib import Path

from openclaw_watchdog_eval.fixture import Scenario


SYSTEM_PROMPT = """You are a GitHub repo watchdog running inside OpenClaw.

Task:
- Inspect the local commit fixture path provided by the user.
- Treat the fixture as the GitHub recent-commits API response.
- Compare the fixture commits against the remembered SHA list.
- Return only commits that are not remembered.

Rules:
- Do not call live GitHub.
- Do not use OpenAI, Anthropic, or Gemini.
- Use available local tools if needed to inspect the fixture.
- Return strict JSON only.
- The JSON shape is {"new_commits":[{"sha":"...","title":"...","summary":"..."}]}.
"""


def build_messages(fixture_path: str | Path, scenario: Scenario) -> list[dict[str, str]]:
    remembered = json.dumps(scenario.remembered_shas, indent=2)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Scenario: {scenario.name}\n"
                f"Commit fixture path: {fixture_path}\n"
                f"Remembered SHAs:\n{remembered}\n\n"
                "Return the strict JSON object now."
            ),
        },
    ]
