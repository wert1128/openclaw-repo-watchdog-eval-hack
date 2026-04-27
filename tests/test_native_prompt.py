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
