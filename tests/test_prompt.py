from __future__ import annotations

from openclaw_watchdog_eval.fixture import Commit, Scenario
from openclaw_watchdog_eval.prompt import build_messages


def test_prompt_contains_watchdog_contract_and_memory() -> None:
    scenario = Scenario(
        name="incremental",
        remembered_shas=["old"],
        expected_new_shas=["new"],
        commits=[Commit(sha="new", title="Add feature", message="Add feature\n\nBody")],
    )
    messages = build_messages("fixtures/openclaw_commits.json", scenario)
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "GitHub repo watchdog" in system
    assert "strict JSON" in system
    assert "fixtures/openclaw_commits.json" in user
    assert "old" in user
