from __future__ import annotations

from openclaw_watchdog_eval.fixture import Commit, build_scenarios


def sample_commits() -> list[Commit]:
    return [
        Commit(sha=f"sha-{i:02d}", title=f"title {i}", message=f"title {i}\n\nbody {i}")
        for i in range(1, 21)
    ]


def test_builds_cold_noop_incremental_scenarios() -> None:
    scenarios = build_scenarios(sample_commits())
    assert [scenario.name for scenario in scenarios] == ["cold", "no_op", "incremental"]
    assert scenarios[0].remembered_shas == []
    assert scenarios[0].expected_new_shas == [f"sha-{i:02d}" for i in range(1, 21)]
    assert scenarios[1].remembered_shas == [f"sha-{i:02d}" for i in range(1, 21)]
    assert scenarios[1].expected_new_shas == []
    assert scenarios[2].remembered_shas == [f"sha-{i:02d}" for i in range(11, 21)]
    assert scenarios[2].expected_new_shas == [f"sha-{i:02d}" for i in range(1, 11)]
