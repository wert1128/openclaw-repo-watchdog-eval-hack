from __future__ import annotations

from dataclasses import dataclass

from openclaw_watchdog_eval.config import EvalConfig
from openclaw_watchdog_eval.fixture import Commit, Scenario
from openclaw_watchdog_eval.runner import run_matrix


@dataclass
class FakeClient:
    calls: list[str]

    def complete(self, model: str, messages: list[dict[str, str]]):
        self.calls.append(model)

        class Result:
            content = '{"new_commits":[{"sha":"new","title":"Fix bug","summary":"Fix bug"}]}'
            raw = {"choices": [{"message": {"content": content}}]}

        return Result()


def test_run_matrix_calls_both_models(tmp_path) -> None:
    config = EvalConfig(project_root=tmp_path)
    fixture_path = tmp_path / "fixtures" / "openclaw_commits.json"
    fixture_path.parent.mkdir()
    fixture_path.write_text("[]", encoding="utf-8")
    scenario = Scenario(
        name="cold",
        remembered_shas=[],
        expected_new_shas=["new"],
        commits=[Commit(sha="new", title="Fix bug", message="Fix bug")],
    )
    client = FakeClient(calls=[])
    results = run_matrix(config, [scenario], client)
    assert client.calls == ["deepseek/deepseek-v4-flash", "deepseek/deepseek-v4-pro"]
    assert len(results) == 2
    assert (tmp_path / "transcripts" / "cold__deepseek_deepseek-v4-flash.json").exists()


def test_report_markdown_contains_model_rows() -> None:
    from openclaw_watchdog_eval.grader import Score
    from openclaw_watchdog_eval.report import render_report
    from openclaw_watchdog_eval.runner import RunResult

    report = render_report(
        [
            RunResult(
                model="deepseek/deepseek-v4-flash",
                scenario="cold",
                score=Score(
                    coverage=1,
                    dedup_correctness=1,
                    tool_efficiency=1,
                    summary_quality=1,
                    aggregate=1,
                    false_positive_shas=[],
                    missing_shas=[],
                    judge_reasons={},
                ),
                parse_error=None,
                elapsed_seconds=1.25,
            )
        ]
    )
    assert "| deepseek/deepseek-v4-flash | cold | 1.000 |" in report
