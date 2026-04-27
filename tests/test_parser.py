from __future__ import annotations

from openclaw_watchdog_eval.parser import parse_watchdog_answer


def test_parse_json_inside_markdown_after_thinking() -> None:
    answer = """<thinking>private reasoning</thinking>
```json
{"new_commits":[{"sha":"abc","title":"Fix bug","summary":"Fixes bug"}]}
```"""
    parsed = parse_watchdog_answer(answer)
    assert parsed.new_commits[0].sha == "abc"
