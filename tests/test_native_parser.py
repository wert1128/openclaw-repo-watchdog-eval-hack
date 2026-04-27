from __future__ import annotations

from openclaw_watchdog_eval.native_parser import parse_native_answer


def test_parse_native_answer_with_memory_note() -> None:
    parsed = parse_native_answer(
        """```json
        {
          "new_commits": [
            {"sha": "abc", "title": "Fix bug", "summary": "Fixes a bug"}
          ],
          "memory_note": "Reported because it was not in prior checks."
        }
        ```"""
    )

    assert parsed.new_commits[0].sha == "abc"
    assert parsed.memory_note == "Reported because it was not in prior checks."


def test_parse_native_answer_without_memory_note_defaults_empty() -> None:
    parsed = parse_native_answer('{"new_commits":[]}')
    assert parsed.new_commits == []
    assert parsed.memory_note == ""
