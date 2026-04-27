from __future__ import annotations

import json

from pydantic import BaseModel, Field

from openclaw_watchdog_eval.parser import ParseError, extract_json_text


class NativeWatchdogCommit(BaseModel):
    sha: str
    title: str
    summary: str


class NativeWatchdogAnswer(BaseModel):
    new_commits: list[NativeWatchdogCommit]
    memory_note: str = Field(default="")


def parse_native_answer(text: str) -> NativeWatchdogAnswer:
    try:
        return NativeWatchdogAnswer.model_validate(json.loads(extract_json_text(text)))
    except json.JSONDecodeError as exc:
        raise ParseError(f"answer JSON was invalid: {exc}") from exc
