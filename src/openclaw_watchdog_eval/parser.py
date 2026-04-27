from __future__ import annotations

import json
import re

from pydantic import BaseModel


class ParseError(ValueError):
    pass


class WatchdogCommit(BaseModel):
    sha: str
    title: str
    summary: str


class WatchdogAnswer(BaseModel):
    new_commits: list[WatchdogCommit]


def strip_thinking(text: str) -> str:
    return re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def extract_json_text(text: str) -> str:
    cleaned = strip_thinking(text)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ParseError("answer did not contain a JSON object")
    return cleaned[start : end + 1]


def parse_watchdog_answer(text: str) -> WatchdogAnswer:
    try:
        return WatchdogAnswer.model_validate(json.loads(extract_json_text(text)))
    except json.JSONDecodeError as exc:
        raise ParseError(f"answer JSON was invalid: {exc}") from exc
