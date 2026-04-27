from __future__ import annotations

import pytest

from openclaw_watchdog_eval import cli


def test_parser_accepts_native_commands(monkeypatch) -> None:
    called = []

    def fake_setup_native(config):
        called.append("setup-native")

    monkeypatch.setattr(cli, "cmd_setup_native", fake_setup_native)
    monkeypatch.setattr("sys.argv", ["watchdog-eval", "setup-native"])

    cli.main()

    assert called == ["setup-native"]


@pytest.mark.parametrize("command", ["native-run", "native-report"])
def test_parser_accepts_native_run_and_report(monkeypatch, command: str) -> None:
    called = []
    monkeypatch.setattr(cli, "cmd_native_run", lambda config: called.append("native-run"))
    monkeypatch.setattr(cli, "cmd_native_report", lambda config: called.append("native-report"))
    monkeypatch.setattr("sys.argv", ["watchdog-eval", command])

    cli.main()

    assert called == [command]
