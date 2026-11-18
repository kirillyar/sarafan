import runpy
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sarafan.cli import app

runner = CliRunner()

USAGE_ERROR = 2

COMMANDS = ["init", "prefilter", "episodes", "topics", "cards", "publish", "stats"]


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output
    for command in COMMANDS:
        assert command in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_stub_command_reports_not_implemented(command: str, tmp_path: Path) -> None:
    result = runner.invoke(app, [command, str(tmp_path / "result.json")])
    assert result.exit_code == 1
    assert f"sarafan {command}: not implemented yet" in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_command_requires_export_path(command: str) -> None:
    result = runner.invoke(app, [command])
    assert result.exit_code == USAGE_ERROR


def test_module_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["sarafan", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("sarafan", run_name="__main__")
    assert exc_info.value.code == 0
