"""Stage inputs must agree before a command reads upstream results."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.config import TopicSpec, load_config, write_config
from sarafan.workspace import config_path_for, init_workspace, open_workspace
from tests.conftest import ExportFactory
from tests.test_cards import CHAT, CardProvider, said


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> CardProvider:
    fake = CardProvider()
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda _: fake)
    monkeypatch.setattr("sarafan.cli.offline_provider", lambda _: fake)
    return fake


def _set_config(export: Path, **changes: object) -> None:
    path = config_path_for(export)
    write_config(path, load_config(path).model_copy(update=changes))


@pytest.mark.parametrize("changed", ["export", "bots", "window_size", "topics"])
def test_refuses_to_skip_changed_upstream_stage(
    make_export: ExportFactory, tmp_path: Path, provider: CardProvider, changed: str
) -> None:
    export = make_export("chat", messages=CHAT)
    init_workspace(export)
    _set_config(export, topics=[TopicSpec(title="Engine")])
    runner = CliRunner()
    for stage in ("prefilter", "windows", "cards"):
        result = runner.invoke(app, [stage, str(export)])
        assert result.exit_code == 0, result.output
    if changed == "export":
        make_export("chat", messages=[*CHAT, said(101, "One more message")])
        commands = ["windows", "cards", "dedup", "publish"]
        stale = "prefilter"
    elif changed == "bots":
        _set_config(export, bots=["user99"])
        commands = ["windows", "cards", "publish"]
        stale = "prefilter"
    elif changed == "window_size":
        _set_config(export, window_size=50)
        commands = ["cards", "dedup", "publish"]
        stale = "windows"
    else:
        _set_config(export, topics=[TopicSpec(title="Other")])
        commands = ["dedup", "publish"]
        stale = "cards"

    paid = len(provider.requests)
    out = tmp_path / "docs"
    for command in commands:
        options = ["--to-dir", str(out), "--partial"] if command == "publish" else []
        result = runner.invoke(app, [command, str(export), *options])
        assert result.exit_code == 1, result.output
        assert f"run `sarafan {stale}`" in result.output
    assert len(provider.requests) == paid
    assert not out.exists()


def test_adopting_an_older_database_reuses_paid_window_results(
    make_export: ExportFactory, provider: CardProvider
) -> None:
    export = make_export("chat", messages=CHAT)
    init_workspace(export)
    _set_config(export, topics=[TopicSpec(title="Engine")])
    runner = CliRunner()
    for stage in ("prefilter", "windows", "cards"):
        result = runner.invoke(app, [stage, str(export)])
        assert result.exit_code == 0, result.output
    with open_workspace(export).open_store() as store:
        store.conn.execute("DELETE FROM stage_inputs")
        store.conn.commit()
    provider.requests.clear()
    for stage in ("prefilter", "windows", "cards"):
        result = runner.invoke(app, [stage, str(export)])
        assert result.exit_code == 0, result.output
    assert provider.requests == []


def test_run_stops_for_topics_and_budget_then_publishes(
    make_export: ExportFactory, tmp_path: Path, provider: CardProvider
) -> None:
    export = make_export("chat", messages=CHAT)
    init_workspace(export)
    runner = CliRunner()
    out = tmp_path / "docs"
    command = ["run", str(export), "--to-dir", str(out)]
    needs_topics = runner.invoke(app, [*command, "--budget", "1"])
    assert needs_topics.exit_code == 0, needs_topics.output
    assert "sarafan topics" in needs_topics.output
    _set_config(export, topics=[TopicSpec(title="Engine")])
    needs_budget = runner.invoke(app, command)
    assert needs_budget.exit_code == 0, needs_budget.output
    assert "--budget" in needs_budget.output
    assert provider.requests == []
    assert not out.exists()
    done = runner.invoke(app, [*command, "--budget", "1"])
    assert done.exit_code == 0, done.output
    assert list(out.glob("*.md"))
    with open_workspace(export).open_store() as store:
        assert store.load_stage_input("publish") is not None
