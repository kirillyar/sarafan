"""Stage inputs must agree before a command reads upstream results."""

import errno
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.config import LLMSettings, TopicSpec, load_config, write_config
from sarafan.parse import Classifier, IngestResult, ingest
from sarafan.workspace import Workspace, config_path_for, init_workspace, open_workspace
from tests.conftest import ExportFactory
from tests.test_cards import CHAT, CardProvider, said


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> CardProvider:
    fake = CardProvider()
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda _: fake)
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda _: fake)
    return fake


def _set_config(export: Path, **changes: object) -> None:
    path = config_path_for(export)
    write_config(path, load_config(path).model_copy(update=changes))


@pytest.mark.parametrize(
    "changed", ["export", "bots", "window_size", "window_max_tokens", "topics"]
)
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
    elif changed in ("window_size", "window_max_tokens"):
        window_changes = {"window_size": 50, "window_max_tokens": 6000}
        _set_config(export, **{changed: window_changes[changed]})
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
        command_path = [command, "run"] if command == "dedup" else [command]
        result = runner.invoke(app, [*command_path, str(export), *options])
        assert result.exit_code == 1, result.output
        assert f"run `sarafan {stale}`" in result.output
    assert len(provider.requests) == paid
    assert not out.exists()


def test_prefilter_reports_unreadable_export(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = make_export("chat", messages=CHAT)
    init_workspace(export)

    def deny_read(*_args: object) -> None:
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr("sarafan.stages.hashlib.file_digest", deny_read)
    result = CliRunner().invoke(app, ["prefilter", str(export)])

    assert result.exit_code == 1, result.output
    assert f"cannot read export {export}: Permission denied" in result.output


def test_prefilter_rejects_export_that_changes_during_ingest(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = make_export("chat", messages=CHAT)
    init_workspace(export)

    def ingest_then_change_export(workspace: Workspace, classify: Classifier) -> IngestResult:
        result = ingest(workspace, classify)
        make_export("chat", messages=[*CHAT, said(101, "One more message")])
        return result

    monkeypatch.setattr("sarafan.prefilter.ingest", ingest_then_change_export)
    result = CliRunner().invoke(app, ["prefilter", str(export)])

    assert result.exit_code == 1, result.output
    assert "export changed while reading it; run `sarafan prefilter` again" in result.output
    with open_workspace(export).open_store() as store:
        assert store.load_stage_input("prefilter") is None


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


def test_publish_reports_no_documents(
    make_export: ExportFactory, tmp_path: Path, provider: CardProvider
) -> None:
    messages = [said(1, "The weather is nice today."), said(2, "It should stay sunny all weekend.")]
    export = make_export("chat", messages=messages)
    init_workspace(export)
    _set_config(export, topics=[TopicSpec(title="Engine")])
    runner = CliRunner()
    for stage in ("prefilter", "windows", "cards"):
        result = runner.invoke(app, [stage, str(export)])
        assert result.exit_code == 0, result.output

    out = tmp_path / "docs"
    result = runner.invoke(app, ["publish", str(export), "--to-dir", str(out)])

    assert result.exit_code == 1, result.output
    assert "no cards to publish; run `sarafan cards` first" in result.output
    assert not out.exists()


def test_offline_openai_commands_need_no_credentials(
    make_export: ExportFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    export = make_export("chat", messages=CHAT)
    init_workspace(export)
    _set_config(export, llm=LLMSettings(provider="openai", model="synthetic-model"))
    runner = CliRunner()
    for stage in ("prefilter", "windows"):
        assert runner.invoke(app, [stage, str(export)]).exit_code == 0
    priced = runner.invoke(app, ["cards", str(export), "--dry-run"])
    assert priced.exit_code == 0, priced.output
    assert "nothing sent" in priced.output
    replay = runner.invoke(app, ["cards", str(export), "--replay", str(tmp_path / "empty")])
    assert replay.exit_code == 1
    assert "replay mode" in replay.output
    review = runner.invoke(app, ["review", "write", str(export), "cards"])
    assert review.exit_code == 1
    assert "run `sarafan cards` first" in review.output
