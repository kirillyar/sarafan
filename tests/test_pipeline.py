"""Stage inputs must agree before a command reads upstream results."""

import errno
import shlex
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.config import LLMSettings, TopicSpec, load_config, write_config
from sarafan.errors import SarafanError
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


def test_run_stops_after_failed_windows_with_a_hint_for_the_same_folder(
    make_export: ExportFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing = CardProvider(invalid_text="question 1?")
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda _: failing)
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda _: failing)
    export = make_export("chat", messages=CHAT)
    init_workspace(export)
    _set_config(export, topics=[TopicSpec(title="Engine")])
    out = tmp_path / "my docs"
    runner = CliRunner()
    stopped = runner.invoke(app, ["run", str(export), "--budget", "1", "--to-dir", str(out)])
    assert stopped.exit_code == 1, stopped.output
    assert "failed windows in `sarafan cards`" in stopped.output
    assert not out.exists()
    hint = shlex.join(["sarafan", "publish", str(export), "--to-dir", str(out), "--partial"])
    assert f"`{hint}`" in stopped.output

    continued = runner.invoke(app, shlex.split(hint)[1:])
    assert continued.exit_code == 0, continued.output
    assert list(out.glob("*.md"))


@pytest.mark.parametrize("budget", ["0", "1"])
def test_run_matches_the_standalone_stages(
    make_export: ExportFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: CardProvider,
    budget: str,
) -> None:
    exit_code = 1 if budget == "0" else 0
    opens: list[Path] = []

    def track_open(path: Path) -> Workspace:
        opens.append(path)
        return open_workspace(path)

    monkeypatch.setattr("sarafan.commands.common.open_workspace", track_open)
    runner = CliRunner()
    together = make_export("together", messages=CHAT)
    separate = make_export("separate", messages=CHAT)
    for export in (together, separate):
        init_workspace(export)
        _set_config(export, topics=[TopicSpec(title="Engine")])

    combined_out = tmp_path / "combined"
    result = runner.invoke(
        app, ["run", str(together), "--budget", budget, "--to-dir", str(combined_out)]
    )
    assert result.exit_code == exit_code, result.output
    assert opens == [together]

    separate_out = tmp_path / "standalone"
    steps = [
        ["prefilter", str(separate)],
        ["windows", str(separate)],
        ["cards", str(separate), "--budget", budget],
        ["publish", str(separate), "--to-dir", str(separate_out)],
    ]
    output = []
    for step in steps:
        standalone = runner.invoke(app, step)
        output.append(standalone.output)
        if standalone.exit_code:
            assert step[0] == "cards"
            assert standalone.exit_code == exit_code
            break
    assert result.output.replace(str(combined_out), str(separate_out)) == "".join(output)
    assert sorted(p.name for p in combined_out.glob("*.md")) == sorted(
        p.name for p in separate_out.glob("*.md")
    )
    assert combined_out.exists() == (exit_code == 0)


def test_publication_reports_prepared_documents_before_opening_notebook(
    make_export: ExportFactory,
    monkeypatch: pytest.MonkeyPatch,
    provider: CardProvider,
) -> None:
    urls: list[str] = []

    def unreachable(url: str, *, password: str | None = None) -> None:
        urls.append(url)
        raise SarafanError("notebook unavailable")

    monkeypatch.setenv("OPEN_NOTEBOOK_URL", "http://notebook.test")
    monkeypatch.setattr("sarafan.pipeline.OpenNotebookClient", unreachable)
    export = make_export("chat", messages=CHAT)
    init_workspace(export)
    _set_config(export, topics=[TopicSpec(title="Engine")])
    runner = CliRunner()

    args = [
        ["run", str(export), "--budget", "1"],
        ["publish", str(export)],
        ["publish", str(export), "--url", "http://explicit.test"],
    ]
    for command in args:
        result = runner.invoke(app, command)
        assert result.exit_code == 1, result.output
        assert result.output.index("documents: ") < result.output.index("notebook unavailable")
    assert urls == ["http://notebook.test", "http://notebook.test", "http://explicit.test"]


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
