import datetime as dt
import runpy
import sqlite3
import sys
from contextlib import closing

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.config import load_config
from sarafan.llm.types import CacheKey, CallRecord, Usage
from sarafan.storage import MIGRATIONS, Store
from sarafan.tokens import chunk_counter
from sarafan.workspace import init_workspace
from tests.conftest import SAMPLE_MESSAGES, ExportFactory
from tests.test_storage import _card

runner = CliRunner()

USAGE_ERROR = 2

COMMANDS = ["init", "run", "prefilter", "windows", "topics", "cards", "publish", "stats", "prune"]
NEED_CONFIG = [
    *(([command], []) for command in COMMANDS if command != "init"),
    (["dedup", "run"], []),
    (["dedup", "reset"], []),
    (["dedup", "sample"], []),
    (["dedup", "compare"], ["--topic", "Engine"]),
    (["review", "write"], ["cards"]),
    (["review", "totals"], ["cards"]),
    (["eval", "private", "run"], []),
    (["eval", "private", "totals"], []),
    (["llm-check"], []),
]


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == USAGE_ERROR
    assert "Usage" in result.output
    for command in COMMANDS:
        assert command in result.output


def test_stats_include_estimated_cost_alongside_pre_upgrade_calls(
    make_export: ExportFactory,
) -> None:
    export = make_export()
    workspace = init_workspace(export)
    workspace.state_dir.mkdir()
    with closing(sqlite3.connect(workspace.db_path)) as conn:
        conn.executescript("".join(MIGRATIONS[:18]) + "PRAGMA user_version = 18;")
        conn.execute(
            "INSERT INTO llm_calls VALUES"
            " (?, 0, 'cards', 'old', 'v1', 'model', 'r', 100, 20, 0, 0, 0.01, 'ok', '')",
            (workspace.config.chat.id,),
        )
        conn.commit()

    with workspace.open_store() as store:
        store.llm.record(
            CallRecord(
                stage="cards",
                key=CacheKey("new", "v1", "model", "r"),
                usage=Usage(),
                cost=0.03,
                outcome="ok",
                created=dt.datetime.now(dt.UTC),
                cost_estimated=True,
            )
        )
    result = runner.invoke(app, ["stats", str(export)])
    assert result.exit_code == 0, result.output
    assert "2 requests (0 failed), tokens in 100, out 20" in result.output
    assert "requests without reported usage: 1" in result.output
    assert "total cost: $0.0400" in result.output


def test_prune_previews_and_removes_only_obsolete_state(make_export: ExportFactory) -> None:
    export = make_export()
    workspace = init_workspace(export)
    current = CacheKey("active", "cards-v2", "model", "a")
    old = CacheKey("old", "cards-v1", "model", "b")
    unrelated = CacheKey("custom", "custom-v1", "model", "c")
    before_v7 = CacheKey("pre-v7", "cards-v2", "model")
    with workspace.open_store() as store:
        for key in (current, old, unrelated, before_v7):
            store.llm.put(key, "{}")
        for version in ("cards-v1", "cards-v2"):
            store.save_unit_result(
                "windows",
                "1-2",
                prompt_version=version,
                content_hash="h",
                request_hash="r",
                status="cards",
                reason="",
                cards=[_card()],
            )
    args = ["prune", str(export)]
    preview = runner.invoke(app, args)
    assert preview.exit_code == 0, preview.output
    assert "unit_results: 1" in preview.output
    assert "card_candidates: 1" in preview.output
    assert "llm_cache: 2" in preview.output
    with workspace.open_store() as store:
        assert store.llm.cached_answers() == 4
    applied = runner.invoke(app, [*args, "--apply"])
    assert applied.exit_code == 0, applied.output
    with workspace.open_store() as store:
        assert store.load_unit_results("windows", "cards-v1") == {}
        assert store.load_candidates("windows", "cards-v1") == []
        assert set(store.load_unit_results("windows", "cards-v2")) == {"1-2"}
        assert store.llm.get(old) is None
        assert store.llm.get(before_v7) is None
        assert store.llm.get(current) == "{}"
        assert store.llm.get(unrelated) == "{}"


def test_init(make_export: ExportFactory) -> None:
    export = make_export(chat_id=1234)
    result = runner.invoke(
        app, ["init", str(export), "--notebook", "Cars", "--description", "Roadster owners"]
    )
    assert result.exit_code == 0, result.output
    config = load_config(export.parent / "sarafan.toml")
    assert (config.publish.notebook, config.description) == ("Cars", "Roadster owners")
    assert config.chat.link_template == "https://t.me/c/1234/{message_id}"
    assert (export.parent / ".sarafan" / "state.sqlite").exists()


def test_init_from_and_username(make_export: ExportFactory) -> None:
    first = make_export("first", chat_id=1)
    assert runner.invoke(app, ["init", str(first), "--notebook", "Cars"]).exit_code == 0
    second = make_export("second", chat_type="public_supergroup", chat_id=2)
    result = runner.invoke(
        app,
        [
            "init",
            str(second),
            "--from",
            str(first.parent / "sarafan.toml"),
            "--username",
            "example_club",
        ],
    )
    assert result.exit_code == 0, result.output
    config = load_config(second.parent / "sarafan.toml")
    assert config.publish.notebook == "Cars"
    assert config.chat.message_link(3) == "https://t.me/example_club/3"


def test_init_error_is_reported(make_export: ExportFactory) -> None:
    export = make_export(chat_type="public_channel")
    result = runner.invoke(app, ["init", str(export)])
    assert result.exit_code == 1
    assert "error: chat type public_channel needs --username" in result.output
    assert not (export.parent / "sarafan.toml").exists()


def test_init_public_supergroup_without_username(make_export: ExportFactory) -> None:
    export = make_export(chat_type="public_supergroup")
    result = runner.invoke(app, ["init", str(export)])
    assert result.exit_code == 0, result.output
    text = (export.parent / "sarafan.toml").read_text("utf-8")
    assert 'link_template = "https://t.me/c/1111111111/{message_id}"' in text
    assert "opens only for members of the chat" in text


@pytest.mark.parametrize(("command", "options"), NEED_CONFIG)
def test_command_needs_config(
    command: list[str], options: list[str], make_export: ExportFactory
) -> None:
    result = runner.invoke(app, [*command, str(make_export()), *options])
    assert result.exit_code == 1
    assert "run `sarafan init` first" in result.output


def test_command_rejects_other_chat(make_export: ExportFactory) -> None:
    export = make_export(chat_id=1)
    assert runner.invoke(app, ["init", str(export)]).exit_code == 0
    make_export(chat_id=2)
    result = runner.invoke(app, ["stats", str(export)])
    assert result.exit_code == 1
    assert "is chat 2, but sarafan.toml is for chat 1" in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_command_requires_export_path(command: str) -> None:
    result = runner.invoke(app, [command])
    assert result.exit_code == USAGE_ERROR


def test_module_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["sarafan", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("sarafan", run_name="__main__")
    assert exc_info.value.code == 0


def test_prefilter_and_stats(make_export: ExportFactory) -> None:
    export = make_export(
        messages=[
            {**SAMPLE_MESSAGES[0], "id": 1},
            {**SAMPLE_MESSAGES[0], "id": 2, "media_type": "sticker", "text": "",
             "text_entities": []},
        ]
    )  # fmt: skip
    assert runner.invoke(app, ["init", str(export)]).exit_code == 0
    result = runner.invoke(app, ["prefilter", str(export)])
    assert result.exit_code == 0, result.output
    assert "new messages: 2, new service/other: 0, already processed: 0" in result.output
    again = runner.invoke(app, ["prefilter", str(export)])
    assert again.exit_code == 0, again.output
    assert "new messages: 0, new service/other: 0, already processed: 2" in again.output

    result = runner.invoke(app, ["stats", str(export)])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "prefilter",
        "  messages in: 2",
        "  kept: 1",
        "  dropped: 1",
        "    sticker: 1",
        "  would drop (rule not applied), few words without replies (<= 3 words): 0",
        "forum topics (messages, kept)",
        "  no topic: 2, 1",
        "windows",
        "  windows: 0 in 0 streams, input tokens: 0",
        "cards (from windows, prompt v2)",
        "  windows done: 0, with cards: 0, without: 0, failed: 0",
        f"  candidates: 0, over 400 tokens: 0 (counted {chunk_counter().name})",
        "  out of date by content: 0",
        "  current cards: 0, mentioning a participant: 0",
        "  anchors with multiple cards: 0, cross-window duplicates dropped: 0",
        "llm",
        "  cached answers: 0",
        "  total cost: $0.0000",
    ]


def test_stats_lists_bot_candidates(make_export: ExportFactory) -> None:
    bot = {**SAMPLE_MESSAGES[0], "from": "Example Bot", "from_id": "user1000000077"}
    already_dropped = {
        **bot,
        "id": 2,
        "from": "Known Bot",
        "from_id": "user1000000078",
        "via_bot": "bot",
    }
    export = make_export(messages=[bot, already_dropped])
    assert runner.invoke(app, ["init", str(export)]).exit_code == 0
    assert runner.invoke(app, ["prefilter", str(export)]).exit_code == 0
    result = runner.invoke(app, ["stats", str(export)])
    lines = result.output.splitlines()
    at = lines.index("forum topics (messages, kept)")
    assert lines[at - 2 : at] == [
        "  bot candidates (add ids to `bots` in sarafan.toml):",
        "    user1000000077  Example Bot  1 messages",
    ]


def test_stats_prints_storage_errors(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_: Store) -> None:
        raise sqlite3.OperationalError("database is locked")

    export = make_export()
    init_workspace(export)
    monkeypatch.setattr(Store, "count_by_reason", fail)
    result = runner.invoke(app, ["stats", str(export)])
    assert result.exit_code == 1
    assert "error: state database error: database is locked" in result.output


def test_prefilter_reports_broken_export(make_export: ExportFactory) -> None:
    export = make_export()
    assert runner.invoke(app, ["init", str(export)]).exit_code == 0
    text = export.read_text(encoding="utf-8")
    export.write_text(text[: len(text) - 10], encoding="utf-8")
    result = runner.invoke(app, ["prefilter", str(export)])
    assert result.exit_code == 1
    assert "error:" in result.output
