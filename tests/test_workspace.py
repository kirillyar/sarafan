import re
import sqlite3

import pytest

from sarafan.config import load_config
from sarafan.errors import SarafanError
from sarafan.storage import SCHEMA_VERSION
from sarafan.workspace import config_path_for, init_workspace, open_workspace
from tests.conftest import ExportFactory


def test_init_defaults(make_export: ExportFactory) -> None:
    export = make_export(name="Example Club", chat_id=1234)
    init_workspace(export)
    config = load_config(export.parent / "sarafan.toml")
    assert config.chat.name == "Example Club"
    assert config.chat.id == 1234
    assert config.chat.link_template == "https://t.me/c/1234/{message_id}"
    assert config.publish.notebook == "Example Club"
    assert config.description == ""
    assert config.publish.misc_title == "Misc"
    assert config.topics == []


def test_init_public_chat_with_username(make_export: ExportFactory) -> None:
    export = make_export(chat_type="public_supergroup")
    workspace = init_workspace(export, username="example_club")
    assert workspace.config.chat.message_link(5) == "https://t.me/example_club/5"


def test_init_refuses_to_overwrite(make_export: ExportFactory) -> None:
    export = make_export()
    init_workspace(export, notebook="First")
    with pytest.raises(SarafanError, match="already exists"):
        init_workspace(export, notebook="Second")
    assert load_config(config_path_for(export)).publish.notebook == "First"


def test_init_from_other_config(make_export: ExportFactory) -> None:
    first = make_export("first", name="Club One", chat_id=1)
    init_workspace(first, notebook="Cars", description="Example Roadster owners")
    first_config = config_path_for(first)
    text = first_config.read_text(encoding="utf-8")
    first_config.write_text(
        text.replace("topics = []", 'topics = ["Engine", "Tyres"]')
        .replace('misc_title = "Misc"', 'misc_title = "Other"')
        .replace('provider = "anthropic"', 'provider = "openai"')
        .replace('model = "claude-haiku-5-5"', 'model = "test-model"')
        .replace('# language = "Russian"', 'language = "English"'),
        encoding="utf-8",
    )

    second = make_export("second", name="Club Two", chat_id=2)
    config = init_workspace(second, from_config=first_config).config
    assert config.chat.name == "Club Two"
    assert config.chat.id == 2
    assert config.publish.notebook == "Cars"
    assert config.description == "Example Roadster owners"
    assert config.language == "English"
    assert config.llm == load_config(first_config).llm
    assert [t.title for t in config.topics] == ["Engine", "Tyres"]
    assert config.publish.misc_title == "Other"


def test_explicit_options_override_from(make_export: ExportFactory) -> None:
    first = make_export("first", chat_id=1)
    init_workspace(first, notebook="Cars", description="Old")
    second = make_export("second", chat_id=2)
    config = init_workspace(
        second, from_config=config_path_for(first), notebook="Trucks", description=""
    ).config
    assert config.publish.notebook == "Trucks"
    assert config.description == ""


def test_open_checks_chat_id(make_export: ExportFactory) -> None:
    export = make_export(chat_id=1)
    init_workspace(export)
    make_export(chat_id=2)  # a different chat's export in the same folder
    with pytest.raises(SarafanError, match=re.escape("is chat 2, but sarafan.toml is for chat 1")):
        open_workspace(export)


def test_open_without_init(make_export: ExportFactory) -> None:
    with pytest.raises(SarafanError, match="run `sarafan init` first"):
        open_workspace(make_export())


def test_open_store_creates_state(make_export: ExportFactory) -> None:
    export = make_export()
    init_workspace(export)
    workspace = open_workspace(export)
    with workspace.open_store():
        pass
    assert workspace.db_path == export.parent / ".sarafan" / "state.sqlite"
    conn = sqlite3.connect(workspace.db_path)
    assert conn.execute("PRAGMA user_version").fetchone() == (SCHEMA_VERSION,)
    conn.close()


def test_workspaces_are_independent(make_export: ExportFactory) -> None:
    one = make_export("one", chat_id=1)
    two = make_export("two", chat_id=2)
    init_workspace(one)
    init_workspace(two)
    assert open_workspace(one).db_path != open_workspace(two).db_path


def test_init_reports_invalid_values(make_export: ExportFactory) -> None:
    export = make_export()
    with pytest.raises(SarafanError, match=r"cannot create sarafan\.toml"):
        init_workspace(export, notebook="")
    assert not config_path_for(export).exists()


def test_init_rejects_blank_chat_name(make_export: ExportFactory) -> None:
    with pytest.raises(SarafanError, match=r"cannot create sarafan\.toml"):
        init_workspace(make_export(name="   "))


def test_init_from_missing_template(make_export: ExportFactory) -> None:
    export = make_export()
    with pytest.raises(SarafanError, match=r"other\.toml not found$"):
        init_workspace(export, from_config=export.parent / "other.toml")


def test_state_file_that_is_not_a_database(make_export: ExportFactory) -> None:
    export = make_export()
    workspace = init_workspace(export)
    workspace.state_dir.mkdir()
    workspace.db_path.write_text("not a database", encoding="utf-8")
    with pytest.raises(SarafanError, match="is not a usable state database"):
        workspace.open_store()


def test_state_dir_cannot_be_created(make_export: ExportFactory) -> None:
    export = make_export()
    workspace = init_workspace(export)
    workspace.state_dir.write_text("a file in the way", encoding="utf-8")
    with pytest.raises(SarafanError, match="cannot open state database"):
        workspace.open_store()
