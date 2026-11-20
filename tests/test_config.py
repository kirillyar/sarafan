import tomllib
from pathlib import Path

import pytest

from sarafan.config import (
    ChatConfig,
    ChatSection,
    dump_config,
    link_template_for,
    load_config,
    write_config,
)
from sarafan.errors import SarafanError
from sarafan.export import ChatInfo


def _info(chat_type: str = "private_supergroup", chat_id: int = 1234) -> ChatInfo:
    return ChatInfo(name="Example Club", type=chat_type, id=chat_id)


def _config(**overrides: object) -> ChatConfig:
    data: dict[str, object] = {
        "chat": ChatSection(
            name="Example Club",
            id=1234,
            link_template="https://t.me/c/1234/{message_id}",
        ),
        "publish": {"notebook": "Cars"},
    }
    data.update(overrides)
    return ChatConfig.model_validate(data)


def test_private_supergroup_link() -> None:
    assert link_template_for(_info(), None) == "https://t.me/c/1234/{message_id}"


@pytest.mark.parametrize("username", ["example_club", "@example_club", " example_club "])
def test_username_link(username: str) -> None:
    template = link_template_for(_info("public_supergroup"), username)
    assert template == "https://t.me/example_club/{message_id}"


def test_public_supergroup_links_by_id_without_username() -> None:
    assert link_template_for(_info("public_supergroup"), None) == "https://t.me/c/1234/{message_id}"
    with pytest.raises(SarafanError, match="needs --username"):
        link_template_for(_info("public_channel"), None)


@pytest.mark.parametrize("username", [" @ ", "bad name", "club/x", "clüb"])
def test_invalid_username(username: str) -> None:
    with pytest.raises(SarafanError, match="invalid --username"):
        link_template_for(_info("public_supergroup"), username)


def test_unsupported_chat_type() -> None:
    with pytest.raises(SarafanError, match="unsupported chat type personal_chat"):
        link_template_for(_info("personal_chat"), None)


def test_message_link() -> None:
    assert _config().chat.message_link(77) == "https://t.me/c/1234/77"


def test_round_trip(tmp_path: Path) -> None:
    config = _config(
        description='Owners of the "Example Roadster"',
        publish={
            "notebook": "Cars",
            "misc_title": "Divers ☕",
            "topic_min_cards": 3,
            "topic_max_cards": 50,
        },
        topics=[
            "Engine oil",
            {"title": "Tyres \\ wheels", "description": "Sizes, pressure, seasons"},
            "Größe und Gewicht",
        ],
    )
    path = tmp_path / "sarafan.toml"
    write_config(path, config)
    assert load_config(path) == config


def test_dump_has_comments_and_defaults() -> None:
    text = dump_config(_config())
    assert text.startswith("# ")
    assert 'misc_title = "Misc"' in text
    assert "topics = []" in text
    assert "topic_min_cards = 10" in text
    assert "topic_max_cards = 300" in text
    data = tomllib.loads(text)
    assert "notebook" not in data
    assert "type" not in data["chat"]
    assert data["publish"]["notebook"] == "Cars"
    assert data["publish"]["topic_max_cards"] == 300


def test_legacy_publish_keys_are_read_with_a_notice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "sarafan.toml"
    path.write_text(
        'notebook = "Old"\npublish_authors = true\ntopic_min_cards = 3\n'
        '[chat]\nname = "Club"\nid = 1\ntype = "private_supergroup"\n'
        'link_template = "https://t.me/c/1/{message_id}"\n'
        '[publish]\nnotebook = "New"\nembed_timeout = 45\n',
        encoding="utf-8",
    )
    publish = load_config(path).publish
    assert publish.notebook == "New"
    assert publish.publish_authors
    assert publish.topic_min_cards == 3
    assert publish.embed_timeout == 45
    assert (
        "move notebook, publish_authors, topic_min_cards into [publish]" in capsys.readouterr().err
    )


def test_missing_config(tmp_path: Path) -> None:
    with pytest.raises(SarafanError, match=r"not found$"):
        load_config(tmp_path / "sarafan.toml")


def test_unreadable_config(tmp_path: Path) -> None:
    with pytest.raises(SarafanError, match="cannot read"):
        load_config(tmp_path)  # a directory


def test_unwritable_config(tmp_path: Path) -> None:
    with pytest.raises(SarafanError, match="cannot write"):
        write_config(tmp_path / "missing" / "sarafan.toml", _config())


def test_invalid_toml(tmp_path: Path) -> None:
    path = tmp_path / "sarafan.toml"
    path.write_text("notebook = ", encoding="utf-8")
    with pytest.raises(SarafanError, match="not valid TOML"):
        load_config(path)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('notebook = "Cars"', 'notebook = "Cars"\nunknwon = "x"'),  # a typo must not pass
        ("topics = []", 'topics = [""]'),
        ('notebook = "Cars"', 'notebook = " "'),
        ("topic_min_cards = 10", "topic_min_cards = 0"),
        ("portion_size = 400", "portion_size = 1"),
    ],
)
def test_invalid_values(tmp_path: Path, old: str, new: str) -> None:
    path = tmp_path / "sarafan.toml"
    text = dump_config(_config())
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(SarafanError, match="is invalid"):
        load_config(path)


def test_link_template_must_have_placeholder() -> None:
    with pytest.raises(ValueError, match="link_template"):
        ChatSection(name="x", id=1, link_template="https://t.me/c/1/")


def test_bots_round_trip(tmp_path: Path) -> None:
    config = _config(bots=["user1000000077", "channel2222222222"])
    path = tmp_path / "sarafan.toml"
    write_config(path, config)
    assert load_config(path) == config


def test_bots_must_be_sender_ids() -> None:
    with pytest.raises(ValueError, match="bots"):
        _config(bots=["@example_bot"])


def test_episode_bounds_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sarafan.toml"
    write_config(path, _config())
    assert "episode_join_window_minutes =" not in path.read_text("utf-8")
    bounded = _config(
        episode_join_window_minutes=5,
        episode_close_after_messages=20,
        episode_close_after_minutes=60,
    )
    write_config(path, bounded)
    assert load_config(path) == bounded


def test_join_window_must_not_exceed_window() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        _config(episode_window_minutes=30, episode_join_window_minutes=45)
    assert _config(episode_join_window_minutes=30).episode_join_window_minutes == 30


def test_topics_accept_titles_and_tables(tmp_path: Path) -> None:
    path = tmp_path / "sarafan.toml"
    text = dump_config(_config()).replace(
        "topics = []",
        'topics = ["Engine", {title = "Tyres", description = "Sizes and seasons"}]',
    )
    path.write_text(text, encoding="utf-8")
    topics = load_config(path).topics
    assert [(t.title, t.description) for t in topics] == [
        ("Engine", ""),
        ("Tyres", "Sizes and seasons"),
    ]
    write_config(path, load_config(path))
    assert '{title = "Engine", description = ""}' in path.read_text("utf-8")


def test_publish_settings_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sarafan.toml"
    write_config(path, _config())
    assert "\ndocuments_per_run =" not in path.read_text("utf-8")  # unlimited by default
    limited = _config(publish={"notebook": "Cars", "documents_per_run": 20, "embed_timeout": 300.0})
    write_config(path, limited)
    assert load_config(path) == limited
    with pytest.raises(ValueError, match="documents_per_run"):
        _config(publish={"notebook": "Cars", "documents_per_run": 0})


def test_dedup_settings_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sarafan.toml"
    write_config(path, _config())
    assert "\n[dedup]\n" in path.read_text("utf-8")
    assert "\nuse_dedup = false\n" in path.read_text("utf-8")  # experimental, off
    smaller = _config(dedup={"portion_size": 100}, publish={"notebook": "Cars", "use_dedup": True})
    write_config(path, smaller)
    assert load_config(path) == smaller


def test_language_is_written_commented_out_until_set(tmp_path: Path) -> None:
    path = tmp_path / "sarafan.toml"
    write_config(path, _config())
    text = path.read_text("utf-8")
    assert '# language = "Russian"' in text
    assert "\nlanguage =" not in text
    assert load_config(path).language == ""
    named = _config(language="Russian")
    write_config(path, named)
    assert '\nlanguage = "Russian"\n' in path.read_text("utf-8")
    assert load_config(path) == named
    assert _config(language="   ").language == ""  # blank is unset
