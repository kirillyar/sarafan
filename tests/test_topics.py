"""Forum topics and rich_message text in ingest, prefilter and stats."""

import datetime as dt
import sqlite3
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.errors import SarafanError
from sarafan.models import Pseudonym, StoredMessage, Topic
from sarafan.parse import IngestResult
from sarafan.prefilter import UNSUPPORTED, prefilter_stats, run_prefilter, topic_stats
from sarafan.storage import MIGRATIONS, Store
from sarafan.workspace import Workspace, init_workspace, open_workspace
from tests.conftest import ExportFactory, raw_message, raw_service

CHAT_ID = 1111111111


def topic_created(message_id: int, title: str) -> dict[str, Any]:
    return raw_service(message_id) | {"action": "topic_created", "title": title}


def _workspace(make_export: ExportFactory, messages: list[dict[str, Any]]) -> Workspace:
    export = make_export(chat_id=CHAT_ID, messages=messages)
    init_workspace(export)
    return open_workspace(export)


def _stored(workspace: Workspace) -> dict[int, StoredMessage]:
    with workspace.open_store() as store:
        return {m.message_id: m for m in store.load_messages()}


def _topic(message: StoredMessage) -> tuple[str, int | None, int | None]:
    return message.topic_status, message.topic_id, message.reply_to_message_id


FORUM = [
    topic_created(1, "Engine"),
    topic_created(2, "Tyres"),
    raw_message(3, reply_to_message_id=1),  # posted in Engine
    raw_message(4, reply_to_message_id=3),  # real reply inside Engine
    raw_message(5, reply_to_message_id=4),  # deeper in the chain
    raw_message(6, reply_to_message_id=2),  # posted in Tyres
    raw_message(7),  # General or pre-forum
    raw_message(8, reply_to_message_id=7),  # reply in General
    raw_message(9, reply_to_message_id=900),  # target not in the export
    raw_message(10, reply_to_message_id=9),  # chain continues from a broken link
    raw_message(11, reply_to_message_id=3, reply_to_peer_id="channel2222222222"),
    raw_service(12),  # a pin, not a topic
    raw_message(13, reply_to_message_id=12),
]


def test_topic_resolution(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, FORUM)
    run_prefilter(workspace)
    stored = _stored(workspace)
    assert {i: _topic(m) for i, m in stored.items()} == {
        3: ("topic", 1, None),  # a topic marker is not a reply
        4: ("topic", 1, 3),
        5: ("topic", 1, 4),
        6: ("topic", 2, None),
        7: ("none", None, None),
        8: ("none", None, 7),
        9: ("unknown", None, 900),
        10: ("unknown", None, 9),
        11: ("unknown", None, None),  # the id belongs to another chat
        13: ("unknown", None, 12),
    }
    with workspace.open_store() as store:
        topics = store.load_topics()
    created = dt.datetime.fromtimestamp(1709287200, tz=dt.UTC)
    assert topics == [
        Topic(topic_id=1, title="Engine", created=created),
        Topic(topic_id=2, title="Tyres", created=created),
    ]


def test_non_forum_chat_has_no_topics(make_export: ExportFactory) -> None:
    workspace = _workspace(
        make_export,
        [
            raw_message(1),
            raw_message(2, reply_to_message_id=1),
            raw_message(3, reply_to_message_id=900),  # target missing: still no topic
        ],
    )
    run_prefilter(workspace)
    assert {_topic(m) for m in _stored(workspace).values()} == {
        ("none", None, None),
        ("none", None, 1),
        ("none", None, 900),
    }


def test_incremental_run_continues_chains(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, FORUM[:4])
    run_prefilter(workspace)
    newer = [
        *FORUM[:4],
        raw_message(20, reply_to_message_id=4),  # parent stored by the first run
        raw_message(21, reply_to_message_id=2),  # topic created by the first run
    ]
    make_export(chat_id=CHAT_ID, messages=newer)
    assert run_prefilter(workspace) == IngestResult(messages=2, skipped=0, already_processed=4)
    stored = _stored(workspace)
    assert _topic(stored[20]) == ("topic", 1, 4)
    assert _topic(stored[21]) == ("topic", 2, None)


def test_few_words_counter_uses_true_replies(make_export: ExportFactory) -> None:
    workspace = _workspace(
        make_export,
        [
            topic_created(1, "Engine"),
            raw_message(2, reply_to_message_id=1),  # a short post in a topic
            raw_message(3, reply_to_message_id=1),  # another one, answered by 4
            raw_message(4, reply_to_message_id=3),
        ],
    )
    run_prefilter(workspace)
    with workspace.open_store() as store:
        # 2 is not a reply and got none; 3 got a reply; 4 is a reply.
        assert prefilter_stats(store).few_words_unanswered == 1


def test_topic_stats(make_export: ExportFactory) -> None:
    workspace = _workspace(
        make_export, [*FORUM, raw_message(14, reply_to_message_id=1, text="", text_entities=[])]
    )
    run_prefilter(workspace)
    with workspace.open_store() as store:
        counts = [(c.status, c.topic_id, c.title, c.messages, c.kept) for c in topic_stats(store)]
    assert counts == [
        ("topic", 1, "Engine", 4, 3),  # 14 has no text and is dropped
        ("topic", 2, "Tyres", 1, 1),
        ("none", None, None, 2, 2),
        ("unknown", None, None, 4, 4),
    ]

    result = CliRunner().invoke(app, ["stats", str(workspace.export)])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    topics_at = lines.index("forum topics (messages, kept)")
    assert lines[topics_at + 1 : topics_at + 5] == [
        "  #1 Engine: 4, 3",
        "  #2 Tyres: 1, 1",
        "  no topic: 2, 2",
        "  unknown topic: 4, 4",
    ]


def _without_text(message_id: int, **fields: Any) -> dict[str, Any]:
    raw = raw_message(message_id, **fields)
    del raw["text"], raw["text_entities"]
    return raw


def test_rich_message_text(make_export: ExportFactory) -> None:
    rich = {
        "rtl": False,
        "part": False,
        "blocks": [
            {"type": "paragraph", "text": {"type": "plain", "text": "First line"}},
            {"type": "paragraph", "text": {"type": "plain", "text": "Second line"}},
            {"type": "image"},  # unknown block: ignored
        ],
    }
    workspace = _workspace(
        make_export,
        [
            _without_text(1, rich_message=rich),
            _without_text(2, rich_message={"blocks": [{"type": "image"}]}),
            _without_text(3),
            _without_text(4, rich_message="not an object"),
            _without_text(  # a non-plain text type could hide a name: not understood
                5,
                rich_message={
                    "blocks": [
                        {"type": "paragraph", "text": {"type": "plain", "text": "Ask "}},
                        {"type": "paragraph", "text": {"type": "mention_name", "text": "X"}},
                    ]
                },
            ),
        ],
    )
    run_prefilter(workspace)
    stored = _stored(workspace)
    assert (stored[1].text, stored[1].drop_reason) == ("First line\nSecond line", None)
    assert [stored[i].drop_reason for i in (2, 3, 4, 5)] == [UNSUPPORTED] * 4
    assert stored[5].text == ""
    with workspace.open_store() as store:
        assert prefilter_stats(store).dropped == {UNSUPPORTED: 4}


def test_migration_to_v4_forces_reingest(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, FORUM)
    path = workspace.db_path
    path.parent.mkdir(parents=True)
    conn = sqlite3.connect(path)
    conn.executescript("".join(MIGRATIONS[:3]) + "PRAGMA user_version = 3;")
    # State written by the previous version: topic markers stored as replies.
    conn.execute(
        "INSERT INTO messages VALUES (?, 3, 0, NULL, 'user1000000001', 'user_7', 1, 0,"
        " NULL, 'Hello', '{}', 'link', NULL)",
        (CHAT_ID,),
    )
    conn.execute("INSERT INTO skipped VALUES (?, 1, 'service')", (CHAT_ID,))
    conn.execute(
        "INSERT INTO pseudonyms VALUES (?, 'user1000000001', 7, 'Test Driver')", (CHAT_ID,)
    )
    conn.commit()
    conn.close()

    with Store.open(path, CHAT_ID) as store:
        assert store.load_messages() == []
        assert store.last_processed_id() == 0
        assert store.load_pseudonyms() == [
            Pseudonym(key="user1000000001", number=7, name="Test Driver")
        ]

    assert run_prefilter(workspace).already_processed == 0
    stored = _stored(workspace)
    assert _topic(stored[3]) == ("topic", 1, None)
    assert stored[3].author == "user_7"  # numbering preserved


def test_topic_fields_must_agree() -> None:
    base: dict[str, Any] = {
        "message_id": 1,
        "date": dt.datetime(2024, 3, 1, tzinfo=dt.UTC),
        "from_id": "user1",
        "author": "user_1",
        "text": "x",
        "link": "l",
    }
    with pytest.raises(ValidationError):
        StoredMessage.model_validate(base | {"topic_status": "topic"})
    with pytest.raises(ValidationError):
        StoredMessage.model_validate(base | {"topic_status": "none", "topic_id": 1})


def test_topic_without_date_is_reported(make_export: ExportFactory) -> None:
    broken = topic_created(1, "Engine")
    del broken["date_unixtime"]
    workspace = _workspace(make_export, [broken])
    with pytest.raises(SarafanError, match="topic 1: missing or invalid"):
        run_prefilter(workspace)


def test_broken_chain_before_any_topic_is_no_topic(make_export: ExportFactory) -> None:
    workspace = _workspace(
        make_export,
        [
            raw_message(1, reply_to_message_id=900),  # missing target, no topic yet
            raw_message(2, reply_to_message_id=3, reply_to_peer_id="channel2222222222"),
            raw_message(3, reply_to_message_id=1),  # inherits "no topic"
            topic_created(4, "Engine"),  # the forum starts here
            raw_message(5, reply_to_message_id=901),  # now a broken chain is unknown
            raw_message(6, reply_to_message_id=1),  # reply into pre-forum history
        ],
    )
    run_prefilter(workspace)
    stored = _stored(workspace)
    assert {i: _topic(m) for i, m in stored.items()} == {
        1: ("none", None, 900),
        2: ("none", None, None),
        3: ("none", None, 1),
        5: ("unknown", None, 901),
        6: ("none", None, 1),
    }


def test_incremental_run_knows_the_forum_started(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, [topic_created(1, "Engine")])
    run_prefilter(workspace)
    make_export(
        chat_id=CHAT_ID,
        messages=[topic_created(1, "Engine"), raw_message(2, reply_to_message_id=900)],
    )
    run_prefilter(workspace)
    assert _topic(_stored(workspace)[2]) == ("unknown", None, 900)


def test_stats_hints_at_rerun_after_upgrade(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, FORUM)
    run_prefilter(workspace)
    with workspace.open_store() as store, store.transaction():
        # What the v4 migration leaves behind: pseudonyms but no messages.
        store.conn.execute("DELETE FROM messages")
        store.conn.execute("DELETE FROM skipped")
    result = CliRunner().invoke(app, ["stats", str(workspace.export)])
    assert "hint: no messages stored; run `sarafan prefilter` again" in result.output
    run_prefilter(workspace)
    result = CliRunner().invoke(app, ["stats", str(workspace.export)])
    assert "hint:" not in result.output
