import datetime as dt
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from sarafan.errors import SarafanError
from sarafan.models import Card, Episode, Pseudonym, PublishedSource, StoredMessage
from sarafan.storage import MIGRATIONS, SCHEMA_VERSION, Store, migrate

CHAT_ID = 1111111111


def _at(hour: int) -> dt.datetime:
    return dt.datetime(2024, 3, 1, hour, tzinfo=dt.UTC)


def _episode(first: int = 10) -> Episode:
    return Episode(
        episode_id=first,
        message_ids=[first, first + 1],
        date_from=_at(10),
        date_to=_at(12),
        participants=2,
        topic_status="topic",
        topic_id=3,
        content_hash="ab" * 32,
    )


def _card(**overrides: Any) -> Card:
    data: dict[str, Any] = {
        "chat_id": CHAT_ID,
        "episode_id": 10,
        "kind": "qa",
        "question": "Which oil fits the Example Roadster?",
        "answer": "Most owners use 5W-30.",
        "conditions": "Petrol engine, after 2020",
        "consensus": "agreed",
        "confirmations": 3,
        "objections": 0,
        "date_from": dt.date(2024, 3, 1),
        "date_to": dt.date(2024, 3, 2),
        "message_ids": [10, 11],
        "source_links": ["https://t.me/c/1111111111/10"],
        "topic": "Engine oil",
    }
    data.update(overrides)
    return Card.model_validate(data)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    with Store.open(tmp_path / ".sarafan" / "state.sqlite", CHAT_ID) as s:
        yield s


def test_fresh_database_is_migrated(store: Store) -> None:
    assert store.conn.execute("PRAGMA user_version").fetchone() == (SCHEMA_VERSION,)
    tables = {r[0] for r in store.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {
        "messages",
        "episodes",
        "cards",
        "published_sources",
        "pseudonyms",
        "skipped",
        "topics",
        "llm_cache",
        "llm_calls",
        "windows",
    }


def test_reopen_keeps_data(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    with Store.open(path, CHAT_ID) as s:
        s.save_episodes([_episode()])
    with Store.open(path, CHAT_ID) as s:
        assert s.load_episodes() == [_episode()]


def test_newer_schema_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(SarafanError, match="newer than this sarafan supports"):
        Store.open(path, CHAT_ID)


def test_failed_migration_rolls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = sqlite3.connect(":memory:")
    monkeypatch.setattr(
        "sarafan.storage.MIGRATIONS", (*MIGRATIONS, "CREATE TABLE extra (x); SELECT broken(")
    )
    monkeypatch.setattr("sarafan.storage.SCHEMA_VERSION", SCHEMA_VERSION + 1)
    with pytest.raises(sqlite3.Error):
        migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone() == (SCHEMA_VERSION,)
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert "extra" not in names
    assert not conn.in_transaction
    conn.close()


def test_messages_round_trip(store: Store) -> None:
    messages = [
        StoredMessage(
            message_id=1,
            date=_at(10),
            from_id="user1000000001",
            author="user_1",
            text="Which oil?",
            link="https://t.me/c/1111111111/1",
        ),
        StoredMessage(
            message_id=2,
            date=_at(11),
            edited=_at(12),
            from_id="user1000000002",
            author="user_2",
            reply_to_message_id=1,
            forwarded=True,
            media="photo",
            text="[photo] 5W-30 👍",
            reactions={"👍": 2, "🔥": 1},
            link="https://t.me/c/1111111111/2",
        ),
    ]
    store.save_messages(reversed(messages))
    assert store.load_messages() == messages
    store.save_messages([messages[0].model_copy(update={"text": "edited"})])
    assert [m.text for m in store.load_messages()] == ["edited", "[photo] 5W-30 👍"]


def test_episode_update_keeps_cards(store: Store) -> None:
    store.save_episodes([_episode()])
    store.save_cards([_card()])
    longer = _episode().model_copy(update={"message_ids": [10, 11, 12]})
    store.save_episodes([longer])
    assert store.load_episodes() == [longer]
    assert store.load_cards() == [_card()]


def test_cards_round_trip(store: Store) -> None:
    store.save_episodes([_episode(10), _episode(20)])
    disputed = _card(
        episode_id=20,
        kind="experience",
        consensus="disputed",
        dispute_summary="Some prefer 0W-20 in winter.",
        objections=2,
        topic=None,
        conditions="",
    )
    store.save_cards([disputed, _card()])
    assert store.load_cards() == [_card(), disputed]
    row = store.conn.execute("SELECT card_id FROM cards WHERE episode_id = 20").fetchone()
    assert row == (f"{CHAT_ID}:20",)


def test_card_replaces_previous_version(store: Store) -> None:
    store.save_episodes([_episode()])
    store.save_cards([_card()])
    store.save_cards([_card(answer="Updated answer")])
    assert [c.answer for c in store.load_cards()] == ["Updated answer"]


def test_card_needs_episode(store: Store) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        store.save_cards([_card()])


def test_card_of_other_chat_is_rejected(store: Store) -> None:
    with pytest.raises(ValueError, match="belongs to another chat"):
        store.save_cards([_card(chat_id=1)])


def test_sources(store: Store) -> None:
    source = PublishedSource(
        chat_id=CHAT_ID,
        document_key="engine-oil",
        source_id="source:abc123",
        content_hash="0f" * 32,
        published_at=_at(9),
    )
    assert store.get_source("engine-oil") is None
    store.save_source(source)
    assert store.get_source("engine-oil") == source
    newer = source.model_copy(update={"source_id": "source:def456"})
    store.save_source(newer)
    assert store.get_source("engine-oil") == newer
    store.delete_source("engine-oil")
    assert store.get_source("engine-oil") is None


def test_source_of_other_chat_is_rejected(store: Store) -> None:
    source = PublishedSource(
        chat_id=1, document_key="k", source_id="s", content_hash="h", published_at=_at(9)
    )
    with pytest.raises(ValueError, match="belongs to another chat"):
        store.save_source(source)


def test_card_id() -> None:
    assert _card().card_id == f"{CHAT_ID}:10"


@pytest.mark.parametrize(
    "overrides",
    [
        {"consensus": "disputed"},
        {"consensus": "agreed", "dispute_summary": "x"},
        {"date_to": dt.date(2024, 2, 1)},
        {"kind": "fact"},
        {"confirmations": -1},
        {"message_ids": []},
    ],
)
def test_invalid_card(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _card(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"message_ids": [11, 10]},
        {"message_ids": [10, 12, 11]},
        {"date_to": _at(9)},
        {"participants": 0},
        {"topic_status": "none"},  # topic_id still set
        {"content_hash": ""},
        {"date_from": dt.datetime(2024, 3, 1, 10)},
    ],
)
def test_invalid_episode(overrides: dict[str, Any]) -> None:
    data = _episode().model_dump() | overrides
    with pytest.raises(ValidationError):
        Episode.model_validate(data)


def test_pseudonyms_round_trip(store: Store) -> None:
    first = Pseudonym(key="user1000000001", number=1, name="Test Driver")
    second = Pseudonym(key="@example_owner", number=2)
    store.save_pseudonyms([second, first])
    assert store.load_pseudonyms() == [first, second]
    renamed = first.model_copy(update={"name": "Renamed Driver"})
    store.save_pseudonyms([renamed])
    assert store.load_pseudonyms() == [renamed, second]


def test_pseudonym_numbers_are_unique(store: Store) -> None:
    store.save_pseudonyms([Pseudonym(key="user1", number=1)])
    with pytest.raises(sqlite3.IntegrityError):
        store.save_pseudonyms([Pseudonym(key="user2", number=1)])


def test_upgrade_from_version_1(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(MIGRATIONS[0] + "PRAGMA user_version = 1;")
    conn.close()
    with Store.open(path, CHAT_ID) as s:
        assert s.conn.execute("PRAGMA user_version").fetchone() == (SCHEMA_VERSION,)
        columns = {r[1] for r in s.conn.execute("PRAGMA table_info(messages)")}
        assert {"author", "media", "link"} <= columns
        assert "from_name" not in columns


def test_last_processed_id(store: Store) -> None:
    assert store.last_processed_id() == 0
    store.save_skipped([(5, "service")])
    assert store.last_processed_id() == 5
    store.save_messages(
        [
            StoredMessage(
                message_id=3, date=_at(10), from_id="user1", author="user_1", text="x", link="l"
            )
        ]
    )
    assert store.last_processed_id() == 5
    store.save_skipped([(2, "service")])
    assert store.last_processed_id() == 5


def test_transaction_is_all_or_nothing(store: Store) -> None:
    message = StoredMessage(
        message_id=1, date=_at(10), from_id="user1", author="user_1", text="x", link="l"
    )

    def write_batch() -> None:
        with store.transaction():
            store.save_messages([message])
            store.save_pseudonyms([Pseudonym(key="user1", number=1)])
            store.save_pseudonyms([Pseudonym(key="user2", number=1)])  # duplicate number

    with pytest.raises(sqlite3.IntegrityError):
        write_batch()
    assert store.load_messages() == []
    assert store.load_pseudonyms() == []
    with store.transaction(), store.transaction():
        store.save_messages([message])
    assert store.load_messages() == [message]


def test_delete_episodes_removes_their_cards(store: Store) -> None:
    store.save_episodes([_episode(10), _episode(20)])
    store.save_cards([_card()])
    store.delete_episodes([10])
    assert [e.episode_id for e in store.load_episodes()] == [20]
    assert store.load_cards() == []


def test_episode_update_keeps_all_fields(store: Store) -> None:
    store.save_episodes([_episode()])
    changed = _episode().model_copy(
        update={"participants": 5, "topic_status": "none", "topic_id": None, "content_hash": "c"}
    )
    store.save_episodes([changed])
    assert store.load_episodes() == [changed]
