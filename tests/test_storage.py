import datetime as dt
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from sarafan.errors import SarafanError
from sarafan.models import Card, Pseudonym, PublishedSource, StoredMessage
from sarafan.storage import MIGRATIONS, SCHEMA_VERSION, Store, UnitResult, migrate

CHAT_ID = 1111111111


def _at(hour: int) -> dt.datetime:
    return dt.datetime(2024, 3, 1, hour, tzinfo=dt.UTC)


def _card(**overrides: Any) -> Card:
    data: dict[str, Any] = {
        "chat_id": CHAT_ID,
        "anchor_id": 10,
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
        "published_sources",
        "pseudonyms",
        "skipped",
        "topics",
        "llm_cache",
        "llm_calls",
        "windows",
        "unit_results",
        "card_candidates",
        "dedup_topics",
        "dedup_groups",
        "dedup_cards",
        "stage_inputs",
    }


def test_reader_does_not_block_a_writer_on_the_same_database(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    with Store.open(path, CHAT_ID) as reader, Store.open(path, CHAT_ID) as writer:
        assert reader.conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert writer.conn.execute("PRAGMA busy_timeout").fetchone() == (30_000,)
        reader.conn.execute("BEGIN")
        assert reader.load_pseudonyms() == []
        writer.save_pseudonyms([Pseudonym(key="user1", number=1)])
        assert reader.load_pseudonyms() == []
        reader.conn.rollback()
        assert reader.load_pseudonyms() == [Pseudonym(key="user1", number=1)]


def test_upgrade_removes_episode_tables_and_keeps_window_answers() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        for script in MIGRATIONS[:13]:
            conn.executescript(script)
        conn.execute("PRAGMA user_version = 13")
        conn.execute(
            "INSERT INTO unit_results VALUES (?, 'windows', '10-20', 2, 'h', 'r', 'cards', '', 0)",
            (CHAT_ID,),
        )
        conn.execute(
            "INSERT INTO card_candidates VALUES (?, 'windows', '10-20', 2, 0, 10, ?, 120)",
            (CHAT_ID, _card().model_dump_json()),
        )
        conn.commit()
        migrate(conn)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
        assert {"episodes", "cards"}.isdisjoint(tables)
        upgraded = Store(conn, CHAT_ID)
        assert set(upgraded.load_unit_results("windows", "cards-v2")) == {"10-20"}
        assert [c.card for c in upgraded.load_candidates("windows", "cards-v2")] == [_card()]


def test_upgrade_drops_unused_columns_without_dropping_live_rows() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        for script in MIGRATIONS[:14]:
            conn.executescript(script)
        conn.execute("PRAGMA user_version = 14")
        conn.execute(
            "INSERT INTO messages VALUES (?, 10, 1000, 1001, 'user1', 'user_1', NULL, 1,"
            " NULL, 'Hello', '{\"star\":2}', 'link', NULL, 'none', NULL)",
            (CHAT_ID,),
        )
        conn.execute("INSERT INTO topics VALUES (?, 2, 'Engine', 200)", (CHAT_ID,))
        conn.execute(
            "INSERT INTO windows VALUES (?, '10-10', 10, 10, 'all', '[10]', '[]', 2, 'h')",
            (CHAT_ID,),
        )
        conn.commit()
        migrate(conn)
        store = Store(conn, CHAT_ID)
        assert store.load_messages()[0].reactions == {"star": 2}
        assert store.load_topics()[0].title == "Engine"
        assert store.load_windows()[0].window_id == "10-10"
        for table, removed in {
            "messages": {"edited", "forwarded", "link"},
            "topics": {"created"},
            "llm_cache": {"created"},
            "windows": {"first_id", "last_id"},
            "unit_results": {"created"},
            "card_candidates": {"tokens"},
        }.items():
            assert removed.isdisjoint(row[1] for row in conn.execute(f"PRAGMA table_info({table})"))


def test_upgrade_replaces_persisted_sentinels_with_nulls() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript("".join(MIGRATIONS[:15]) + "PRAGMA user_version = 15;")
        conn.execute("INSERT INTO dedup_topics VALUES (?, 'Tyres', 1, '', 'reset', 0)", (CHAT_ID,))
        conn.execute(
            "INSERT INTO published_sources VALUES (?, 'source:old', 'd', '', 'h', 'live', 0, '')",
            (CHAT_ID,),
        )
        conn.commit()
        migrate(conn)
        store = Store(conn, CHAT_ID)
        reset = store.load_dedup()["Tyres"]
        assert (reset.cards_hash, reset.request_hash, reset.groups) == (None, None, [])
        source = store.load_sources()[0]
        assert (source.source_id, source.notebook_id, source.embed_command) == (
            "source:old",
            None,
            None,
        )


def test_upgrade_uses_the_same_card_prompt_key_in_results_and_cache() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript("".join(MIGRATIONS[:16]) + "PRAGMA user_version = 16;")
        conn.execute(
            "INSERT INTO unit_results VALUES (?, 'windows', '10-20', 2, 'h', 'r', 'empty', 'chat')",
            (CHAT_ID,),
        )
        conn.execute(
            "INSERT INTO llm_cache VALUES (?, 'h', 'cards-v2', 'model', 'r', 'answer')", (CHAT_ID,)
        )
        conn.commit()
        migrate(conn)
        keys = conn.execute(
            "SELECT prompt_version FROM unit_results INTERSECT SELECT prompt_version FROM llm_cache"
        ).fetchall()
        assert keys == [("cards-v2",)]


def test_reopen_keeps_data(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    with Store.open(path, CHAT_ID) as s:
        s.save_pseudonyms([Pseudonym(key="user1", number=1)])
    with Store.open(path, CHAT_ID) as s:
        assert s.load_pseudonyms() == [Pseudonym(key="user1", number=1)]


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
        ),
        StoredMessage(
            message_id=2,
            date=_at(11),
            from_id="user1000000002",
            author="user_2",
            reply_to_message_id=1,
            media="photo",
            text="[photo] 5W-30 👍",
            reactions={"👍": 2, "🔥": 1},
        ),
    ]
    store.save_messages(reversed(messages))
    assert store.load_messages() == messages
    store.save_messages([messages[0].model_copy(update={"text": "edited"})])
    assert [m.text for m in store.load_messages()] == ["edited", "[photo] 5W-30 👍"]


def _source(source_id: str, **fields: object) -> PublishedSource:
    data: dict[str, object] = {
        "chat_id": CHAT_ID,
        "source_id": source_id,
        "document_key": "Engine oil",
        "notebook_id": "notebook:n1",
        "content_hash": "0f" * 32,
        "state": "pending",
        "published_at": _at(9),
    }
    return PublishedSource.model_validate(data | fields)


def test_sources(store: Store) -> None:
    assert store.load_sources() == []
    old = _source("source:abc123", state="live", published_at=_at(8))
    new = _source("source:def456", embed_command="command:c1")
    store.save_source(new)
    store.save_source(old)
    assert store.load_sources() == [old, new]  # by publishing time
    live = new.model_copy(update={"state": "live"})
    store.save_source(live)
    store.forget_source("source:abc123")
    assert store.load_sources() == [live]
    store.forget_source("source:unknown")
    assert store.load_sources() == [live]


def test_source_of_other_chat_is_rejected(store: Store) -> None:
    with pytest.raises(ValueError, match="belongs to another chat"):
        store.save_source(_source("s", chat_id=1))


def test_sources_of_version_10_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("".join(MIGRATIONS[:10]) + "PRAGMA user_version = 10;")
    conn.execute(
        "INSERT INTO published_sources VALUES (?, ?, ?, ?, ?)",
        (CHAT_ID, "Engine oil", "source:abc123", "0f" * 32, int(_at(9).timestamp())),
    )
    conn.commit()
    conn.close()
    with Store.open(path, CHAT_ID) as s:
        assert s.load_sources() == [_source("source:abc123", notebook_id=None, state="live")]


def test_card_id() -> None:
    assert _card().card_id == f"{CHAT_ID}:10"


@pytest.mark.parametrize(
    "overrides",
    [
        {"consensus": "disputed"},
        {"consensus": "agreed", "dispute": "x"},
        {"anchor_id": 99},  # not among its messages
        {"message_ids": [11, 10]},
        {"suggested_topic": "Brakes"},  # only with the other topic
        {"source_links": []},
        {"date_to": dt.date(2024, 2, 1)},
        {"kind": "fact"},
        {"confirmations": -1},
        {"message_ids": []},
        {"merged_from": [11, 10]},  # must start with the anchor
        {"merged_from": [10, 10]},
        {"merged_from": [10, 12]},  # 12 is not among its messages
    ],
)
def test_invalid_card(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _card(**overrides)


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
        assert {"author", "media"} <= columns
        assert "from_name" not in columns


def test_last_processed_id(store: Store) -> None:
    assert store.last_processed_id() == 0
    store.save_skipped([(5, "service")])
    assert store.last_processed_id() == 5
    store.save_messages(
        [StoredMessage(message_id=3, date=_at(10), from_id="user1", author="user_1", text="x")]
    )
    assert store.last_processed_id() == 5
    store.save_skipped([(2, "service")])
    assert store.last_processed_id() == 5


def test_transaction_is_all_or_nothing(store: Store) -> None:
    message = StoredMessage(message_id=1, date=_at(10), from_id="user1", author="user_1", text="x")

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


def test_unit_results_and_candidates(store: Store) -> None:
    other = _card(anchor_id=11, message_ids=[11], topic="other", suggested_topic="Brakes")
    store.save_unit_result(
        "windows",
        "10-20",
        prompt_version="cards-v1",
        content_hash="h1",
        request_hash="r1",
        status="cards",
        reason="",
        cards=[_card(), other],
    )
    store.save_unit_result(
        "windows",
        "21-30",
        prompt_version="cards-v1",
        content_hash="h2",
        request_hash="r1",
        status="empty",
        reason="chat",
    )
    results = store.load_unit_results("windows", "cards-v1")
    assert results["10-20"] == UnitResult("10-20", "h1", "r1", "cards", "")
    assert results["21-30"] == UnitResult("21-30", "h2", "r1", "empty", "chat")
    assert store.load_unit_results("windows", "cards-v2") == {}
    assert store.load_unit_results("episodes", "cards-v1") == {}
    candidates = store.load_candidates("windows", "cards-v1")
    assert [(c.unit_id, c.position, c.card) for c in candidates] == [
        ("10-20", 0, _card()),
        ("10-20", 1, other),
    ]
    # A new result replaces the unit's candidates.
    store.save_unit_result(
        "windows",
        "10-20",
        prompt_version="cards-v1",
        content_hash="h3",
        request_hash="r1",
        status="empty",
        reason="none",
    )
    assert store.load_candidates("windows", "cards-v1") == []
    store.delete_unit_results("windows", "cards-v1", ["10-20"])
    assert list(store.load_unit_results("windows", "cards-v1")) == ["21-30"]


def test_merged_card_round_trip() -> None:
    card = _card(message_ids=[10, 11, 20, 21], merged_from=[10, 20])
    assert Card.model_validate_json(card.model_dump_json()) == card
    # Cards stored before merging existed read back as not merged.
    data = _card().model_dump(mode="json")
    del data["merged_from"]
    assert Card.model_validate(data).merged_from == []


def test_dedup_results(store: Store) -> None:
    store.save_dedup_topic(
        "Engine oil",
        cards_hash="c1",
        request_hash="r1",
        groups=[[10, 20], [30, 40, 50]],
    )
    merged = _card(message_ids=[10, 11, 20, 21], merged_from=[10, 20])
    store.save_dedup_merge("Engine oil", 0, status="merged", cards=[(merged, 120)])
    store.save_dedup_topic("Tyres", cards_hash="c2", request_hash="r1", groups=[])
    loaded = store.load_dedup()
    assert set(loaded) == {"Engine oil", "Tyres"}
    oil = loaded["Engine oil"]
    assert (oil.cards_hash, oil.request_hash, oil.complete) == ("c1", "r1", False)
    assert [(g.member_ids, g.status, g.cards) for g in oil.groups] == [
        ([10, 20], "merged", [(merged, 120)]),
        ([30, 40, 50], "pending", []),
    ]
    store.save_dedup_merge("Engine oil", 1, status="failed", reason="no valid answer")
    assert store.load_dedup()["Engine oil"].complete
    assert loaded["Tyres"].complete  # no groups: nothing to merge

    # Grouping a topic again forgets its earlier groups and merges.
    store.save_dedup_topic("Engine oil", cards_hash="c3", request_hash="r1", groups=[[10, 30]])
    again = store.load_dedup()["Engine oil"]
    assert [(g.member_ids, g.status, g.cards) for g in again.groups] == [([10, 30], "pending", [])]
    with pytest.raises(ValueError, match="no dedup group 5"):
        store.save_dedup_merge("Engine oil", 5, status="kept")

    store.save_dedup_merge("Engine oil", 0, status="unchecked", reason="recheck failed: x")
    store.replace_dedup_group("Engine oil", 0, [[10], [30, 40]])
    replaced = store.load_dedup()["Engine oil"].groups
    assert [(g.group_no, g.member_ids, g.status) for g in replaced] == [
        (1, [10], "pending"),
        (2, [30, 40], "pending"),
    ]
    assert store.delete_dedup(["Tyres", "Brakes"]) == 1
    assert set(store.load_dedup()) == {"Engine oil"}
    assert store.delete_dedup() == 1
    assert store.load_dedup() == {}
    assert store.conn.execute("SELECT count(*) FROM dedup_groups").fetchone() == (0,)


def test_dedup_of_another_chat_is_not_seen(store: Store) -> None:
    store.save_dedup_topic("Tyres", cards_hash="c", request_hash="r", groups=[[1, 2]])
    other = Store(store.conn, CHAT_ID + 1)
    assert other.load_dedup() == {}
    assert other.delete_dedup() == 0
    assert set(store.load_dedup()) == {"Tyres"}


def test_version_11_rows_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("".join(MIGRATIONS[:11]) + "PRAGMA user_version = 11;")
    conn.execute(
        "INSERT INTO card_candidates VALUES (?, 'windows', '1-60', 2, 0, 10, ?, 99)",
        (CHAT_ID, _card().model_dump_json(exclude={"merged_from"})),
    )
    conn.commit()
    conn.close()
    with Store.open(path, CHAT_ID) as s:
        assert [c.card for c in s.load_candidates("windows", "cards-v2")] == [_card()]
        assert s.load_dedup() == {}


def test_version_12_dedup_rows_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("".join(MIGRATIONS[:12]) + "PRAGMA user_version = 12;")
    conn.execute("INSERT INTO dedup_topics VALUES (?, 'Engine oil', 1, 'c', 'r', 0)", (CHAT_ID,))
    conn.execute(
        "INSERT INTO dedup_groups VALUES (?, 'Engine oil', 0, '[10, 20]', 'failed', 'x')",
        (CHAT_ID,),
    )
    with pytest.raises(sqlite3.IntegrityError):  # v12 knows no 'unchecked'
        conn.execute(
            "INSERT INTO dedup_groups VALUES (?, 'Engine oil', 1, '[30, 40]', 'unchecked', '')",
            (CHAT_ID,),
        )
    conn.commit()
    conn.close()
    with Store.open(path, CHAT_ID) as s:
        (group,) = s.load_dedup()["Engine oil"].groups
        assert (group.member_ids, group.status, group.reason) == ([10, 20], "failed", "x")
        s.save_dedup_merge("Engine oil", 0, status="unchecked", reason="recheck failed: y")
        assert s.load_dedup()["Engine oil"].groups[0].status == "unchecked"
