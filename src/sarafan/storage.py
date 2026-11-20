"""SQLite state of one chat, kept in `.sarafan/` next to the export."""

import datetime as dt
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import TypeAdapter

from sarafan.errors import SarafanError
from sarafan.llm.client import CacheKey, CallRecord
from sarafan.llm.types import Usage
from sarafan.models import (
    Card,
    Pseudonym,
    PublishedSource,
    StoredMessage,
    Topic,
    TopicStatus,
    Window,
)

# MIGRATIONS[n] upgrades a database from user_version n to n + 1.
# Never edit a released migration; append a new one.
MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE messages (
        chat_id INTEGER NOT NULL,
        message_id INTEGER NOT NULL,
        date INTEGER NOT NULL,
        edited INTEGER,
        from_id TEXT NOT NULL,
        from_name TEXT,
        reply_to_message_id INTEGER,
        forwarded INTEGER NOT NULL CHECK (forwarded IN (0, 1)),
        text TEXT NOT NULL,
        reactions TEXT NOT NULL,
        PRIMARY KEY (chat_id, message_id)
    );

    CREATE TABLE episodes (
        chat_id INTEGER NOT NULL,
        episode_id INTEGER NOT NULL,
        message_ids TEXT NOT NULL,
        date_from INTEGER NOT NULL,
        date_to INTEGER NOT NULL,
        PRIMARY KEY (chat_id, episode_id)
    );

    CREATE TABLE cards (
        card_id TEXT NOT NULL UNIQUE,
        chat_id INTEGER NOT NULL,
        episode_id INTEGER NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('qa', 'experience')),
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        conditions TEXT NOT NULL,
        consensus TEXT NOT NULL CHECK (consensus IN ('agreed', 'disputed', 'single')),
        dispute_summary TEXT,
        confirmations INTEGER NOT NULL CHECK (confirmations >= 0),
        objections INTEGER NOT NULL CHECK (objections >= 0),
        date_from TEXT NOT NULL,
        date_to TEXT NOT NULL,
        message_ids TEXT NOT NULL,
        source_links TEXT NOT NULL,
        topic TEXT,
        PRIMARY KEY (chat_id, episode_id),
        FOREIGN KEY (chat_id, episode_id) REFERENCES episodes (chat_id, episode_id)
            ON DELETE CASCADE
    );
    CREATE INDEX cards_topic ON cards (chat_id, topic);

    CREATE TABLE published_sources (
        chat_id INTEGER NOT NULL,
        document_key TEXT NOT NULL,
        source_id TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        published_at INTEGER NOT NULL,
        PRIMARY KEY (chat_id, document_key)
    );
    """,
    # Version 2: messages get pseudonymous authors, a media kind and a source
    # link instead of the real display name. No release ever wrote rows to the
    # version 1 messages table, so it is recreated rather than altered.
    """
    DROP TABLE messages;
    CREATE TABLE messages (
        chat_id INTEGER NOT NULL,
        message_id INTEGER NOT NULL,
        date INTEGER NOT NULL,
        edited INTEGER,
        from_id TEXT NOT NULL,
        author TEXT NOT NULL,
        reply_to_message_id INTEGER,
        forwarded INTEGER NOT NULL CHECK (forwarded IN (0, 1)),
        media TEXT,
        text TEXT NOT NULL,
        reactions TEXT NOT NULL,
        link TEXT NOT NULL,
        PRIMARY KEY (chat_id, message_id)
    );

    CREATE TABLE pseudonyms (
        chat_id INTEGER NOT NULL,
        key TEXT NOT NULL,
        number INTEGER NOT NULL CHECK (number >= 1),
        name TEXT,
        PRIMARY KEY (chat_id, key),
        UNIQUE (chat_id, number)
    );
    """,
    # Version 3: prefilter results and the record of skipped export elements
    # (service messages and unknown types), so incremental runs and stats
    # cover every message id seen. Rows written under version 2 would read as
    # kept without being classified; no CLI command could write them, so
    # none exist.
    """
    ALTER TABLE messages ADD COLUMN drop_reason TEXT;
    CREATE INDEX messages_reply ON messages (chat_id, reply_to_message_id);

    CREATE TABLE skipped (
        chat_id INTEGER NOT NULL,
        message_id INTEGER NOT NULL,
        reason TEXT NOT NULL,
        PRIMARY KEY (chat_id, message_id)
    );
    """,
    # Version 4: forum topics. Topics are only recoverable by walking reply
    # chains during ingest, so rows stored earlier cannot be fixed in place:
    # messages and skipped elements are cleared (which resets the watermark)
    # and the next prefilter run re-ingests the export. Pseudonyms are kept,
    # so every author keeps their number.
    """
    ALTER TABLE messages ADD COLUMN topic_status TEXT NOT NULL DEFAULT 'none'
        CHECK (topic_status IN ('topic', 'none', 'unknown'));
    ALTER TABLE messages ADD COLUMN topic_id INTEGER;
    CREATE INDEX messages_topic ON messages (chat_id, topic_status, topic_id);

    CREATE TABLE topics (
        chat_id INTEGER NOT NULL,
        topic_id INTEGER NOT NULL,
        title TEXT NOT NULL,
        created INTEGER NOT NULL,
        PRIMARY KEY (chat_id, topic_id)
    );

    DELETE FROM messages;
    DELETE FROM skipped;
    """,
    # Version 5: what episode assembly records about each episode. No release
    # wrote episodes before, so the defaults are never read.
    """
    ALTER TABLE episodes ADD COLUMN participants INTEGER NOT NULL DEFAULT 1;
    ALTER TABLE episodes ADD COLUMN topic_status TEXT NOT NULL DEFAULT 'none'
        CHECK (topic_status IN ('topic', 'none', 'unknown'));
    ALTER TABLE episodes ADD COLUMN topic_id INTEGER;
    ALTER TABLE episodes ADD COLUMN content_hash TEXT NOT NULL DEFAULT '';
    """,
    # Version 6: the LLM answer cache and the log of model requests for cost
    # accounting.
    """
    CREATE TABLE llm_cache (
        chat_id INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        model TEXT NOT NULL,
        response TEXT NOT NULL,
        created INTEGER NOT NULL,
        PRIMARY KEY (chat_id, content_hash, prompt_version, model)
    );

    CREATE TABLE llm_calls (
        chat_id INTEGER NOT NULL,
        created INTEGER NOT NULL,
        stage TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        model TEXT NOT NULL,
        input_tokens INTEGER NOT NULL,
        output_tokens INTEGER NOT NULL,
        cache_read_tokens INTEGER NOT NULL,
        cache_write_tokens INTEGER NOT NULL,
        cost REAL NOT NULL,
        outcome TEXT NOT NULL CHECK (outcome IN ('ok', 'invalid', 'truncated'))
    );
    CREATE INDEX llm_calls_stage ON llm_calls (chat_id, stage);
    """,
    # Version 7: the answer cache key also covers the request itself (a hash
    # of instructions, schema and provider options), and refusals are logged.
    # SQLite cannot change a key or a CHECK in place, so both tables are
    # rebuilt and their rows copied. Old cache rows get an empty request hash,
    # which no new request produces, so they are never reused.
    """
    CREATE TABLE llm_cache_v7 (
        chat_id INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        model TEXT NOT NULL,
        request_hash TEXT NOT NULL,
        response TEXT NOT NULL,
        created INTEGER NOT NULL,
        PRIMARY KEY (chat_id, content_hash, prompt_version, model, request_hash)
    );
    INSERT INTO llm_cache_v7
        SELECT chat_id, content_hash, prompt_version, model, '', response, created
        FROM llm_cache;
    DROP TABLE llm_cache;
    ALTER TABLE llm_cache_v7 RENAME TO llm_cache;

    CREATE TABLE llm_calls_v7 (
        chat_id INTEGER NOT NULL,
        created INTEGER NOT NULL,
        stage TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        model TEXT NOT NULL,
        request_hash TEXT NOT NULL,
        input_tokens INTEGER NOT NULL,
        output_tokens INTEGER NOT NULL,
        cache_read_tokens INTEGER NOT NULL,
        cache_write_tokens INTEGER NOT NULL,
        cost REAL NOT NULL,
        outcome TEXT NOT NULL
            CHECK (outcome IN ('ok', 'invalid', 'truncated', 'refused'))
    );
    INSERT INTO llm_calls_v7
        SELECT chat_id, created, stage, content_hash, prompt_version, model, '',
            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost, outcome
        FROM llm_calls;
    DROP TABLE llm_calls;
    ALTER TABLE llm_calls_v7 RENAME TO llm_calls;
    CREATE INDEX llm_calls_stage ON llm_calls (chat_id, stage);
    """,
    # Version 8: windows, the overlapping runs of messages the card model reads.
    """
    CREATE TABLE windows (
        chat_id INTEGER NOT NULL,
        window_id TEXT NOT NULL,
        first_id INTEGER NOT NULL,
        last_id INTEGER NOT NULL,
        stream TEXT NOT NULL,
        message_ids TEXT NOT NULL,
        context_ids TEXT NOT NULL,
        tokens INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        PRIMARY KEY (chat_id, window_id)
    );
    """,
    # Version 9: card extraction per read unit (window or episode). Every
    # unit's result is kept with its reason when it holds no card, and every
    # card candidate is kept, so merges across overlapping units can be
    # reviewed. `request_hash` covers what shapes the answer besides the unit
    # (instructions with the topic list, schema, model). The version 1
    # `cards` table stays unused.
    """
    CREATE TABLE unit_results (
        chat_id INTEGER NOT NULL,
        unit_kind TEXT NOT NULL,
        unit_id TEXT NOT NULL,
        prompt_version INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        request_hash TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('cards', 'empty', 'failed')),
        reason TEXT NOT NULL,
        created INTEGER NOT NULL,
        PRIMARY KEY (chat_id, unit_kind, unit_id, prompt_version)
    );

    CREATE TABLE card_candidates (
        chat_id INTEGER NOT NULL,
        unit_kind TEXT NOT NULL,
        unit_id TEXT NOT NULL,
        prompt_version INTEGER NOT NULL,
        position INTEGER NOT NULL,
        anchor_id INTEGER NOT NULL,
        card TEXT NOT NULL,
        tokens INTEGER NOT NULL,
        PRIMARY KEY (chat_id, unit_kind, unit_id, prompt_version, position)
    );
    CREATE INDEX card_candidates_anchor
        ON card_candidates (chat_id, unit_kind, prompt_version, anchor_id);
    """,
    # Version 10: the kind of a validation failure (the type of the first
    # error) is logged with each invalid answer; earlier rows get "".
    """
    ALTER TABLE llm_calls ADD COLUMN error_kind TEXT NOT NULL DEFAULT '';
    """,
    # Version 11: published sources are keyed by their open-notebook id, so a
    # document can have a new source waiting for its embeddings next to the
    # old one, and a source is recorded (as pending) before it is waited for.
    # The notebook is recorded so a moved notebook publishes again, and the
    # embedding job, so a pending source is deleted only once its job is over.
    # Rows of the version 1 table are copied as live with an unknown notebook
    # ('') and no job.
    """
    CREATE TABLE published_sources_v11 (
        chat_id INTEGER NOT NULL,
        source_id TEXT NOT NULL,
        document_key TEXT NOT NULL,
        notebook_id TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('pending', 'live')),
        published_at INTEGER NOT NULL,
        embed_command TEXT NOT NULL,
        PRIMARY KEY (chat_id, source_id)
    );
    INSERT INTO published_sources_v11
        SELECT chat_id, source_id, document_key, '', content_hash, 'live', published_at, ''
        FROM published_sources;
    DROP TABLE published_sources;
    ALTER TABLE published_sources_v11 RENAME TO published_sources;
    """,
    # Version 12: card deduplication (`sarafan dedup`). Per topic: the hash of
    # the card set it was grouped from and of the requests (prompt version,
    # model, portion size), so publishing can tell a current result from a
    # stale one; the groups of cards the model found; per group the outcome
    # of its merge request and the merged cards. Original cards are never
    # changed, so deleting these rows undoes every merge. New tables only.
    """
    CREATE TABLE dedup_topics (
        chat_id INTEGER NOT NULL,
        topic TEXT NOT NULL,
        prompt_version INTEGER NOT NULL,
        cards_hash TEXT NOT NULL,
        request_hash TEXT NOT NULL,
        created INTEGER NOT NULL,
        PRIMARY KEY (chat_id, topic)
    );

    CREATE TABLE dedup_groups (
        chat_id INTEGER NOT NULL,
        topic TEXT NOT NULL,
        group_no INTEGER NOT NULL,
        member_ids TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('pending', 'merged', 'kept', 'failed')),
        reason TEXT NOT NULL,
        PRIMARY KEY (chat_id, topic, group_no)
    );

    CREATE TABLE dedup_cards (
        chat_id INTEGER NOT NULL,
        topic TEXT NOT NULL,
        group_no INTEGER NOT NULL,
        position INTEGER NOT NULL,
        card TEXT NOT NULL,
        tokens INTEGER NOT NULL,
        PRIMARY KEY (chat_id, topic, group_no, position)
    );
    """,
    # Version 13: a dedup group whose recheck failed has a status of its own,
    # 'unchecked', so the next run tries it again. SQLite cannot change a
    # CHECK constraint, so dedup_groups is copied into a new table; every row
    # is kept as it is.
    """
    CREATE TABLE dedup_groups_v13 (
        chat_id INTEGER NOT NULL,
        topic TEXT NOT NULL,
        group_no INTEGER NOT NULL,
        member_ids TEXT NOT NULL,
        status TEXT NOT NULL
            CHECK (status IN ('pending', 'merged', 'kept', 'failed', 'unchecked')),
        reason TEXT NOT NULL,
        PRIMARY KEY (chat_id, topic, group_no)
    );
    INSERT INTO dedup_groups_v13
        SELECT chat_id, topic, group_no, member_ids, status, reason FROM dedup_groups;
    DROP TABLE dedup_groups;
    ALTER TABLE dedup_groups_v13 RENAME TO dedup_groups;
    """,
    # Version 14: remove the obsolete episode assembly and the unused v1
    # cards table. Keep extracted answers and candidates in their own tables.
    """
    DROP TABLE cards;
    DROP TABLE episodes;
    """,
    # Version 15: remove unused metadata and values derived from live data.
    """
    ALTER TABLE messages DROP COLUMN edited;
    ALTER TABLE messages DROP COLUMN forwarded;
    ALTER TABLE messages DROP COLUMN link;
    ALTER TABLE topics DROP COLUMN created;
    ALTER TABLE llm_cache DROP COLUMN created;
    ALTER TABLE windows DROP COLUMN first_id;
    ALTER TABLE windows DROP COLUMN last_id;
    ALTER TABLE unit_results DROP COLUMN created;
    ALTER TABLE card_candidates DROP COLUMN tokens;
    """,
    # Version 16: nullable unknown source fields and reset hashes. The dedup
    # request hash already identifies the prompt version.
    """
    CREATE TABLE published_sources_v16 (
        chat_id INTEGER NOT NULL,
        source_id TEXT NOT NULL,
        document_key TEXT NOT NULL,
        notebook_id TEXT,
        content_hash TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('pending', 'live')),
        published_at INTEGER NOT NULL,
        embed_command TEXT,
        PRIMARY KEY (chat_id, source_id)
    );
    INSERT INTO published_sources_v16
        SELECT chat_id, source_id, document_key, NULLIF(notebook_id, ''), content_hash,
            state, published_at, NULLIF(embed_command, '')
        FROM published_sources;
    DROP TABLE published_sources;
    ALTER TABLE published_sources_v16 RENAME TO published_sources;

    CREATE TABLE dedup_topics_v16 (
        chat_id INTEGER NOT NULL,
        topic TEXT NOT NULL,
        cards_hash TEXT,
        request_hash TEXT,
        CHECK ((cards_hash IS NULL) = (request_hash IS NULL)),
        PRIMARY KEY (chat_id, topic)
    );
    INSERT INTO dedup_topics_v16
        SELECT chat_id, topic, CASE WHEN request_hash = 'reset' THEN NULL ELSE cards_hash END,
            NULLIF(request_hash, 'reset') FROM dedup_topics;
    DROP TABLE dedup_topics;
    ALTER TABLE dedup_topics_v16 RENAME TO dedup_topics;
    """,
    # Version 17: use the existing cache's textual card prompt key for
    # extracted window and legacy episode results. Cache keys stay unchanged.
    """
    CREATE TABLE unit_results_v17 (
        chat_id INTEGER NOT NULL,
        unit_kind TEXT NOT NULL,
        unit_id TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        request_hash TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('cards', 'empty', 'failed')),
        reason TEXT NOT NULL,
        PRIMARY KEY (chat_id, unit_kind, unit_id, prompt_version)
    );
    INSERT INTO unit_results_v17
        SELECT chat_id, unit_kind, unit_id, 'cards-v' || prompt_version, content_hash,
            request_hash, status, reason FROM unit_results;
    DROP TABLE unit_results;
    ALTER TABLE unit_results_v17 RENAME TO unit_results;

    CREATE TABLE card_candidates_v17 (
        chat_id INTEGER NOT NULL,
        unit_kind TEXT NOT NULL,
        unit_id TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        position INTEGER NOT NULL,
        anchor_id INTEGER NOT NULL,
        card TEXT NOT NULL,
        PRIMARY KEY (chat_id, unit_kind, unit_id, prompt_version, position)
    );
    INSERT INTO card_candidates_v17
        SELECT chat_id, unit_kind, unit_id, 'cards-v' || prompt_version, position, anchor_id,
            card FROM card_candidates;
    DROP TABLE card_candidates;
    ALTER TABLE card_candidates_v17 RENAME TO card_candidates;
    CREATE INDEX card_candidates_anchor
        ON card_candidates (chat_id, unit_kind, prompt_version, anchor_id);
    """,
    # Version 18: stage inputs are independent of the model's request keys.
    """
    CREATE TABLE stage_inputs (
        chat_id INTEGER NOT NULL,
        stage TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        PRIMARY KEY (chat_id, stage)
    );
    """,
)

SCHEMA_VERSION = len(MIGRATIONS)


@dataclass(frozen=True)
class UnitResult:
    unit_id: str
    content_hash: str
    request_hash: str  # the request the unit was sent as, its rendered turn included
    status: str  # "cards", "empty" or "failed"
    reason: str


@dataclass(frozen=True)
class CardCandidate:
    """A card as extracted from one unit; overlapping units may repeat it."""

    unit_id: str
    position: int
    card: Card


# pending: no merge answer yet; merged; kept: the model merged nothing;
# failed: the merge request failed; unchecked: a joined group whose recheck
# failed. Failed and unchecked groups keep their cards as they are and are
# tried again by the next run.
DedupStatus = Literal["pending", "merged", "kept", "failed", "unchecked"]


@dataclass(frozen=True)
class DedupGroup:
    """Cards of one topic the model grouped as the same question, and their merge."""

    group_no: int
    member_ids: list[int]  # anchor ids of the grouped cards
    status: DedupStatus
    reason: str  # why a merge or recheck failed, or the cards were kept apart
    cards: list[tuple[Card, int]]  # merged cards with their tokens in document form


@dataclass(frozen=True)
class DedupTopic:
    topic: str
    cards_hash: str | None  # of the topic's card set the groups were found in
    request_hash: str | None  # None means this topic was reset
    groups: list[DedupGroup]

    @property
    def complete(self) -> bool:
        """Every group has its merge answer (or failed, or its recheck did)."""
        return all(group.status != "pending" for group in self.groups)


@dataclass(frozen=True)
class LLMTotals:
    stage: str
    model: str
    requests: int
    failed: int  # answers that failed validation, were cut off or were refused
    usage: Usage
    cost: float


_int_list = TypeAdapter(list[int])
_str_list = TypeAdapter(list[str])
_reactions = TypeAdapter(dict[str, int])


def _to_unix(value: dt.datetime) -> int:
    return int(value.timestamp())


def _from_unix(value: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(value, tz=dt.UTC)


def migrate(conn: sqlite3.Connection) -> None:
    """Bring the schema to SCHEMA_VERSION; each step runs in one transaction."""
    (version,) = conn.execute("PRAGMA user_version").fetchone()
    if version > SCHEMA_VERSION:
        raise SarafanError(
            f"state database has schema version {version}, newer than this "
            f"sarafan supports ({SCHEMA_VERSION}); upgrade sarafan"
        )
    for target in range(version + 1, SCHEMA_VERSION + 1):
        script = MIGRATIONS[target - 1]
        try:
            conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {target};\nCOMMIT;")
        except sqlite3.Error:
            if conn.in_transaction:
                conn.rollback()
            raise


class Store:
    """Typed access to the state database of one chat."""

    def __init__(self, conn: sqlite3.Connection, chat_id: int) -> None:
        self.conn = conn
        self.chat_id = chat_id
        self._depth = 0

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit on success, roll back on error; nested calls join the outer one."""
        if self._depth:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        self._depth = 1
        try:
            with self.conn:
                yield
        finally:
            self._depth = 0

    @classmethod
    def open(cls, path: Path, chat_id: int) -> Self:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(path)
        except (OSError, sqlite3.Error) as exc:
            raise SarafanError(f"cannot open state database {path}: {exc}") from exc
        try:
            migrate(conn)
        except sqlite3.DatabaseError as exc:
            conn.close()
            raise SarafanError(f"{path} is not a usable state database: {exc}") from exc
        except Exception:
            conn.close()
            raise
        return cls(conn, chat_id)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def load_stage_input(self, stage: str) -> str | None:
        row = self.conn.execute(
            "SELECT fingerprint FROM stage_inputs WHERE chat_id = ? AND stage = ?",
            (self.chat_id, stage),
        ).fetchone()
        return None if row is None else str(row[0])

    def save_stage_input(self, stage: str, fingerprint: str) -> None:
        with self.transaction():
            self.conn.execute(
                "INSERT OR REPLACE INTO stage_inputs VALUES (?, ?, ?)",
                (self.chat_id, stage, fingerprint),
            )

    # Messages

    def save_messages(self, messages: Iterable[StoredMessage]) -> None:
        rows = (
            (
                self.chat_id,
                m.message_id,
                _to_unix(m.date),
                m.from_id,
                m.author,
                m.reply_to_message_id,
                m.media,
                m.text,
                json.dumps(m.reactions, ensure_ascii=False),
                m.drop_reason,
                m.topic_status,
                m.topic_id,
            )
            for m in messages
        )
        with self.transaction():
            self.conn.executemany(
                "INSERT OR REPLACE INTO messages (chat_id, message_id, date, from_id,"
                " author, reply_to_message_id, media, text, reactions,"
                " drop_reason, topic_status, topic_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def load_messages(self) -> list[StoredMessage]:
        rows = self.conn.execute(
            "SELECT message_id, date, from_id, author, reply_to_message_id,"
            " media, text, reactions, drop_reason, topic_status, topic_id"
            " FROM messages"
            " WHERE chat_id = ? ORDER BY message_id",
            (self.chat_id,),
        )
        return [
            StoredMessage(
                message_id=r[0],
                date=_from_unix(r[1]),
                from_id=r[2],
                author=r[3],
                reply_to_message_id=r[4],
                media=r[5],
                text=r[6],
                reactions=_reactions.validate_json(r[7]),
                drop_reason=r[8],
                topic_status=r[9],
                topic_id=r[10],
            )
            for r in rows
        ]

    def message_topic(self, message_id: int) -> tuple[TopicStatus, int | None] | None:
        """Topic of a stored message, or None if the id is not stored."""
        row = self.conn.execute(
            "SELECT topic_status, topic_id FROM messages WHERE chat_id = ? AND message_id = ?",
            (self.chat_id, message_id),
        ).fetchone()
        return None if row is None else (row[0], row[1])

    def save_topics(self, topics: Iterable[Topic]) -> None:
        rows = ((self.chat_id, t.topic_id, t.title) for t in topics)
        with self.transaction():
            self.conn.executemany("INSERT OR REPLACE INTO topics VALUES (?, ?, ?)", rows)

    def load_topics(self) -> list[Topic]:
        rows = self.conn.execute(
            "SELECT topic_id, title FROM topics WHERE chat_id = ? ORDER BY topic_id",
            (self.chat_id,),
        )
        return [Topic(topic_id=r[0], title=r[1]) for r in rows]

    def count_by_topic(self) -> list[tuple[TopicStatus, int | None, int, int]]:
        """(status, topic id, messages, kept messages) per topic, in topic id order."""
        rows = self.conn.execute(
            "SELECT topic_status, topic_id, count(*), count(*) - count(drop_reason)"
            " FROM messages WHERE chat_id = ? GROUP BY topic_status, topic_id"
            " ORDER BY topic_status = 'topic' DESC, topic_id, topic_status",
            (self.chat_id,),
        )
        return [(r[0], r[1], r[2], r[3]) for r in rows]

    def save_skipped(self, skipped: Iterable[tuple[int, str]]) -> None:
        """Record export elements that are not messages: (message id, reason)."""
        rows = ((self.chat_id, message_id, reason) for message_id, reason in skipped)
        with self.transaction():
            self.conn.executemany("INSERT OR REPLACE INTO skipped VALUES (?, ?, ?)", rows)

    def last_processed_id(self) -> int:
        """Highest message id already stored or skipped; 0 for a new chat."""
        (value,) = self.conn.execute(
            "SELECT max(id) FROM (SELECT max(message_id) AS id FROM messages WHERE chat_id = ?"
            " UNION ALL SELECT max(message_id) FROM skipped WHERE chat_id = ?)",
            (self.chat_id, self.chat_id),
        ).fetchone()
        return int(value or 0)

    def mark_listed_senders(self, from_ids: Iterable[str], reason: str) -> None:
        """Make `reason` apply exactly to the kept messages of `from_ids`.

        Messages dropped earlier for the same reason whose sender is no longer
        listed are kept again; other drop reasons are left alone.
        """
        ids = sorted(set(from_ids))
        placeholders = ", ".join("?" * len(ids))
        with self.transaction():
            self.conn.execute(
                "UPDATE messages SET drop_reason = NULL WHERE chat_id = ? AND drop_reason = ?",
                (self.chat_id, reason),
            )
            if ids:
                self.conn.execute(
                    "UPDATE messages SET drop_reason = ? WHERE chat_id = ?"
                    f" AND drop_reason IS NULL AND from_id IN ({placeholders})",
                    (reason, self.chat_id, *ids),
                )

    def count_by_reason(self) -> dict[str | None, int]:
        """Messages and skipped elements per drop reason; None is kept."""
        rows = self.conn.execute(
            "SELECT drop_reason, count(*) FROM messages WHERE chat_id = ? GROUP BY drop_reason"
            " UNION ALL"
            " SELECT reason, count(*) FROM skipped WHERE chat_id = ? GROUP BY reason",
            (self.chat_id, self.chat_id),
        )
        counts: dict[str | None, int] = {}
        for reason, count in rows:
            counts[reason] = counts.get(reason, 0) + count
        return counts

    def named_senders(self) -> list[tuple[str, str, int]]:
        """(from_id, display name, message count) of senders with a known name.

        Real display names: for local output only, never for anything sent out.
        """
        rows = self.conn.execute(
            "SELECT p.key, p.name, count(m.message_id) FROM pseudonyms p"
            " JOIN messages m ON m.chat_id = p.chat_id AND m.from_id = p.key"
            " WHERE p.chat_id = ? AND p.name IS NOT NULL"
            " GROUP BY p.key, p.name ORDER BY count(m.message_id) DESC, p.key",
            (self.chat_id,),
        )
        return [(key, name, count) for key, name, count in rows]

    def iter_unanswered_kept(self) -> Iterable[tuple[int, str]]:
        """(id, text) of kept messages that are not replies and got no reply."""
        return self.conn.execute(
            "SELECT m.message_id, m.text FROM messages m"
            " WHERE m.chat_id = ? AND m.drop_reason IS NULL"
            " AND m.reply_to_message_id IS NULL AND NOT EXISTS ("
            " SELECT 1 FROM messages r WHERE r.chat_id = m.chat_id"
            " AND r.reply_to_message_id = m.message_id)"
            " ORDER BY m.message_id",
            (self.chat_id,),
        )

    # Pseudonyms

    def save_pseudonyms(self, pseudonyms: Iterable[Pseudonym]) -> None:
        rows = ((self.chat_id, p.key, p.number, p.name) for p in pseudonyms)
        with self.transaction():
            self.conn.executemany(
                "INSERT INTO pseudonyms (chat_id, key, number, name) VALUES (?, ?, ?, ?)"
                " ON CONFLICT (chat_id, key) DO UPDATE SET name = excluded.name",
                rows,
            )

    def load_pseudonyms(self) -> list[Pseudonym]:
        rows = self.conn.execute(
            "SELECT key, number, name FROM pseudonyms WHERE chat_id = ? ORDER BY number",
            (self.chat_id,),
        )
        return [Pseudonym(key=r[0], number=r[1], name=r[2]) for r in rows]

    # LLM cache and cost log (sarafan.llm.client's ResponseCache and CallRecorder)

    def get(self, key: CacheKey) -> str | None:
        row = self.conn.execute(
            "SELECT response FROM llm_cache WHERE chat_id = ? AND content_hash = ?"
            " AND prompt_version = ? AND model = ? AND request_hash = ?",
            (self.chat_id, key.content_hash, key.prompt_version, key.model, key.request_hash),
        ).fetchone()
        return None if row is None else str(row[0])

    def put(self, key: CacheKey, response: str) -> None:
        with self.transaction():
            self.conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?, ?)",
                (
                    self.chat_id,
                    key.content_hash,
                    key.prompt_version,
                    key.model,
                    key.request_hash,
                    response,
                ),
            )

    def record(self, call: CallRecord) -> None:
        with self.transaction():
            self.conn.execute(
                "INSERT INTO llm_calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.chat_id,
                    _to_unix(call.created),
                    call.stage,
                    call.key.content_hash,
                    call.key.prompt_version,
                    call.key.model,
                    call.key.request_hash,
                    call.usage.input,
                    call.usage.output,
                    call.usage.cache_read,
                    call.usage.cache_write,
                    call.cost,
                    call.outcome,
                    call.error_kind,
                ),
            )

    def llm_totals(self) -> list[LLMTotals]:
        """Requests, tokens and cost per stage and model."""
        rows = self.conn.execute(
            "SELECT stage, model, count(*), sum(outcome != 'ok'), sum(input_tokens),"
            " sum(output_tokens), sum(cache_read_tokens), sum(cache_write_tokens), sum(cost)"
            " FROM llm_calls WHERE chat_id = ? GROUP BY stage, model ORDER BY stage, model",
            (self.chat_id,),
        )
        return [
            LLMTotals(
                stage=r[0],
                model=r[1],
                requests=r[2],
                failed=r[3],
                usage=Usage(r[4], r[5], r[6], r[7]),
                cost=r[8],
            )
            for r in rows
        ]

    def invalid_kinds(self) -> dict[str, dict[str, int]]:
        """Invalid answers per stage and error kind."""
        rows = self.conn.execute(
            "SELECT stage, error_kind, count(*) FROM llm_calls"
            " WHERE chat_id = ? AND outcome = 'invalid'"
            " GROUP BY stage, error_kind ORDER BY stage, count(*) DESC, error_kind",
            (self.chat_id,),
        )
        kinds: dict[str, dict[str, int]] = {}
        for stage, kind, count in rows:
            kinds.setdefault(stage, {})[kind or "unknown"] = count
        return kinds

    def cached_answers(self) -> int:
        (count,) = self.conn.execute(
            "SELECT count(*) FROM llm_cache WHERE chat_id = ?", (self.chat_id,)
        ).fetchone()
        return int(count)

    @contextmanager
    def prune(
        self, card_prompt: str, other_prompts: tuple[str, ...], *, apply: bool
    ) -> Iterator[dict[str, int]]:
        """Preview obsolete rows. With apply, delete the counted rows on success."""
        active = (card_prompt, *other_prompts)
        placeholders = ", ".join("?" for _ in active)
        cache_filter = (
            "request_hash = '' OR ((prompt_version GLOB 'cards-v[0-9]*'"
            " OR prompt_version GLOB 'topics-*-v[0-9]*'"
            " OR prompt_version GLOB 'dedup-*-v[0-9]*')"
            f" AND prompt_version NOT IN ({placeholders}))"
        )
        retired_unit = "unit_kind = 'episodes' OR prompt_version != ?"
        tables = (
            ("unit_results", retired_unit, (card_prompt,)),
            ("card_candidates", retired_unit, (card_prompt,)),
            ("llm_cache", cache_filter, active),
        )
        with self.transaction():
            if apply:
                self.conn.execute("BEGIN IMMEDIATE")
            counts = {}
            for table, condition, params in tables:
                (count,) = self.conn.execute(
                    f"SELECT count(*) FROM {table} WHERE chat_id = ? AND ({condition})",
                    (self.chat_id, *params),
                ).fetchone()
                counts[table] = int(count)
            yield counts
            if apply:
                for table, condition, params in tables:
                    self.conn.execute(
                        f"DELETE FROM {table} WHERE chat_id = ? AND ({condition})",
                        (self.chat_id, *params),
                    )

    # Windows

    def save_windows(self, windows: Iterable[Window]) -> None:
        rows = (
            (
                self.chat_id,
                w.window_id,
                w.stream,
                json.dumps(w.message_ids),
                json.dumps(w.context_ids),
                w.tokens,
                w.content_hash,
            )
            for w in windows
        )
        with self.transaction():
            self.conn.executemany(
                "INSERT OR REPLACE INTO windows VALUES (?, ?, ?, ?, ?, ?, ?)", rows
            )

    def load_windows(self) -> list[Window]:
        rows = self.conn.execute(
            "SELECT stream, message_ids, context_ids, tokens, content_hash"
            " FROM windows WHERE chat_id = ?"
            " ORDER BY json_extract(message_ids, '$[0]'), json_extract(message_ids, '$[#-1]')",
            (self.chat_id,),
        )
        return [
            Window(
                stream=r[0],
                message_ids=_int_list.validate_json(r[1]),
                context_ids=_int_list.validate_json(r[2]),
                tokens=r[3],
                content_hash=r[4],
            )
            for r in rows
        ]

    def delete_windows(self, window_ids: Iterable[str]) -> None:
        rows = ((self.chat_id, window_id) for window_id in window_ids)
        with self.transaction():
            self.conn.executemany("DELETE FROM windows WHERE chat_id = ? AND window_id = ?", rows)

    # Card extraction

    def save_unit_result(  # noqa: PLR0913 - one row of the extraction log
        self,
        unit_kind: str,
        unit_id: str,
        *,
        prompt_version: str,
        content_hash: str,
        request_hash: str,
        status: str,
        reason: str,
        cards: Iterable[Card] = (),
    ) -> None:
        """Replace a unit's result and its card candidates."""
        key = (self.chat_id, unit_kind, unit_id, prompt_version)
        with self.transaction():
            self.conn.execute(
                "DELETE FROM card_candidates WHERE chat_id = ? AND unit_kind = ?"
                " AND unit_id = ? AND prompt_version = ?",
                key,
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO unit_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (*key, content_hash, request_hash, status, reason),
            )
            self.conn.executemany(
                "INSERT INTO card_candidates VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    (*key, position, card.anchor_id, card.model_dump_json())
                    for position, card in enumerate(cards)
                ),
            )

    def load_unit_results(self, unit_kind: str, prompt_version: str) -> dict[str, UnitResult]:
        rows = self.conn.execute(
            "SELECT unit_id, content_hash, request_hash, status, reason FROM unit_results"
            " WHERE chat_id = ? AND unit_kind = ? AND prompt_version = ?",
            (self.chat_id, unit_kind, prompt_version),
        )
        return {r[0]: UnitResult(*r) for r in rows}

    def load_candidates(self, unit_kind: str, prompt_version: str) -> list[CardCandidate]:
        rows = self.conn.execute(
            "SELECT unit_id, position, card FROM card_candidates"
            " WHERE chat_id = ? AND unit_kind = ? AND prompt_version = ?"
            " ORDER BY anchor_id, unit_id, position",
            (self.chat_id, unit_kind, prompt_version),
        )
        return [CardCandidate(r[0], r[1], Card.model_validate_json(r[2])) for r in rows]

    def delete_unit_results(
        self, unit_kind: str, prompt_version: str, unit_ids: Iterable[str]
    ) -> None:
        rows = [(self.chat_id, unit_kind, unit_id, prompt_version) for unit_id in unit_ids]
        with self.transaction():
            for table in ("card_candidates", "unit_results"):
                self.conn.executemany(
                    f"DELETE FROM {table} WHERE chat_id = ? AND unit_kind = ?"
                    " AND unit_id = ? AND prompt_version = ?",
                    rows,
                )

    # Published sources

    def save_source(self, source: PublishedSource) -> None:
        """Insert or replace the record of one source created by sarafan."""
        if source.chat_id != self.chat_id:
            raise ValueError(f"source {source.source_id} belongs to another chat")
        with self.transaction():
            self.conn.execute(
                "INSERT OR REPLACE INTO published_sources VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    source.chat_id,
                    source.source_id,
                    source.document_key,
                    source.notebook_id,
                    source.content_hash,
                    source.state,
                    _to_unix(source.published_at),
                    source.embed_command,
                ),
            )

    def load_sources(self) -> list[PublishedSource]:
        """Every source sarafan created for this chat and has not deleted yet."""
        rows = self.conn.execute(
            "SELECT source_id, document_key, notebook_id, content_hash, state, published_at,"
            " embed_command FROM published_sources WHERE chat_id = ?"
            " ORDER BY published_at, source_id",
            (self.chat_id,),
        )
        return [
            PublishedSource(
                chat_id=self.chat_id,
                source_id=r[0],
                document_key=r[1],
                notebook_id=r[2],
                content_hash=r[3],
                state=r[4],
                published_at=_from_unix(r[5]),
                embed_command=r[6],
            )
            for r in rows
        ]

    def forget_source(self, source_id: str) -> None:
        with self.transaction():
            self.conn.execute(
                "DELETE FROM published_sources WHERE chat_id = ? AND source_id = ?",
                (self.chat_id, source_id),
            )

    # Deduplication

    def save_dedup_topic(
        self,
        topic: str,
        *,
        cards_hash: str | None,
        request_hash: str | None,
        groups: Iterable[list[int]],
    ) -> None:
        """Replace a topic's grouping; every group starts pending, earlier merges go."""
        key = (self.chat_id, topic)
        with self.transaction():
            self._delete_dedup(topic)
            self.conn.execute(
                "INSERT INTO dedup_topics VALUES (?, ?, ?, ?)",
                (*key, cards_hash, request_hash),
            )
            self.conn.executemany(
                "INSERT INTO dedup_groups VALUES (?, ?, ?, ?, 'pending', '')",
                ((*key, group_no, json.dumps(members)) for group_no, members in enumerate(groups)),
            )

    def save_dedup_merge(
        self,
        topic: str,
        group_no: int,
        *,
        status: DedupStatus,
        reason: str = "",
        cards: Iterable[tuple[Card, int]] = (),
    ) -> None:
        """Record the merge answer of one group: its merged cards with their tokens."""
        key = (self.chat_id, topic, group_no)
        with self.transaction():
            updated = self.conn.execute(
                "UPDATE dedup_groups SET status = ?, reason = ?"
                " WHERE chat_id = ? AND topic = ? AND group_no = ?",
                (status, reason, *key),
            )
            if updated.rowcount != 1:
                raise ValueError(f"no dedup group {group_no} in topic {topic!r}")
            self.conn.execute(
                "DELETE FROM dedup_cards WHERE chat_id = ? AND topic = ? AND group_no = ?", key
            )
            self.conn.executemany(
                "INSERT INTO dedup_cards VALUES (?, ?, ?, ?, ?, ?)",
                (
                    (*key, position, card.model_dump_json(), tokens)
                    for position, (card, tokens) in enumerate(cards)
                ),
            )

    def replace_dedup_group(self, topic: str, group_no: int, groups: Iterable[list[int]]) -> None:
        """Put these groups (pending) in place of one group, e.g. after a recheck."""
        key = (self.chat_id, topic)
        with self.transaction():
            for table in ("dedup_cards", "dedup_groups"):
                self.conn.execute(
                    f"DELETE FROM {table} WHERE chat_id = ? AND topic = ? AND group_no = ?",
                    (*key, group_no),
                )
            (last,) = self.conn.execute(
                "SELECT max(group_no) FROM dedup_groups WHERE chat_id = ? AND topic = ?", key
            ).fetchone()
            first = max(group_no, -1 if last is None else last) + 1
            self.conn.executemany(
                "INSERT INTO dedup_groups VALUES (?, ?, ?, ?, 'pending', '')",
                (
                    (*key, number, json.dumps(members))
                    for number, members in enumerate(groups, start=first)
                ),
            )

    def load_dedup(self) -> dict[str, DedupTopic]:
        """Every topic's grouping and merges, by topic."""
        merged: dict[tuple[str, int], list[tuple[Card, int]]] = {}
        for topic, group_no, card, tokens in self.conn.execute(
            "SELECT topic, group_no, card, tokens FROM dedup_cards WHERE chat_id = ?"
            " ORDER BY topic, group_no, position",
            (self.chat_id,),
        ):
            merged.setdefault((topic, group_no), []).append(
                (Card.model_validate_json(card), tokens)
            )
        groups: dict[str, list[DedupGroup]] = {}
        for topic, group_no, members, status, reason in self.conn.execute(
            "SELECT topic, group_no, member_ids, status, reason FROM dedup_groups"
            " WHERE chat_id = ? ORDER BY topic, group_no",
            (self.chat_id,),
        ):
            groups.setdefault(topic, []).append(
                DedupGroup(
                    group_no,
                    _int_list.validate_json(members),
                    status,
                    reason,
                    merged.get((topic, group_no), []),
                )
            )
        rows = self.conn.execute(
            "SELECT topic, cards_hash, request_hash FROM dedup_topics"
            " WHERE chat_id = ? ORDER BY topic",
            (self.chat_id,),
        )
        return {r[0]: DedupTopic(r[0], r[1], r[2], groups.get(r[0], [])) for r in rows}

    def delete_dedup(self, topics: Iterable[str] | None = None) -> int:
        """Forget the dedup results of these topics (all when None); originals stay.

        Returns how many topics had results.
        """
        with self.transaction():
            if topics is None:
                topics = [
                    r[0]
                    for r in self.conn.execute(
                        "SELECT topic FROM dedup_topics WHERE chat_id = ?", (self.chat_id,)
                    )
                ]
            return sum(self._delete_dedup(topic) for topic in topics)

    def _delete_dedup(self, topic: str) -> int:
        key = (self.chat_id, topic)
        for table in ("dedup_cards", "dedup_groups"):
            self.conn.execute(f"DELETE FROM {table} WHERE chat_id = ? AND topic = ?", key)
        return self.conn.execute(
            "DELETE FROM dedup_topics WHERE chat_id = ? AND topic = ?", key
        ).rowcount
