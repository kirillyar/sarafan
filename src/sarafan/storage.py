"""SQLite state of one chat, kept in `.sarafan/` next to the export."""

import datetime as dt
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Self

from pydantic import TypeAdapter

from sarafan.errors import SarafanError
from sarafan.models import Card, Episode, Pseudonym, PublishedSource, StoredMessage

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
)

SCHEMA_VERSION = len(MIGRATIONS)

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

    @classmethod
    def open(cls, path: Path, chat_id: int) -> Self:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(path)
        except (OSError, sqlite3.Error) as exc:
            raise SarafanError(f"cannot open state database {path}: {exc}") from exc
        try:
            conn.execute("PRAGMA foreign_keys = ON")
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

    # Messages

    def save_messages(self, messages: Iterable[StoredMessage]) -> None:
        rows = (
            (
                self.chat_id,
                m.message_id,
                _to_unix(m.date),
                None if m.edited is None else _to_unix(m.edited),
                m.from_id,
                m.author,
                m.reply_to_message_id,
                int(m.forwarded),
                m.media,
                m.text,
                json.dumps(m.reactions, ensure_ascii=False),
                m.link,
            )
            for m in messages
        )
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO messages (chat_id, message_id, date, edited, from_id,"
                " author, reply_to_message_id, forwarded, media, text, reactions, link)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def load_messages(self) -> list[StoredMessage]:
        rows = self.conn.execute(
            "SELECT message_id, date, edited, from_id, author, reply_to_message_id,"
            " forwarded, media, text, reactions, link FROM messages"
            " WHERE chat_id = ? ORDER BY message_id",
            (self.chat_id,),
        )
        return [
            StoredMessage(
                message_id=r[0],
                date=_from_unix(r[1]),
                edited=None if r[2] is None else _from_unix(r[2]),
                from_id=r[3],
                author=r[4],
                reply_to_message_id=r[5],
                forwarded=bool(r[6]),
                media=r[7],
                text=r[8],
                reactions=_reactions.validate_json(r[9]),
                link=r[10],
            )
            for r in rows
        ]

    # Pseudonyms

    def save_pseudonyms(self, pseudonyms: Iterable[Pseudonym]) -> None:
        rows = ((self.chat_id, p.key, p.number, p.name) for p in pseudonyms)
        with self.conn:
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

    # Episodes

    def save_episodes(self, episodes: Iterable[Episode]) -> None:
        rows = (
            (
                self.chat_id,
                e.episode_id,
                json.dumps(e.message_ids),
                _to_unix(e.date_from),
                _to_unix(e.date_to),
            )
            for e in episodes
        )
        with self.conn:
            self.conn.executemany(
                "INSERT INTO episodes VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT (chat_id, episode_id) DO UPDATE SET"
                " message_ids = excluded.message_ids,"
                " date_from = excluded.date_from, date_to = excluded.date_to",
                rows,
            )

    def load_episodes(self) -> list[Episode]:
        rows = self.conn.execute(
            "SELECT episode_id, message_ids, date_from, date_to FROM episodes"
            " WHERE chat_id = ? ORDER BY episode_id",
            (self.chat_id,),
        )
        return [
            Episode(
                episode_id=r[0],
                message_ids=_int_list.validate_json(r[1]),
                date_from=_from_unix(r[2]),
                date_to=_from_unix(r[3]),
            )
            for r in rows
        ]

    # Cards

    def save_cards(self, cards: Iterable[Card]) -> None:
        rows = []
        for c in cards:
            if c.chat_id != self.chat_id:
                raise ValueError(f"card {c.card_id} belongs to another chat")
            rows.append(
                (
                    c.card_id,
                    c.chat_id,
                    c.episode_id,
                    c.kind,
                    c.question,
                    c.answer,
                    c.conditions,
                    c.consensus,
                    c.dispute_summary,
                    c.confirmations,
                    c.objections,
                    c.date_from.isoformat(),
                    c.date_to.isoformat(),
                    json.dumps(c.message_ids),
                    json.dumps(c.source_links),
                    c.topic,
                )
            )
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO cards VALUES"
                " (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def load_cards(self) -> list[Card]:
        rows = self.conn.execute(
            "SELECT episode_id, kind, question, answer, conditions, consensus,"
            " dispute_summary, confirmations, objections, date_from, date_to,"
            " message_ids, source_links, topic FROM cards"
            " WHERE chat_id = ? ORDER BY episode_id",
            (self.chat_id,),
        )
        return [
            Card(
                chat_id=self.chat_id,
                episode_id=r[0],
                kind=r[1],
                question=r[2],
                answer=r[3],
                conditions=r[4],
                consensus=r[5],
                dispute_summary=r[6],
                confirmations=r[7],
                objections=r[8],
                date_from=dt.date.fromisoformat(r[9]),
                date_to=dt.date.fromisoformat(r[10]),
                message_ids=_int_list.validate_json(r[11]),
                source_links=_str_list.validate_json(r[12]),
                topic=r[13],
            )
            for r in rows
        ]

    # Published sources

    def save_source(self, source: PublishedSource) -> None:
        if source.chat_id != self.chat_id:
            raise ValueError(f"source {source.document_key} belongs to another chat")
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO published_sources VALUES (?, ?, ?, ?, ?)",
                (
                    source.chat_id,
                    source.document_key,
                    source.source_id,
                    source.content_hash,
                    _to_unix(source.published_at),
                ),
            )

    def get_source(self, document_key: str) -> PublishedSource | None:
        row = self.conn.execute(
            "SELECT source_id, content_hash, published_at FROM published_sources"
            " WHERE chat_id = ? AND document_key = ?",
            (self.chat_id, document_key),
        ).fetchone()
        if row is None:
            return None
        return PublishedSource(
            chat_id=self.chat_id,
            document_key=document_key,
            source_id=row[0],
            content_hash=row[1],
            published_at=_from_unix(row[2]),
        )

    def delete_source(self, document_key: str) -> None:
        with self.conn:
            self.conn.execute(
                "DELETE FROM published_sources WHERE chat_id = ? AND document_key = ?",
                (self.chat_id, document_key),
            )
