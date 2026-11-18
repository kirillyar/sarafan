"""Streaming parse of a Telegram export into normalised, pseudonymous messages.

The format is described in docs/telegram-export-format.md.
"""

import datetime as dt
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ijson

from sarafan.errors import SarafanError
from sarafan.models import Pseudonym, StoredMessage, Topic, TopicStatus
from sarafan.storage import Store
from sarafan.workspace import Workspace

RawMessage = dict[str, Any]

BATCH_SIZE = 1000

# media_type value -> marker word; see docs/telegram-export-format.md.
_MEDIA_TYPES = {
    "video_file": "video",
    "animation": "gif",
    "sticker": "sticker",
    "voice_message": "voice",
    "video_message": "video message",
    "audio_file": "audio",
}


# Entity types whose text is personal data and is replaced by a placeholder.
# Phones and emails are kept on purpose (owner's decision).
MASKED_ENTITIES = {
    "bank_card": "[card]",
}

# Media without media_type, recognised by a field; checked in this order.
_MEDIA_FIELDS = (
    ("photo", "photo"),
    ("poll", "poll"),
    ("contact_information", "contact"),
    ("location_information", "location"),
    ("file", "file"),
)


class Pseudonyms:
    """Per-chat pseudonym registry, numbered in order of first appearance."""

    def __init__(self, known: Iterable[Pseudonym] = ()) -> None:
        self._by_key = {p.key: p for p in known}
        self._next = max((p.number for p in self._by_key.values()), default=0) + 1
        self._changed: dict[str, Pseudonym] = {}

    def for_sender(self, from_id: str, name: str | None) -> str:
        """Pseudonym of a sender; remembers the latest non-empty display name."""
        entry = self._get(from_id)
        if name and entry.name != name:
            entry = entry.model_copy(update={"name": name})
            self._by_key[from_id] = entry
            self._changed[from_id] = entry
        return entry.pseudonym

    def for_user_id(self, user_id: int) -> str:
        """Pseudonym of a user referenced by numeric id (a `mention_name`)."""
        return self._get(f"user{user_id}").pseudonym

    def for_username(self, username: str) -> str:
        """Pseudonym of a mentioned `@username`."""
        return self._get("@" + username.lower()).pseudonym

    def take_changes(self) -> list[Pseudonym]:
        """New or renamed entries since the last call."""
        changes = list(self._changed.values())
        self._changed.clear()
        return changes

    def _get(self, key: str) -> Pseudonym:
        entry = self._by_key.get(key)
        if entry is None:
            entry = Pseudonym(key=key, number=self._next)
            self._next += 1
            self._by_key[key] = entry
            self._changed[key] = entry
        return entry


def iter_raw_messages(export: Path) -> Iterator[RawMessage]:
    """Yield the elements of `messages` one by one."""
    try:
        with export.open("rb") as stream:
            yield from ijson.items(stream, "messages.item", use_float=True)
    except OSError as exc:
        raise SarafanError(f"cannot read export {export}: {exc.strerror}") from exc
    except ijson.JSONError as exc:
        raise SarafanError(f"{export} is not valid JSON: {exc}") from exc


def flatten_text(raw: RawMessage, pseudonyms: Pseudonyms) -> str:
    """Plain text of a message with names replaced by pseudonyms.

    `text_entities` covers the whole text in both export shapes, so it is the
    preferred source; `text` is the fallback when entities are missing or
    empty, so text is never silently lost. A `rich_message` replaces both;
    it carries no entities, so names inside it cannot be replaced.
    """
    if "text" not in raw and "text_entities" not in raw:
        return (rich_text(raw) or "").replace("\r\n", "\n").strip()
    entities = raw.get("text_entities") or []
    text = raw.get("text", "")
    if not entities and text:
        if isinstance(text, str):
            entities = [{"type": "plain", "text": text}]
        else:
            entities = [{"type": "plain", "text": p} if isinstance(p, str) else p for p in text]
    parts = [_entity_text(e, pseudonyms) for e in entities]
    return "".join(parts).replace("\r\n", "\n").strip()


def rich_text(raw: RawMessage) -> str | None:
    """Text of a `rich_message` (blocks of plain text), or None.

    Only `plain` text is verified. Any other text type could hold a name with
    a user id that cannot be pseudonymised here, so a message containing one
    is treated as not understood (None). Blocks without text are ignored.
    """
    rich = raw.get("rich_message")
    blocks = rich.get("blocks") if isinstance(rich, dict) else None
    if not isinstance(blocks, list):
        return None
    lines = []
    for block in blocks:
        text = block.get("text") if isinstance(block, dict) else None
        if text is None:
            continue
        if not (
            isinstance(text, dict)
            and text.get("type") == "plain"
            and isinstance(text.get("text"), str)
        ):
            return None
        lines.append(text["text"])
    return "\n".join(lines) if lines else None


def has_text_structure(raw: RawMessage) -> bool:
    """Whether the message text is in a form this parser understands."""
    return "text" in raw or "text_entities" in raw or rich_text(raw) is not None


def _entity_text(entity: RawMessage, pseudonyms: Pseudonyms) -> str:
    kind = entity.get("type")
    text = str(entity.get("text", ""))
    if kind in MASKED_ENTITIES:
        return MASKED_ENTITIES[kind]
    if kind == "mention_name":
        user_id = entity.get("user_id")
        # Without an id the text is a bare display name: never let it through.
        return pseudonyms.for_user_id(user_id) if isinstance(user_id, int) else "[name]"
    if kind == "mention":
        username = text.removeprefix("@")
        if not username or username.lower().endswith("bot"):
            return text
        return "@" + pseudonyms.for_username(username)
    if kind == "text_link":
        href = entity.get("href")
        if href and href != text:
            return f"{text} ({href})"
    return text


def media_marker(raw: RawMessage) -> tuple[str | None, str | None]:
    """Media kind of a message and its text marker; media content is ignored."""
    media_type = raw.get("media_type")
    if media_type is not None:
        kind = _MEDIA_TYPES.get(media_type, "media")
        emoji = raw.get("sticker_emoji") if kind == "sticker" else None
        return kind, f"[{kind} {emoji}]" if emoji else f"[{kind}]"
    for field, kind in _MEDIA_FIELDS:
        if field in raw:
            return kind, _poll_marker(raw[field]) if kind == "poll" else f"[{kind}]"
    return None, None


def _poll_marker(poll: RawMessage) -> str:
    lines = [f"[poll] {poll.get('question', '')}".rstrip()]
    lines.extend(
        f"- {answer.get('text', '')} ({answer.get('voters', 0)})"
        for answer in poll.get("answers", [])
    )
    return "\n".join(lines)


def _reactions(raw: RawMessage) -> dict[str, int]:
    counts: dict[str, int] = {}
    for reaction in raw.get("reactions", []):
        key = reaction.get("emoji") or f"[{reaction.get('type', 'reaction')}]"
        counts[key] = counts.get(key, 0) + int(reaction.get("count", 0))
    return counts


def _timestamp(value: object) -> dt.datetime:
    return dt.datetime.fromtimestamp(int(str(value)), tz=dt.UTC)


def parse_message(
    raw: RawMessage, pseudonyms: Pseudonyms, link: Callable[[int], str]
) -> StoredMessage | None:
    """Normalise one export element; service messages and others yield None."""
    if raw.get("type") != "message":
        return None
    try:
        message_id = int(raw["id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SarafanError(f"message without a valid id: {exc!r}") from exc
    try:
        from_id = str(raw["from_id"])
        date = _timestamp(raw["date_unixtime"])
    except (KeyError, ValueError) as exc:
        raise SarafanError(f"message {message_id}: missing or invalid {exc}") from exc
    # The sender is registered before anyone mentioned in the text.
    author = pseudonyms.for_sender(from_id, raw.get("from"))
    kind, marker = media_marker(raw)
    text = flatten_text(raw, pseudonyms)
    if marker:
        text = f"{marker} {text}" if text else marker
    # A reply into another chat cannot be resolved inside this export.
    reply_to = None if "reply_to_peer_id" in raw else raw.get("reply_to_message_id")
    edited = raw.get("edited_unixtime")
    return StoredMessage(
        message_id=message_id,
        date=date,
        edited=None if edited is None else _timestamp(edited),
        from_id=from_id,
        author=author,
        reply_to_message_id=reply_to,
        forwarded="forwarded_from" in raw,
        media=kind,
        text=text,
        reactions=_reactions(raw),
        link=link(message_id),
    )


class TopicResolver:
    """Forum topic and true reply of each message, in one pass over the export.

    A reply to a `topic_created` message only marks the topic: the message is
    in that topic and is not a reply. A real reply inherits the topic of its
    parent, looked up among this run's messages and then in the database, so
    a chain started in an earlier incremental run continues. No reply field
    means no topic. A reply into another chat or to an id that is not stored
    means the topic is unknown, but only once the chat has a topic; before
    that (no forum, or history before the forum) it means no topic too. See
    docs/telegram-export-format.md.
    """

    def __init__(self, store: Store) -> None:
        self._store = store
        self._topic_ids = {t.topic_id for t in store.load_topics()}
        self._seen: dict[int, tuple[TopicStatus, int | None]] = {}
        self._new_topics: list[Topic] = []

    def add_service(self, raw: RawMessage) -> None:
        if raw.get("action") != "topic_created":
            return
        try:
            created = _timestamp(raw["date_unixtime"])
        except (KeyError, ValueError) as exc:
            raise SarafanError(f"topic {raw['id']}: missing or invalid {exc}") from exc
        topic = Topic(topic_id=raw["id"], title=str(raw.get("title", "")), created=created)
        self._topic_ids.add(topic.topic_id)
        self._new_topics.append(topic)

    def resolve(self, raw: RawMessage, message: StoredMessage) -> StoredMessage:
        reply_to = message.reply_to_message_id
        status: TopicStatus
        topic_id: int | None = None
        # Before the first topic exists (a chat that is not a forum, or history
        # from before the forum) a broken chain cannot hide a topic.
        broken: TopicStatus = "unknown" if self._topic_ids else "none"
        if "reply_to_peer_id" in raw:
            status = broken
        elif reply_to is None:
            status = "none"
        elif reply_to in self._topic_ids:
            status, topic_id, reply_to = "topic", reply_to, None
        else:
            parent = self._seen.get(reply_to) or self._store.message_topic(reply_to)
            status, topic_id = parent if parent is not None else (broken, None)
        self._seen[message.message_id] = (status, topic_id)
        return message.model_copy(
            update={
                "reply_to_message_id": reply_to,
                "topic_status": status,
                "topic_id": topic_id,
            }
        )

    def take_new_topics(self) -> list[Topic]:
        topics = self._new_topics
        self._new_topics = []
        return topics


Classifier = Callable[[RawMessage, StoredMessage], str | None]


@dataclass(frozen=True)
class IngestResult:
    """What one ingest run added; elements already processed are not counted."""

    messages: int
    skipped: int
    already_processed: int


def ingest(workspace: Workspace, classify: Classifier) -> IngestResult:
    """Stream new elements of the export into the workspace database.

    Elements with an id up to the highest one already processed are passed
    over without parsing, so a newer export of the same chat only adds new
    messages (edits and deletions of old ones are ignored). `classify` gives
    the drop reason of each new message, or None to keep it. Service messages
    and unknown element types are recorded as skipped.
    """
    messages = skipped = already = 0
    with workspace.open_store() as store:
        last_id = store.last_processed_id()
        pseudonyms = Pseudonyms(store.load_pseudonyms())
        topics = TopicResolver(store)
        batch: list[StoredMessage] = []
        skipped_batch: list[tuple[int, str]] = []

        def flush() -> None:
            # One transaction, so an interrupted run never records a batch
            # partly: last_processed_id must cover only what was saved.
            with store.transaction():
                store.save_pseudonyms(pseudonyms.take_changes())
                store.save_topics(topics.take_new_topics())
                store.save_messages(batch)
                store.save_skipped(skipped_batch)
            batch.clear()
            skipped_batch.clear()

        for raw in iter_raw_messages(workspace.export):
            raw_id = raw.get("id")
            if not isinstance(raw_id, int) or isinstance(raw_id, bool):
                raise SarafanError(f"export element without a valid id: {raw_id!r}")
            if raw_id <= last_id:
                already += 1
                continue
            message = parse_message(raw, pseudonyms, workspace.config.chat.message_link)
            if message is None:
                skipped += 1
                is_service = raw.get("type") == "service"
                if is_service:
                    topics.add_service(raw)
                skipped_batch.append((raw_id, "service" if is_service else "unsupported"))
            else:
                messages += 1
                message = topics.resolve(raw, message)
                batch.append(message.model_copy(update={"drop_reason": classify(raw, message)}))
            if len(batch) + len(skipped_batch) >= BATCH_SIZE:
                flush()
        flush()
    return IngestResult(messages=messages, skipped=skipped, already_processed=already)
