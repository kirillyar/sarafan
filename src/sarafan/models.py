"""Entities stored in the workspace database."""

import datetime as dt
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

CardKind = Literal["qa", "experience"]
# Forum topic of a message: in a known topic, in no topic (General, history
# before the forum, or a chat that is not a forum), or not recoverable
# (reply chain broken or leaving the chat).
TopicStatus = Literal["topic", "none", "unknown"]
Consensus = Literal["agreed", "disputed", "single"]
OTHER_TOPIC = "other"  # the catch-all topic; it always exists


class _Entity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StoredMessage(_Entity):
    """One regular message of the export, normalised for later stages.

    `from_id` is the local key of the sender and never leaves the machine;
    `author` is its pseudonym. `text` already has names replaced and a media
    marker such as `[photo]` in front when the message carries media.
    `drop_reason` is set by the prefilter; None means the message is kept.
    `reply_to_message_id` is the true reply: a forum post that only marks its
    topic is not a reply.
    """

    message_id: int
    date: AwareDatetime
    edited: AwareDatetime | None = None
    from_id: str
    author: str
    reply_to_message_id: int | None = None
    forwarded: bool = False
    media: str | None = None
    text: str
    reactions: dict[str, int] = Field(default_factory=dict)
    link: str
    drop_reason: str | None = None
    topic_status: TopicStatus = "none"
    topic_id: int | None = None

    @model_validator(mode="after")
    def _check_topic(self) -> Self:
        if (self.topic_status == "topic") != (self.topic_id is not None):
            raise ValueError("topic_id is set exactly when topic_status is 'topic'")
        return self


class Topic(_Entity):
    """A forum topic; its id is the id of its `topic_created` service message."""

    topic_id: int
    title: str
    created: AwareDatetime


class Pseudonym(_Entity):
    """Local mapping from a person key to its per-chat pseudonym number.

    `key` is a sender id (`user123`, `channel456`) or a mentioned username
    (`@name`, lowercased). `name` is the last seen display name; it stays in
    the local database only.
    """

    key: str
    number: int = Field(ge=1)
    name: str | None = None

    @property
    def pseudonym(self) -> str:
        return f"user_{self.number}"


class Episode(_Entity):
    """A discussion: a question and its replies, keyed by its first message.

    `message_ids` are the kept messages only, in id order. `content_hash`
    changes whenever the text the LLM would see changes; it keys the cache.
    """

    episode_id: int
    message_ids: list[int] = Field(min_length=1)
    date_from: AwareDatetime
    date_to: AwareDatetime
    participants: int = Field(ge=1)
    topic_status: TopicStatus = "none"
    topic_id: int | None = None
    content_hash: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.message_ids[0] != self.episode_id:
            raise ValueError("episode_id must be the first message id")
        if self.message_ids != sorted(set(self.message_ids)):
            raise ValueError("message_ids must be increasing")
        if self.date_to < self.date_from:
            raise ValueError("date_to is before date_from")
        if (self.topic_status == "topic") != (self.topic_id is not None):
            raise ValueError("topic_id is set exactly when topic_status is 'topic'")
        return self


class Card(_Entity):
    """An opinion extracted from a unit, anchored at its question message.

    The anchor is the message with the question, or the first message of an
    experience report. Dates and links come from the messages the model
    named, never from the model itself.
    """

    chat_id: int
    anchor_id: int
    kind: CardKind
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    conditions: str = ""
    consensus: Consensus
    dispute: str = ""  # what the disagreement is about; disputed cards only
    confirmations: int = Field(ge=0)
    objections: int = Field(ge=0)
    date_from: dt.date
    date_to: dt.date
    message_ids: list[int] = Field(min_length=1)
    source_links: list[str] = Field(min_length=1)
    topic: str = Field(min_length=1)  # a configured topic title, or OTHER_TOPIC
    suggested_topic: str = ""  # with OTHER_TOPIC only
    # A card merged by `sarafan dedup`: the anchor ids of the cards it was
    # merged from, oldest first (the first one is its own anchor). Empty for
    # a card as extracted.
    merged_from: list[int] = Field(default_factory=list)
    anchor_slot: int = Field(default=1, ge=1, exclude_if=lambda slot: slot == 1)

    @property
    def card_id(self) -> str:
        """Chat and anchor, with a suffix for additional cards at the anchor."""
        base = f"{self.chat_id}:{self.anchor_id}"
        return base if self.anchor_slot == 1 else f"{base}:{self.anchor_slot}"

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.merged_from and (
            self.merged_from[0] != self.anchor_id
            or len(set(self.merged_from)) != len(self.merged_from)
            or not set(self.merged_from) <= set(self.message_ids)
        ):
            raise ValueError(
                "merged_from must start with the anchor, hold no repeats and only message ids"
            )
        if (self.consensus == "disputed") != bool(self.dispute.strip()):
            raise ValueError("dispute is required for disputed cards and only for them")
        if self.date_to < self.date_from:
            raise ValueError("date_to is before date_from")
        if self.anchor_id not in self.message_ids or self.message_ids != sorted(
            set(self.message_ids)
        ):
            raise ValueError("message_ids must be increasing and include the anchor")
        if self.suggested_topic and self.topic != OTHER_TOPIC:
            raise ValueError("a suggested topic goes with the 'other' topic only")
        return self


class PublishedSource(_Entity):
    """An open-notebook source sarafan created for one document of one chat.

    `pending` until its embeddings are confirmed; a pending source left by an
    interrupted run is deleted by a later one, once its embedding job (if
    `embed_command` says one was started) is over.
    """

    chat_id: int
    source_id: str
    document_key: str
    notebook_id: str
    content_hash: str
    state: Literal["pending", "live"]
    published_at: AwareDatetime
    embed_command: str = ""  # command id of the embedding job, once started


class Window(_Entity):
    """A run of consecutive kept messages of one stream, plus context."""

    stream: str
    message_ids: list[int] = Field(min_length=1)
    context_ids: list[int]
    tokens: int  # estimated input tokens of messages and context
    content_hash: str = Field(min_length=1)

    @property
    def window_id(self) -> str:
        """ "<first id>-<last id>": unique, since a window holds consecutive
        messages of one stream and identical windows are built only once."""
        return f"{self.first_id}-{self.last_id}"

    @property
    def first_id(self) -> int:
        return self.message_ids[0]

    @property
    def last_id(self) -> int:
        return self.message_ids[-1]
