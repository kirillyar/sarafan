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
    """An opinion extracted from one episode."""

    chat_id: int
    episode_id: int
    kind: CardKind
    question: str
    answer: str
    conditions: str = ""
    consensus: Consensus
    dispute_summary: str | None = None
    confirmations: int = Field(ge=0)
    objections: int = Field(ge=0)
    date_from: dt.date
    date_to: dt.date
    message_ids: list[int] = Field(min_length=1)
    source_links: list[str]
    topic: str | None = None

    @property
    def card_id(self) -> str:
        """Chat id plus the first message id of the episode."""
        return card_id(self.chat_id, self.episode_id)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.consensus == "disputed") != bool(self.dispute_summary):
            raise ValueError("dispute_summary is required for disputed cards and only for them")
        if self.date_to < self.date_from:
            raise ValueError("date_to is before date_from")
        return self


class PublishedSource(_Entity):
    """An open-notebook source created for one document of one chat."""

    chat_id: int
    document_key: str
    source_id: str
    content_hash: str
    published_at: AwareDatetime


def card_id(chat_id: int, episode_id: int) -> str:
    return f"{chat_id}:{episode_id}"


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
