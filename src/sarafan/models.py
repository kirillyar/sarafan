"""Entities stored in the workspace database."""

import datetime as dt
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

CardKind = Literal["qa", "experience"]
Consensus = Literal["agreed", "disputed", "single"]


class _Entity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StoredMessage(_Entity):
    """One regular message of the export, normalised for later stages."""

    message_id: int
    date: AwareDatetime
    edited: AwareDatetime | None = None
    from_id: str
    from_name: str | None = None
    reply_to_message_id: int | None = None
    forwarded: bool = False
    text: str
    reactions: dict[str, int] = Field(default_factory=dict)


class Episode(_Entity):
    """A discussion: a question and its replies, keyed by its first message."""

    episode_id: int
    message_ids: list[int] = Field(min_length=1)
    date_from: AwareDatetime
    date_to: AwareDatetime

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.message_ids[0] != self.episode_id:
            raise ValueError("episode_id must be the first message id")
        if self.date_to < self.date_from:
            raise ValueError("date_to is before date_from")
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
