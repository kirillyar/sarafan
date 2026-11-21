"""Value types shared by the LLM providers and the client."""

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from sarafan.errors import SarafanError


class Prices(BaseModel):
    """USD per million tokens. Cache writes are the 5-minute TTL price."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_read: float = Field(ge=0)
    cache_write: float = Field(ge=0)


@dataclass(frozen=True)
class Usage:
    """Tokens of one request. `input` excludes cached tokens."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input + other.input,
            self.output + other.output,
            self.cache_read + other.cache_read,
            self.cache_write + other.cache_write,
        )

    def cost(self, prices: Prices) -> float:
        return (
            self.input * prices.input
            + self.output * prices.output
            + self.cache_read * prices.cache_read
            + self.cache_write * prices.cache_write
        ) / 1_000_000


@dataclass(frozen=True)
class Turn:
    """One message of the conversation after the shared instructions."""

    role: str  # "user" or "assistant"
    text: str


@dataclass(frozen=True)
class Request:
    """A request whose answer must match `schema` (a JSON schema).

    `instructions` is the part shared by many requests (instructions, topic
    list); providers cache it. `turns` carry the per-request content.
    """

    instructions: str
    turns: tuple[Turn, ...]
    schema: dict[str, object]
    schema_name: str
    max_output_tokens: int
    # Passed to the answer's validators (pydantic validation context), for
    # checks that depend on the request, such as the language of its text.
    # Derived from the turns, so it is not part of the cache key.
    context: Mapping[str, object] | None = None


@dataclass(frozen=True)
class Completion:
    """Raw answer text of one request and what it used."""

    text: str
    usage: Usage | None  # None when the provider omits token counts
    truncated: bool = False  # stopped at the output token limit
    refused: bool = False  # the model declined; the text must not be used


Outcome = Literal["ok", "invalid", "truncated", "refused"]


@dataclass(frozen=True, order=True)
class CacheKey:
    content_hash: str  # e.g. a window's content hash
    prompt_version: str
    model: str
    # Hash of instructions, schema and provider options; filled in by ask().
    request_hash: str = ""


@dataclass(frozen=True)
class CallRecord:
    """One request sent to a provider, for cost accounting."""

    stage: str
    key: CacheKey
    usage: Usage
    cost: float
    outcome: Outcome
    created: dt.datetime
    # For an invalid answer: the type of its first validation error, e.g.
    # "json_invalid", "missing" or a check's own type such as "card_language".
    error_kind: str = ""
    cost_estimated: bool = False


class LLMError(SarafanError):
    """A request could not produce a valid answer."""


class RefusalError(LLMError):
    """The model declined the request."""
