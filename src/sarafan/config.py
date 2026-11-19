"""Per-chat configuration stored in `sarafan.toml` next to the export."""

import re
import tomllib
from pathlib import Path
from typing import Annotated, Literal, Self

import tomlkit
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from sarafan.errors import SarafanError
from sarafan.export import ChatInfo
from sarafan.llm.types import Prices

CONFIG_FILE_NAME = "sarafan.toml"
DEFAULT_MISC_TITLE = "Misc"
DEFAULT_EPISODE_WINDOW_MINUTES = 30
DEFAULT_EPISODE_MAX_MESSAGES = 40
# Chosen from the hold-out grid (task #13): closing busy episodes to unlinked
# messages keeps them below the size limit, so cuts rarely break reply links.
DEFAULT_EPISODE_CLOSE_AFTER_MESSAGES = 20
DEFAULT_WINDOW_SIZE = 60
DEFAULT_WINDOW_STEP = 40  # overlap of 20 messages
DEFAULT_WINDOW_TOKENS = 12_000
DEFAULT_LLM_CONCURRENCY = 8
DEFAULT_TOPIC_MIN_CARDS = 10  # smaller topics go into the Misc document
DEFAULT_TOPIC_MAX_CARDS = 300  # larger ones are split by year
# The current Claude Haiku and its prices (USD per million tokens, prompts up
# to 100K tokens; cache writes at the 5-minute TTL), checked on the Anthropic
# pricing page in November 2026.
DEFAULT_LLM_MODEL = "claude-haiku-5-5"
DEFAULT_LLM_PRICES = Prices(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125)
MESSAGE_ID_PLACEHOLDER = "{message_id}"
DEFAULT_EMBED_TIMEOUT = 900.0  # seconds to wait for one document to be embedded
# Cards of a topic one dedup grouping request holds per portion; a request
# holds one portion or a pair of them.
DEFAULT_DEDUP_PORTION = 400

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_USERNAME = re.compile(r"[A-Za-z0-9_]+")
# Chats whose messages open by id (`t.me/c/<id>/<message id>`) for members;
# verified on a private and on a public forum supergroup.
_ID_LINK_TYPES = frozenset({"private_supergroup", "public_supergroup"})
_PUBLIC_TYPES = frozenset({"public_supergroup", "public_channel"})


class ChatSection(BaseModel):
    """Identity of the chat, copied from the export by `sarafan init`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonEmptyStr
    id: int
    type: NonEmptyStr
    link_template: Annotated[str, Field(pattern=r"^https://t\.me/.+\{message_id\}$")]

    def message_link(self, message_id: int) -> str:
        return self.link_template.replace(MESSAGE_ID_PLACEHOLDER, str(message_id))


class TopicSpec(BaseModel):
    """A topic of the chat: a short title and a one-line description.

    In sarafan.toml a topic is an inline table, or just its title as a string.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: NonEmptyStr
    description: str = ""

    @model_validator(mode="before")
    @classmethod
    def _from_title(cls, value: object) -> object:
        return {"title": value} if isinstance(value, str) else value


class PublishSettings(BaseModel):
    """Publishing to open-notebook."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Changed documents uploaded per run, to stay under a daily embedding
    # quota; None uploads all of them.
    documents_per_run: int | None = Field(default=None, ge=1)
    embed_timeout: float = Field(default=DEFAULT_EMBED_TIMEOUT, gt=0)


class DedupSettings(BaseModel):
    """Card deduplication (`sarafan dedup`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # A topic is grouped in portions of this many cards (in date order); a
    # topic of up to two portions goes in one request, a larger one in one
    # request per pair of portions, so every two cards meet once.
    portion_size: int = Field(default=DEFAULT_DEDUP_PORTION, ge=2)


class LLMSettings(BaseModel):
    """Model provider for the LLM stages; keys come from the environment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["anthropic", "openai"] = "anthropic"
    model: NonEmptyStr = DEFAULT_LLM_MODEL
    # OpenAI-compatible endpoints only.
    base_url: str | None = None
    # Anthropic only: thinking depth, which also drives output tokens.
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    # Requests in flight at once in stages with many independent requests.
    concurrency: int = Field(default=DEFAULT_LLM_CONCURRENCY, ge=1, le=64)
    prices: Prices = DEFAULT_LLM_PRICES

    @model_validator(mode="after")
    def _check_provider_options(self) -> Self:
        if self.base_url is not None and self.provider != "openai":
            raise ValueError("base_url is only for provider = 'openai'")
        return self


class ChatConfig(BaseModel):
    """Contents of `sarafan.toml`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chat: ChatSection
    notebook: NonEmptyStr
    description: str = ""
    # The chat's language, named in the card and topic prompts (e.g. "Russian"); empty
    # leaves the model to follow the messages.
    language: Annotated[str, StringConstraints(strip_whitespace=True)] = ""
    misc_title: NonEmptyStr = DEFAULT_MISC_TITLE
    topics: list[TopicSpec] = Field(default_factory=list)
    bots: list[Annotated[str, Field(pattern=r"^(user|channel)\d+$")]] = Field(default_factory=list)
    episode_window_minutes: int = Field(default=DEFAULT_EPISODE_WINDOW_MINUTES, ge=1)
    episode_max_messages: int = Field(default=DEFAULT_EPISODE_MAX_MESSAGES, ge=2)
    # Bounds on joining without a reply link; None keeps the plain rules.
    episode_join_window_minutes: int | None = Field(default=None, ge=1)
    # TOML has no null: set a large value to effectively disable closing.
    episode_close_after_messages: int = Field(default=DEFAULT_EPISODE_CLOSE_AFTER_MESSAGES, ge=1)
    episode_close_after_minutes: int | None = Field(default=None, ge=1)
    window_size: int = Field(default=DEFAULT_WINDOW_SIZE, ge=2)
    window_step: int = Field(default=DEFAULT_WINDOW_STEP, ge=1)
    window_max_tokens: int = Field(default=DEFAULT_WINDOW_TOKENS, ge=1000)
    # The unit the card model reads.
    unit: Literal["windows", "episodes"] = "windows"
    topic_min_cards: int = Field(default=DEFAULT_TOPIC_MIN_CARDS, ge=1)
    topic_max_cards: int = Field(default=DEFAULT_TOPIC_MAX_CARDS, ge=1)
    # Publish cards whose text mentions a known participant (left out by default).
    publish_mentions: bool = False
    # Name the people whose messages a card relies on (local names, at publish time).
    publish_authors: bool = False
    # Experimental: publish merged cards from `sarafan dedup` in place of the
    # cards they were merged from. Off: dedup results are ignored.
    use_dedup: bool = False
    llm: LLMSettings = Field(default_factory=LLMSettings)
    publish: PublishSettings = Field(default_factory=PublishSettings)
    dedup: DedupSettings = Field(default_factory=DedupSettings)

    @model_validator(mode="after")
    def _check_join_window(self) -> Self:
        join = self.episode_join_window_minutes
        if join is not None and join > self.episode_window_minutes:
            raise ValueError("episode_join_window_minutes must not exceed episode_window_minutes")
        if self.window_step > self.window_size:
            raise ValueError("window_step must not exceed window_size, or messages are skipped")
        return self


def link_template_for(info: ChatInfo, username: str | None) -> str:
    """Message link template with a `{message_id}` placeholder.

    Supergroups use `https://t.me/c/<id>/<message id>` with the export id as
    is; such a link opens only for members of the chat. With a username (the
    export has none), `https://t.me/<username>/<message id>` opens for
    everyone in a public chat; a public channel needs it.
    """
    if username is not None:
        name = username.strip().removeprefix("@")
        if not _USERNAME.fullmatch(name):
            raise SarafanError(
                f"invalid --username {username!r}: use letters, digits and underscores"
            )
        return f"https://t.me/{name}/{MESSAGE_ID_PLACEHOLDER}"
    if info.type in _ID_LINK_TYPES:
        return f"https://t.me/c/{info.id}/{MESSAGE_ID_PLACEHOLDER}"
    if info.type in _PUBLIC_TYPES:
        raise SarafanError(f"chat type {info.type} needs --username to build message links")
    raise SarafanError(f"unsupported chat type {info.type}: message links cannot be built")


def load_config(path: Path) -> ChatConfig:
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise SarafanError(f"{path} not found") from exc
    except OSError as exc:
        raise SarafanError(f"cannot read {path}: {exc.strerror}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise SarafanError(f"{path} is not valid TOML: {exc}") from exc
    try:
        return ChatConfig.model_validate(data)
    except ValidationError as exc:
        raise SarafanError(f"{path} is invalid:\n{exc}") from exc


def dump_config(config: ChatConfig) -> str:
    """Render the config as TOML with comments for the owner."""
    doc = tomlkit.document()
    doc.add(tomlkit.comment("Sarafan settings for one chat. Edit topics and texts by hand."))
    doc.add(tomlkit.nl())
    doc.add(tomlkit.comment("Name of the open-notebook notebook; created if missing."))
    doc.add("notebook", config.notebook)
    doc.add(tomlkit.comment("Short description of the chat subject, used in LLM prompts."))
    doc.add("description", config.description)
    _add_language(doc, config.language)
    doc.add(tomlkit.comment("Document title suffix for topics too small to stand alone."))
    doc.add("misc_title", config.misc_title)
    doc.add(tomlkit.comment("Topic list; `sarafan topics` proposes one. Other always exists."))
    doc.add("topics", topics_array(config.topics))
    doc.add(tomlkit.comment("Sender ids (`user123`) whose messages are bot output and dropped."))
    bots = tomlkit.array()
    bots.extend(config.bots)
    doc.add("bots", bots)
    doc.add(tomlkit.comment("Episodes: a message without a reply link joins a conversation"))
    doc.add(tomlkit.comment("active within this many minutes; longer episodes are cut."))
    doc.add("episode_window_minutes", config.episode_window_minutes)
    doc.add("episode_max_messages", config.episode_max_messages)
    doc.add(tomlkit.comment("An episode takes no more unlinked messages after this many;"))
    doc.add(tomlkit.comment("linked replies always join. Set a large value to disable."))
    doc.add("episode_close_after_messages", config.episode_close_after_messages)
    doc.add(tomlkit.comment("Optional: a shorter window for joining the most recently active"))
    doc.add(tomlkit.comment("episode (episode_join_window_minutes), and closing an episode to"))
    doc.add(tomlkit.comment("unlinked messages after episode_close_after_minutes minutes."))
    for key in ("episode_join_window_minutes", "episode_close_after_minutes"):
        value = getattr(config, key)
        if value is not None:
            doc.add(key, value)
    doc.add(tomlkit.comment("Windows: runs of window_size messages, a new one every"))
    doc.add(tomlkit.comment("window_step messages; a window above window_max_tokens is halved."))
    doc.add("window_size", config.window_size)
    doc.add("window_step", config.window_step)
    doc.add("window_max_tokens", config.window_max_tokens)
    doc.add(tomlkit.comment("What the card model reads: windows (default) or episodes."))
    doc.add("unit", config.unit)
    _add_document_settings(doc, config)
    doc.add(tomlkit.nl())

    doc.add("chat", _chat_table(config.chat))
    doc.add(tomlkit.nl())
    doc.add("llm", _llm_table(config.llm))
    doc.add(tomlkit.nl())
    doc.add("publish", _publish_table(config.publish))
    doc.add(tomlkit.nl())
    doc.add("dedup", _dedup_table(config.dedup))
    return tomlkit.dumps(doc)


def _chat_table(section: ChatSection) -> tomlkit.items.Table:
    chat = tomlkit.table()
    chat.add(tomlkit.comment("Taken from the export; the id is checked on every run."))
    chat.add("name", section.name)
    chat.add("id", section.id)
    chat.add("type", section.type)
    chat.add(tomlkit.comment("Message links: t.me/c/<id>/... opens only for members of the chat;"))
    chat.add(tomlkit.comment("t.me/<username>/... (init --username) opens for everyone in a"))
    chat.add(tomlkit.comment("public chat. Links are rebuilt from this at every publish."))
    chat.add("link_template", section.link_template)
    return chat


def _publish_table(publish: PublishSettings) -> tomlkit.items.Table:
    table = tomlkit.table()
    table.add(tomlkit.comment("Upload at most this many changed documents per run (to stay under"))
    table.add(tomlkit.comment("a daily embedding quota); the next run continues. Unlimited when"))
    table.add(tomlkit.comment("left out, e.g. documents_per_run = 20."))
    if publish.documents_per_run is not None:
        table.add("documents_per_run", publish.documents_per_run)
    table.add(tomlkit.comment("Seconds to wait for open-notebook to embed one document."))
    table.add("embed_timeout", publish.embed_timeout)
    return table


def _dedup_table(dedup: DedupSettings) -> tomlkit.items.Table:
    table = tomlkit.table()
    table.add(tomlkit.comment("Experimental (`sarafan dedup`). Cards per portion when a topic is"))
    table.add(
        tomlkit.comment("grouped: a topic of up to two portions is one request, a larger one")
    )
    table.add(tomlkit.comment("a request per pair of portions."))
    table.add("portion_size", dedup.portion_size)
    return table


def _add_language(doc: tomlkit.TOMLDocument, language: str) -> None:
    doc.add(tomlkit.comment("Optional: the chat's language, named to the card model so that cards"))
    doc.add(
        tomlkit.comment("never drift into English. Empty: cards follow the messages' language.")
    )
    if language:
        doc.add("language", language)
    else:
        doc.add(tomlkit.comment('language = "Russian"'))


def _add_document_settings(doc: tomlkit.TOMLDocument, config: ChatConfig) -> None:
    doc.add(tomlkit.comment("Documents: a topic with fewer cards than topic_min_cards goes into"))
    doc.add(
        tomlkit.comment("the Misc document; one with more than topic_max_cards is split by year.")
    )
    doc.add("topic_min_cards", config.topic_min_cards)
    doc.add("topic_max_cards", config.topic_max_cards)
    doc.add(tomlkit.comment("Cards mentioning a known participant (a username, or a display name"))
    doc.add(tomlkit.comment("of two or more words) are left out of documents unless this is true."))
    doc.add("publish_mentions", config.publish_mentions)
    doc.add(tomlkit.comment("Add to every card a line naming the people it relies on, linked to"))
    doc.add(tomlkit.comment("their messages. Off by default: documents may be embedded or stored"))
    doc.add(tomlkit.comment("by third-party services."))
    doc.add("publish_authors", config.publish_authors)
    doc.add(
        tomlkit.comment("Experimental: publish the merged cards of `sarafan dedup` in place of")
    )
    doc.add(tomlkit.comment("the cards they came from. Off: dedup results are ignored."))
    doc.add("use_dedup", config.use_dedup)


def _llm_table(llm: LLMSettings) -> tomlkit.items.Table:
    table = tomlkit.table()
    table.add(tomlkit.comment("Provider: anthropic or openai (also OpenAI-compatible endpoints"))
    table.add(tomlkit.comment("via base_url). Keys come from ANTHROPIC_API_KEY / OPENAI_API_KEY."))
    table.add("provider", llm.provider)
    table.add("model", llm.model)
    if llm.base_url is not None:
        table.add("base_url", llm.base_url)
    table.add("effort", llm.effort)
    table.add("concurrency", llm.concurrency)
    prices = tomlkit.table()
    prices.add(tomlkit.comment("USD per million tokens; update them when you change the model."))
    for name, value in llm.prices.model_dump().items():
        prices.add(name, value)
    table.add("prices", prices)
    return table


def write_config(path: Path, config: ChatConfig) -> None:
    try:
        path.write_text(dump_config(config), encoding="utf-8")
    except OSError as exc:
        raise SarafanError(f"cannot write {path}: {exc.strerror}") from exc


def topics_array(topics: list[TopicSpec]) -> tomlkit.items.Array:
    """Topics as a multi-line TOML array of inline tables."""
    array = tomlkit.array()
    for topic in topics:
        item = tomlkit.inline_table()
        item.update({"title": topic.title, "description": topic.description})
        array.append(item)
    array.multiline(True)
    return array
