"""Per-chat configuration stored in `sarafan.toml` next to the export."""

import re
import tomllib
from pathlib import Path
from typing import Annotated, Self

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

CONFIG_FILE_NAME = "sarafan.toml"
DEFAULT_MISC_TITLE = "Misc"
DEFAULT_EPISODE_WINDOW_MINUTES = 30
DEFAULT_EPISODE_MAX_MESSAGES = 40
# Chosen from the hold-out grid (task #13): closing busy episodes to unlinked
# messages keeps them below the size limit, so cuts rarely break reply links.
DEFAULT_EPISODE_CLOSE_AFTER_MESSAGES = 20
MESSAGE_ID_PLACEHOLDER = "{message_id}"

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_USERNAME = re.compile(r"[A-Za-z0-9_]+")
_PRIVATE_LINK_TYPES = frozenset({"private_supergroup"})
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


class ChatConfig(BaseModel):
    """Contents of `sarafan.toml`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chat: ChatSection
    notebook: NonEmptyStr
    description: str = ""
    misc_title: NonEmptyStr = DEFAULT_MISC_TITLE
    topics: list[NonEmptyStr] = Field(default_factory=list)
    bots: list[Annotated[str, Field(pattern=r"^(user|channel)\d+$")]] = Field(default_factory=list)
    episode_window_minutes: int = Field(default=DEFAULT_EPISODE_WINDOW_MINUTES, ge=1)
    episode_max_messages: int = Field(default=DEFAULT_EPISODE_MAX_MESSAGES, ge=2)
    # Bounds on joining without a reply link; None keeps the plain rules.
    episode_join_window_minutes: int | None = Field(default=None, ge=1)
    episode_close_after_messages: int | None = Field(
        default=DEFAULT_EPISODE_CLOSE_AFTER_MESSAGES, ge=1
    )
    episode_close_after_minutes: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_join_window(self) -> Self:
        join = self.episode_join_window_minutes
        if join is not None and join > self.episode_window_minutes:
            raise ValueError("episode_join_window_minutes must not exceed episode_window_minutes")
        return self


def link_template_for(info: ChatInfo, username: str | None) -> str:
    """Message link template with a `{message_id}` placeholder.

    Private supergroups use `https://t.me/c/<id>/<message id>` with the export
    id as is. Public chats need their username, which the export does not
    contain.
    """
    if username is not None:
        name = username.strip().removeprefix("@")
        if not _USERNAME.fullmatch(name):
            raise SarafanError(
                f"invalid --username {username!r}: use letters, digits and underscores"
            )
        return f"https://t.me/{name}/{MESSAGE_ID_PLACEHOLDER}"
    if info.type in _PRIVATE_LINK_TYPES:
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
    doc.add(tomlkit.comment("Document title suffix for topics too small to stand alone."))
    doc.add("misc_title", config.misc_title)
    doc.add(tomlkit.comment("Topic list; `sarafan topics` proposes one."))
    topics = tomlkit.array()
    topics.extend(config.topics)
    topics.multiline(True)
    doc.add("topics", topics)
    doc.add(tomlkit.comment("Sender ids (`user123`) whose messages are bot output and dropped."))
    bots = tomlkit.array()
    bots.extend(config.bots)
    doc.add("bots", bots)
    doc.add(tomlkit.comment("Episodes: a message without a reply link joins a conversation"))
    doc.add(tomlkit.comment("active within this many minutes; longer episodes are cut."))
    doc.add("episode_window_minutes", config.episode_window_minutes)
    doc.add("episode_max_messages", config.episode_max_messages)
    doc.add(tomlkit.comment("Optional: a shorter window for joining the most recently active"))
    doc.add(tomlkit.comment("episode (episode_join_window_minutes), and closing an episode to"))
    doc.add(tomlkit.comment("unlinked messages after episode_close_after_messages messages or"))
    doc.add(tomlkit.comment("episode_close_after_minutes minutes. Linked replies always join."))
    for key in (
        "episode_join_window_minutes",
        "episode_close_after_messages",
        "episode_close_after_minutes",
    ):
        value = getattr(config, key)
        if value is not None:
            doc.add(key, value)
    doc.add(tomlkit.nl())

    chat = tomlkit.table()
    chat.add(tomlkit.comment("Taken from the export; the id is checked on every run."))
    chat.add("name", config.chat.name)
    chat.add("id", config.chat.id)
    chat.add("type", config.chat.type)
    chat.add("link_template", config.chat.link_template)
    doc.add("chat", chat)
    return tomlkit.dumps(doc)


def write_config(path: Path, config: ChatConfig) -> None:
    try:
        path.write_text(dump_config(config), encoding="utf-8")
    except OSError as exc:
        raise SarafanError(f"cannot write {path}: {exc.strerror}") from exc
