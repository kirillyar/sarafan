"""One chat = one folder: the export, `sarafan.toml` and `.sarafan/` state."""

from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from sarafan.config import (
    CONFIG_FILE_NAME,
    DEFAULT_MISC_TITLE,
    ChatConfig,
    ChatSection,
    LLMSettings,
    PublishSettings,
    link_template_for,
    load_config,
    write_config,
)
from sarafan.errors import SarafanError
from sarafan.export import ChatInfo, read_chat_info
from sarafan.storage import Store

STATE_DIR_NAME = ".sarafan"
DB_FILE_NAME = "state.sqlite"


def config_path_for(export: Path) -> Path:
    return export.parent / CONFIG_FILE_NAME


@dataclass(frozen=True)
class Workspace:
    export: Path
    config: ChatConfig

    @property
    def root(self) -> Path:
        return self.export.parent

    @property
    def state_dir(self) -> Path:
        return self.root / STATE_DIR_NAME

    @property
    def db_path(self) -> Path:
        return self.state_dir / DB_FILE_NAME

    def open_store(self) -> Store:
        return Store.open(self.db_path, self.config.chat.id)


def init_workspace(
    export: Path,
    *,
    username: str | None = None,
    notebook: str | None = None,
    description: str | None = None,
    from_config: Path | None = None,
) -> Workspace:
    """Write `sarafan.toml` next to the export.

    Topics, notebook, description, Misc title, language and LLM settings come from
    `from_config` when given. Explicit arguments override them.
    """
    config_path = config_path_for(export)
    if config_path.exists():
        raise SarafanError(f"{config_path} already exists; edit it or delete it first")
    info = read_chat_info(export)
    template = load_config(from_config) if from_config is not None else None
    link_template = link_template_for(info, username)
    try:
        config = ChatConfig(
            chat=ChatSection(name=info.name, id=info.id, link_template=link_template),
            publish=PublishSettings(
                notebook=_pick(
                    notebook, template.publish.notebook if template else None, info.name
                ),
                misc_title=template.publish.misc_title if template else DEFAULT_MISC_TITLE,
            ),
            description=_pick(description, template.description if template else None, ""),
            language=template.language if template else "",
            llm=template.llm if template else LLMSettings(),
            topics=list(template.topics) if template else [],
        )
    except ValidationError as exc:
        raise SarafanError(f"cannot create {CONFIG_FILE_NAME}:\n{exc}") from exc
    write_config(config_path, config)
    return Workspace(export=export, config=config)


def open_workspace(export: Path) -> Workspace:
    """Load the config next to the export and check it belongs to this chat."""
    config_path = config_path_for(export)
    if not config_path.exists():
        raise SarafanError(f"{config_path} not found; run `sarafan init` first")
    config = load_config(config_path)
    info = read_chat_info(export)
    _check_same_chat(config, info, export)
    return Workspace(export=export, config=config)


def _check_same_chat(config: ChatConfig, info: ChatInfo, export: Path) -> None:
    if info.id != config.chat.id:
        raise SarafanError(
            f"{export} is chat {info.id}, but {CONFIG_FILE_NAME} is for chat "
            f"{config.chat.id}; use a separate folder for each chat"
        )


def _pick(explicit: str | None, inherited: str | None, default: str) -> str:
    if explicit is not None:
        return explicit
    if inherited is not None:
        return inherited
    return default
