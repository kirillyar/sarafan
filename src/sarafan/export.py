"""Chat-level metadata of a Telegram export, read without loading the file."""

from pathlib import Path

import ijson
from pydantic import BaseModel, ConfigDict, ValidationError

from sarafan.errors import SarafanError

_HEADER_FIELDS = ("name", "type", "id")


class ChatInfo(BaseModel):
    """Top-level fields of `result.json` (see docs/telegram-export-format.md)."""

    model_config = ConfigDict(frozen=True, strict=True)

    name: str
    type: str
    id: int


def read_chat_info(export: Path) -> ChatInfo:
    """Stream the top level of the export until name, type and id are known.

    Telegram writes these fields before `messages`, so normally only the first
    few bytes are parsed; if they come later, the messages array is skipped
    event by event without building it in memory.
    """
    found: dict[str, object] = {}
    try:
        with export.open("rb") as stream:
            for prefix, event, value in ijson.parse(stream, use_float=True):
                if prefix in _HEADER_FIELDS and event in ("string", "number"):
                    found[prefix] = value
                    if len(found) == len(_HEADER_FIELDS):
                        break
    except OSError as exc:
        raise SarafanError(f"cannot read export {export}: {exc.strerror}") from exc
    except ijson.JSONError as exc:
        raise SarafanError(f"{export} is not valid JSON: {exc}") from exc
    try:
        return ChatInfo.model_validate(found)
    except ValidationError as exc:
        raise SarafanError(
            f"{export} does not look like a Telegram chat export: "
            "top-level name, type and id are required"
        ) from exc
