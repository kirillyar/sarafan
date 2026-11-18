"""Synthetic Telegram exports for tests. All values are invented."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ExportFactory = Callable[..., Path]

SAMPLE_MESSAGES: list[dict[str, Any]] = [
    {
        "id": 1,
        "type": "message",
        "date": "2024-03-01T10:00:00",
        "date_unixtime": "1709287200",
        "from": "Test Driver",
        "from_id": "user1000000001",
        "text": "Which oil for the Example Roadster?",
        "text_entities": [{"type": "plain", "text": "Which oil for the Example Roadster?"}],
    },
]


def raw_message(message_id: int = 1, **fields: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "id": message_id,
        "type": "message",
        "date": "2024-03-01T15:00:00",
        "date_unixtime": "1709287200",
        "from": "Test Driver",
        "from_id": "user1000000001",
        "text": "Hello",
        "text_entities": [{"type": "plain", "text": "Hello"}],
    }
    raw.update(fields)
    return raw


def raw_entities(*entities: dict[str, Any]) -> dict[str, Any]:
    """`text` and `text_entities` fields as Telegram writes them."""
    text = [e["text"] if e["type"] == "plain" else e for e in entities]
    return {"text": text, "text_entities": list(entities)}


def raw_service(message_id: int) -> dict[str, Any]:
    return {
        "id": message_id,
        "type": "service",
        "date": "2024-03-01T15:00:00",
        "date_unixtime": "1709287200",
        "actor": "Test Driver",
        "actor_id": "user1000000001",
        "action": "pin_message",
        "message_id": 1,
        "text": "",
        "text_entities": [],
    }


def write_export(
    path: Path,
    *,
    name: str = "Example Car Club",
    chat_type: str = "private_supergroup",
    chat_id: int = 1111111111,
    messages: list[dict[str, Any]] | None = None,
    header_last: bool = False,
) -> Path:
    header: dict[str, Any] = {"name": name, "type": chat_type, "id": chat_id}
    body = {"messages": SAMPLE_MESSAGES if messages is None else messages}
    data = {**body, **header} if header_last else {**header, **body}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


@pytest.fixture
def make_export(tmp_path: Path) -> ExportFactory:
    def factory(folder: str = "chat", **kwargs: Any) -> Path:
        return write_export(tmp_path / folder / "result.json", **kwargs)

    return factory
