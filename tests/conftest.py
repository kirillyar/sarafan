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
