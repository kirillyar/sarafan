from pathlib import Path

import pytest

from sarafan.errors import SarafanError
from sarafan.export import ChatInfo, read_chat_info
from tests.conftest import ExportFactory


def test_reads_header(make_export: ExportFactory) -> None:
    export = make_export(name="Example Club", chat_type="private_supergroup", chat_id=42)
    assert read_chat_info(export) == ChatInfo(name="Example Club", type="private_supergroup", id=42)


def test_header_after_messages(make_export: ExportFactory) -> None:
    export = make_export(chat_id=7, header_last=True)
    assert read_chat_info(export).id == 7


def test_stops_before_reading_messages(make_export: ExportFactory) -> None:
    export = make_export(chat_id=9)
    text = export.read_text(encoding="utf-8")
    # Cut the file in the middle of the messages array: only a streaming
    # reader that stops after the header can still succeed.
    export.write_text(text[: text.index('"messages"') + 20], encoding="utf-8")
    assert read_chat_info(export).id == 9


def test_missing_field(tmp_path: Path) -> None:
    export = tmp_path / "result.json"
    export.write_text('{"name": "x", "messages": []}', encoding="utf-8")
    with pytest.raises(SarafanError, match="does not look like a Telegram chat export"):
        read_chat_info(export)


def test_nested_fields_are_not_mistaken_for_header(tmp_path: Path) -> None:
    export = tmp_path / "result.json"
    export.write_text('{"messages": [{"id": 5, "type": "message", "name": "x"}]}', encoding="utf-8")
    with pytest.raises(SarafanError, match="does not look like"):
        read_chat_info(export)


def test_invalid_json(tmp_path: Path) -> None:
    export = tmp_path / "result.json"
    export.write_text("{not json", encoding="utf-8")
    with pytest.raises(SarafanError, match="not valid JSON"):
        read_chat_info(export)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SarafanError, match="cannot read export"):
        read_chat_info(tmp_path / "absent.json")


def test_header_types_are_strict(tmp_path: Path) -> None:
    export = tmp_path / "result.json"
    export.write_text(
        '{"name": "x", "type": "private_supergroup", "id": "4242", "messages": []}',
        encoding="utf-8",
    )
    with pytest.raises(SarafanError, match="does not look like"):
        read_chat_info(export)
