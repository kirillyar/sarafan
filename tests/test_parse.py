import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from sarafan import parse
from sarafan.errors import SarafanError
from sarafan.models import Pseudonym
from sarafan.parse import (
    Pseudonyms,
    flatten_text,
    ingest,
    iter_raw_messages,
    media_marker,
    parse_message,
)
from sarafan.workspace import Workspace, init_workspace, open_workspace
from tests.conftest import ExportFactory


def _link(message_id: int) -> str:
    return f"https://t.me/c/1111111111/{message_id}"


def _msg(message_id: int = 1, **fields: Any) -> dict[str, Any]:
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


def _entities(*entities: dict[str, Any]) -> dict[str, Any]:
    """`text` and `text_entities` fields as Telegram writes them."""
    text = [e["text"] if e["type"] == "plain" else e for e in entities]
    return {"text": text, "text_entities": list(entities)}


def _parse(raw: dict[str, Any], pseudonyms: Pseudonyms | None = None) -> Any:
    return parse_message(raw, pseudonyms or Pseudonyms(), _link)


# Text


def test_plain_string_text() -> None:
    message = _parse(_msg(text=" Hello\r\nworld ", text_entities=[]))
    assert message.text == "Hello\nworld"  # empty entities do not lose the text
    fallback = _msg(text=" Hello\r\nworld ")
    del fallback["text_entities"]
    assert _parse(fallback).text == "Hello\nworld"


def test_array_text_without_entities_falls_back() -> None:
    raw = _msg(text=["Buy at ", {"type": "link", "text": "https://example.org"}])
    del raw["text_entities"]
    assert _parse(raw).text == "Buy at https://example.org"


def test_formatting_entities_are_flattened() -> None:
    raw = _msg(
        **_entities(
            {"type": "bold", "text": "Tip:"},
            {"type": "plain", "text": " use "},
            {"type": "code", "text": "5W-30"},
            {"type": "plain", "text": " "},
            {"type": "custom_emoji", "text": "👍", "document_id": ""},
            {"type": "plain", "text": " see "},
            {"type": "link", "text": "https://example.org/oil"},
        )
    )
    assert _parse(raw).text == "Tip: use 5W-30 👍 see https://example.org/oil"


def test_personal_data_masking() -> None:
    raw = _msg(
        **_entities(
            {"type": "plain", "text": "Pay to "},
            {"type": "bank_card", "text": "4000 0000 0000 0002"},
            {"type": "plain", "text": ", call "},
            {"type": "phone", "text": "+10000000000"},
            {"type": "plain", "text": " or write "},
            {"type": "email", "text": "owner@example.org"},
        )
    )
    assert _parse(raw).text == "Pay to [card], call +10000000000 or write owner@example.org"


def test_text_link_keeps_url() -> None:
    raw = _msg(
        **_entities(
            {"type": "text_link", "text": "this shop", "href": "https://example.org/shop"},
            {"type": "plain", "text": " and "},
            {"type": "text_link", "text": "https://example.org", "href": "https://example.org"},
        )
    )
    assert _parse(raw).text == "this shop (https://example.org/shop) and https://example.org"


def test_names_in_text_are_pseudonymised() -> None:
    pseudonyms = Pseudonyms()
    raw = _msg(
        **_entities(
            {"type": "plain", "text": "Ask "},
            {"type": "mention_name", "text": "Other Person", "user_id": 1000000002},
            {"type": "plain", "text": " or "},
            {"type": "mention", "text": "@Example_Owner"},
            {"type": "plain", "text": ", not "},
            {"type": "mention", "text": "@example_owner"},
            {"type": "plain", "text": " or "},
            {"type": "mention", "text": "@ExampleServiceBot"},
        )
    )
    message = _parse(raw, pseudonyms)
    assert message.author == "user_1"
    assert message.text == "Ask user_2 or @user_3, not @user_3 or @ExampleServiceBot"
    assert "Other Person" not in message.text


def test_mention_name_without_user_id_is_hidden() -> None:
    raw = _msg(**_entities({"type": "mention_name", "text": "Other Person"}))
    assert _parse(raw).text == "[name]"


def test_mention_name_matches_author_pseudonym() -> None:
    pseudonyms = Pseudonyms()
    _parse(_msg(1, from_id="user1000000002", **{"from": "Other Person"}), pseudonyms)
    raw = _msg(
        2, **_entities({"type": "mention_name", "text": "Other Person", "user_id": 1000000002})
    )
    assert _parse(raw, pseudonyms).text == "user_1"


# Media


@pytest.mark.parametrize(
    ("fields", "kind", "marker"),
    [
        ({"photo": "(File not included.)", "width": 1, "height": 1}, "photo", "[photo]"),
        ({"media_type": "video_file", "file": "x"}, "video", "[video]"),
        ({"media_type": "animation", "file": "x"}, "gif", "[gif]"),
        ({"media_type": "voice_message", "file": "x"}, "voice", "[voice]"),
        ({"media_type": "video_message", "file": "x"}, "video message", "[video message]"),
        ({"media_type": "audio_file", "file": "x"}, "audio", "[audio]"),
        ({"media_type": "sticker", "sticker_emoji": "👍"}, "sticker", "[sticker 👍]"),
        ({"media_type": "sticker"}, "sticker", "[sticker]"),
        ({"media_type": "something_new"}, "media", "[media]"),
        ({"file": "x", "mime_type": "application/pdf"}, "file", "[file]"),
        ({"contact_information": {"phone_number": "+10000000000"}}, "contact", "[contact]"),
        ({"location_information": {"latitude": 1.5, "longitude": 2.5}}, "location", "[location]"),
        ({}, None, None),
    ],
)
def test_media_marker(fields: dict[str, Any], kind: str | None, marker: str | None) -> None:
    assert media_marker(_msg(**fields)) == (kind, marker)


def test_poll_marker() -> None:
    poll = {
        "question": "Best oil?",
        "closed": False,
        "total_voters": 3,
        "answers": [
            {"text": "5W-30", "voters": 2, "chosen": False},
            {"text": "0W-20", "voters": 1, "chosen": True},
        ],
    }
    message = _parse(_msg(poll=poll, text="", text_entities=[]))
    assert message.media == "poll"
    assert message.text == "[poll] Best oil?\n- 5W-30 (2)\n- 0W-20 (1)"


def test_media_with_caption_and_without() -> None:
    captioned = _parse(_msg(photo="x"))
    assert (captioned.media, captioned.text) == ("photo", "[photo] Hello")
    bare = _parse(_msg(photo="x", text="", text_entities=[]))
    assert bare.text == "[photo]"
    contact = _parse(
        _msg(contact_information={"phone_number": "+10000000000"}, text="", text_entities=[])
    )
    assert "+10000000000" not in contact.text


# Message fields


def test_message_fields() -> None:
    raw = _msg(
        7,
        edited="2024-03-01T16:00:00",
        edited_unixtime="1709290800",
        reply_to_message_id=5,
        forwarded_from=None,
        reactions=[
            {"type": "emoji", "count": 2, "emoji": "👍", "recent": []},
            {"type": "emoji", "count": 1, "emoji": "🔥"},
            {"type": "custom_emoji", "count": 4, "document_id": ""},
        ],
    )
    message = _parse(raw)
    assert message.message_id == 7
    # date_unixtime is authoritative; the local `date` string is ignored.
    assert message.date == dt.datetime(2024, 3, 1, 10, tzinfo=dt.UTC)
    assert message.edited == dt.datetime(2024, 3, 1, 11, tzinfo=dt.UTC)
    assert message.reply_to_message_id == 5
    assert message.forwarded is True
    assert message.reactions == {"👍": 2, "🔥": 1, "[custom_emoji]": 4}
    assert message.link == "https://t.me/c/1111111111/7"
    assert message.from_id == "user1000000001"
    assert message.media is None


def test_reply_to_other_chat_is_dropped() -> None:
    raw = _msg(reply_to_message_id=5, reply_to_peer_id="channel2222222222")
    assert _parse(raw).reply_to_message_id is None


def test_deleted_account_keeps_stable_pseudonym() -> None:
    pseudonyms = Pseudonyms()
    first = _parse(_msg(1, **{"from": None, "from_id": "user1000000009"}), pseudonyms)
    second = _parse(_msg(2, **{"from": None, "from_id": "user1000000009"}), pseudonyms)
    assert first.author == second.author == "user_1"
    assert pseudonyms.take_changes() == [Pseudonym(key="user1000000009", number=1)]


@pytest.mark.parametrize("message_type", ["service", "unexpected"])
def test_non_messages_are_skipped(message_type: str) -> None:
    assert _parse(_msg(type=message_type, action="pin_message")) is None


@pytest.mark.parametrize("bad_id", [None, "x", "absent"])
def test_invalid_message_id(bad_id: str | None) -> None:
    raw = _msg()
    if bad_id == "absent":
        del raw["id"]
    else:
        raw["id"] = bad_id
    with pytest.raises(SarafanError, match="message without a valid id"):
        _parse(raw)


@pytest.mark.parametrize("missing", ["from_id", "date_unixtime"])
def test_missing_required_field(missing: str) -> None:
    raw = _msg(3)
    del raw[missing]
    with pytest.raises(SarafanError, match="message 3: missing or invalid"):
        _parse(raw)


# Pseudonym registry


def test_pseudonyms_continue_numbering_and_track_renames() -> None:
    pseudonyms = Pseudonyms([Pseudonym(key="user1", number=1, name="Old Name")])
    assert pseudonyms.for_sender("user1", "Old Name") == "user_1"
    assert pseudonyms.take_changes() == []
    assert pseudonyms.for_sender("user1", "New Name") == "user_1"
    assert pseudonyms.for_sender("user1", None) == "user_1"
    assert pseudonyms.for_username("Someone") == "user_2"
    assert pseudonyms.take_changes() == [
        Pseudonym(key="user1", number=1, name="New Name"),
        Pseudonym(key="@someone", number=2),
    ]


# Ingest


def _workspace(make_export: ExportFactory, messages: list[dict[str, Any]]) -> Workspace:
    export = make_export(chat_id=1111111111, messages=messages)
    init_workspace(export)
    return open_workspace(export)


def _service(message_id: int) -> dict[str, Any]:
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


def test_ingest_stores_messages(make_export: ExportFactory) -> None:
    workspace = _workspace(
        make_export,
        [
            _msg(1),
            _service(2),
            _msg(3, from_id="user1000000002", reply_to_message_id=1, **{"from": "Other Person"}),
            {"id": 4, "type": "unexpected"},
        ],
    )
    result = ingest(workspace)
    assert (result.messages, result.service, result.other) == (2, 1, 1)
    with workspace.open_store() as store:
        stored = store.load_messages()
        names = {p.key: p.name for p in store.load_pseudonyms()}
    assert [(m.message_id, m.author, m.link) for m in stored] == [
        (1, "user_1", "https://t.me/c/1111111111/1"),
        (3, "user_2", "https://t.me/c/1111111111/3"),
    ]
    assert names == {"user1000000001": "Test Driver", "user1000000002": "Other Person"}
    assert all("Test Driver" not in m.text + m.author for m in stored)


def test_ingest_is_repeatable_and_keeps_numbers(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(parse, "BATCH_SIZE", 2)
    messages = [_msg(i, from_id=f"user100000000{i}") for i in range(1, 6)]
    workspace = _workspace(make_export, messages)
    ingest(workspace)
    ingest(workspace)

    # A newer export of the same chat: a new author, an old one renamed.
    newer = [
        *messages,
        _msg(6, from_id="user1000000099"),
        _msg(7, from_id="user1000000001", **{"from": "Renamed"}),
    ]
    make_export(chat_id=1111111111, messages=newer)
    assert ingest(workspace).messages == 7

    with workspace.open_store() as store:
        authors = {m.message_id: m.author for m in store.load_messages()}
        pseudonyms = store.load_pseudonyms()
    assert authors == {1: "user_1", 2: "user_2", 3: "user_3", 4: "user_4", 5: "user_5",
                       6: "user_6", 7: "user_1"}  # fmt: skip
    assert [p.number for p in pseudonyms] == [1, 2, 3, 4, 5, 6]
    assert pseudonyms[0].name == "Renamed"


def test_ingest_reports_broken_export(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, [_msg(1)])
    text = workspace.export.read_text(encoding="utf-8")
    workspace.export.write_text(text[: len(text) // 2], encoding="utf-8")
    with pytest.raises(SarafanError, match="not valid JSON"):
        ingest(workspace)


def test_iter_raw_messages_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SarafanError, match="cannot read export"):
        list(iter_raw_messages(tmp_path / "absent.json"))


def test_flatten_text_of_empty_message() -> None:
    assert flatten_text({"text": "", "text_entities": []}, Pseudonyms()) == ""
