import datetime as dt
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from sarafan import parse
from sarafan.errors import SarafanError
from sarafan.models import Pseudonym, StoredMessage
from sarafan.parse import (
    IngestResult,
    Pseudonyms,
    flatten_text,
    ingest,
    iter_raw_messages,
    media_marker,
    parse_message,
)
from sarafan.storage import Store
from sarafan.workspace import Workspace, init_workspace, open_workspace
from tests.conftest import ExportFactory, raw_entities, raw_message, raw_service


def _link(message_id: int) -> str:
    return f"https://t.me/c/1111111111/{message_id}"


def _parse(raw: dict[str, Any], pseudonyms: Pseudonyms | None = None) -> Any:
    return parse_message(raw, pseudonyms or Pseudonyms(), _link)


# Text


def test_plain_string_text() -> None:
    message = _parse(raw_message(text=" Hello\r\nworld ", text_entities=[]))
    assert message.text == "Hello\nworld"  # empty entities do not lose the text
    fallback = raw_message(text=" Hello\r\nworld ")
    del fallback["text_entities"]
    assert _parse(fallback).text == "Hello\nworld"


def test_array_text_without_entities_falls_back() -> None:
    raw = raw_message(text=["Buy at ", {"type": "link", "text": "https://example.org"}])
    del raw["text_entities"]
    assert _parse(raw).text == "Buy at https://example.org"


def test_formatting_entities_are_flattened() -> None:
    raw = raw_message(
        **raw_entities(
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
    raw = raw_message(
        **raw_entities(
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
    raw = raw_message(
        **raw_entities(
            {"type": "text_link", "text": "this shop", "href": "https://example.org/shop"},
            {"type": "plain", "text": " and "},
            {"type": "text_link", "text": "https://example.org", "href": "https://example.org"},
        )
    )
    assert _parse(raw).text == "this shop (https://example.org/shop) and https://example.org"


def test_names_in_text_are_pseudonymised() -> None:
    pseudonyms = Pseudonyms()
    raw = raw_message(
        **raw_entities(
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
    raw = raw_message(**raw_entities({"type": "mention_name", "text": "Other Person"}))
    assert _parse(raw).text == "[name]"


def test_mention_name_matches_author_pseudonym() -> None:
    pseudonyms = Pseudonyms()
    _parse(raw_message(1, from_id="user1000000002", **{"from": "Other Person"}), pseudonyms)
    raw = raw_message(
        2, **raw_entities({"type": "mention_name", "text": "Other Person", "user_id": 1000000002})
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
    assert media_marker(raw_message(**fields)) == (kind, marker)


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
    message = _parse(raw_message(poll=poll, text="", text_entities=[]))
    assert message.media == "poll"
    assert message.text == "[poll] Best oil?\n- 5W-30 (2)\n- 0W-20 (1)"


def test_media_with_caption_and_without() -> None:
    captioned = _parse(raw_message(photo="x"))
    assert (captioned.media, captioned.text) == ("photo", "[photo] Hello")
    bare = _parse(raw_message(photo="x", text="", text_entities=[]))
    assert bare.text == "[photo]"
    contact = _parse(
        raw_message(contact_information={"phone_number": "+10000000000"}, text="", text_entities=[])
    )
    assert "+10000000000" not in contact.text


# Message fields


def test_message_fields() -> None:
    raw = raw_message(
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
    raw = raw_message(reply_to_message_id=5, reply_to_peer_id="channel2222222222")
    assert _parse(raw).reply_to_message_id is None


def test_deleted_account_keeps_stable_pseudonym() -> None:
    pseudonyms = Pseudonyms()
    first = _parse(raw_message(1, **{"from": None, "from_id": "user1000000009"}), pseudonyms)
    second = _parse(raw_message(2, **{"from": None, "from_id": "user1000000009"}), pseudonyms)
    assert first.author == second.author == "user_1"
    assert pseudonyms.take_changes() == [Pseudonym(key="user1000000009", number=1)]


@pytest.mark.parametrize("message_type", ["service", "unexpected"])
def test_non_messages_are_skipped(message_type: str) -> None:
    assert _parse(raw_message(type=message_type, action="pin_message")) is None


@pytest.mark.parametrize("bad_id", [None, "x", "absent"])
def test_invalid_message_id(bad_id: str | None) -> None:
    raw = raw_message()
    if bad_id == "absent":
        del raw["id"]
    else:
        raw["id"] = bad_id
    with pytest.raises(SarafanError, match="message without a valid id"):
        _parse(raw)


@pytest.mark.parametrize("missing", ["from_id", "date_unixtime"])
def test_missing_required_field(missing: str) -> None:
    raw = raw_message(3)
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


def _keep(raw: dict[str, Any], message: StoredMessage) -> str | None:
    return None


def test_ingest_stores_messages(make_export: ExportFactory) -> None:
    workspace = _workspace(
        make_export,
        [
            raw_message(1),
            raw_service(2),
            raw_message(
                3, from_id="user1000000002", reply_to_message_id=1, **{"from": "Other Person"}
            ),
            {"id": 4, "type": "unexpected"},
        ],
    )
    result = ingest(workspace, lambda raw, m: "odd" if m.message_id == 3 else None)
    assert result == IngestResult(messages=2, skipped=2, already_processed=0)
    with workspace.open_store() as store:
        stored = store.load_messages()
        names = {p.key: p.name for p in store.load_pseudonyms()}
        by_reason = store.count_by_reason()
    assert [(m.message_id, m.author, m.link, m.drop_reason) for m in stored] == [
        (1, "user_1", "https://t.me/c/1111111111/1", None),
        (3, "user_2", "https://t.me/c/1111111111/3", "odd"),
    ]
    assert by_reason == {None: 1, "odd": 1, "service": 1, "unsupported": 1}
    assert names == {"user1000000001": "Test Driver", "user1000000002": "Other Person"}
    assert all("Test Driver" not in m.text + m.author for m in stored)


def test_ingest_is_incremental(make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parse, "BATCH_SIZE", 2)
    messages = [raw_message(i, from_id=f"user100000000{i}") for i in range(1, 6)]
    workspace = _workspace(make_export, [*messages, raw_service(6)])
    assert ingest(workspace, _keep) == IngestResult(5, 1, 0)
    assert ingest(workspace, _keep) == IngestResult(0, 0, 6)

    # A newer export of the same chat: message 1 was edited, 2 was deleted,
    # a new author appears and an old one has renamed.
    edited = raw_message(1, from_id="user1000000001", text="Edited", text_entities=[])
    newer = [
        edited,
        *messages[2:],
        raw_service(6),
        raw_message(7, from_id="user1000000099"),
        raw_message(8, from_id="user1000000001", **{"from": "Renamed"}),
    ]
    make_export(chat_id=1111111111, messages=newer)
    assert ingest(workspace, _keep) == IngestResult(2, 0, 5)

    with workspace.open_store() as store:
        stored = {m.message_id: m for m in store.load_messages()}
        pseudonyms = store.load_pseudonyms()
    assert {i: m.author for i, m in stored.items()} == {
        1: "user_1", 2: "user_2", 3: "user_3", 4: "user_4", 5: "user_5",
        7: "user_6", 8: "user_1",
    }  # fmt: skip
    assert stored[1].text == "Hello"  # edits of old messages are ignored in v1
    assert 2 in stored  # deletions too
    assert [p.number for p in pseudonyms] == [1, 2, 3, 4, 5, 6]
    assert pseudonyms[0].name == "Renamed"


def test_interrupted_ingest_is_repaired_by_next_run(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(parse, "BATCH_SIZE", 2)
    chat = [raw_message(1), raw_message(2), raw_service(3), raw_message(4)]
    workspace = _workspace(make_export, chat)

    original = Store.save_skipped

    def crash_on_service(store: Store, skipped: Iterable[tuple[int, str]]) -> None:
        rows = list(skipped)
        if rows:
            raise KeyboardInterrupt  # interrupted after message 4 was written
        original(store, rows)

    with monkeypatch.context() as patch:
        patch.setattr(Store, "save_skipped", crash_on_service)
        with pytest.raises(KeyboardInterrupt):
            ingest(workspace, _keep)
    with workspace.open_store() as store:
        # The second batch is rolled back as a whole, watermark included.
        assert store.last_processed_id() == 2

    assert ingest(workspace, _keep) == IngestResult(messages=1, skipped=1, already_processed=2)
    with workspace.open_store() as store:
        assert store.count_by_reason() == {None: 3, "service": 1}


def test_ingest_rejects_element_without_id(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, [{"type": "service"}])
    with pytest.raises(SarafanError, match="export element without a valid id"):
        ingest(workspace, _keep)


def test_ingest_reports_broken_export(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, [raw_message(1)])
    text = workspace.export.read_text(encoding="utf-8")
    workspace.export.write_text(text[: len(text) // 2], encoding="utf-8")
    with pytest.raises(SarafanError, match="not valid JSON"):
        ingest(workspace, _keep)


def test_iter_raw_messages_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SarafanError, match="cannot read export"):
        list(iter_raw_messages(tmp_path / "absent.json"))


def test_flatten_text_of_empty_message() -> None:
    assert flatten_text({"text": "", "text_entities": []}, Pseudonyms()) == ""
