from typing import Any

import pytest

from sarafan.config import load_config, write_config
from sarafan.parse import IngestResult, Pseudonyms, parse_message
from sarafan.prefilter import (
    BOT,
    EMPTY,
    GIF,
    LISTED_BOT,
    MEDIA_WITHOUT_TEXT,
    STICKER,
    PrefilterStats,
    classify,
    prefilter_stats,
    run_prefilter,
)
from sarafan.workspace import Workspace, config_path_for, init_workspace, open_workspace
from tests.conftest import ExportFactory, raw_entities, raw_message, raw_service


def _classify(raw: dict[str, Any]) -> str | None:
    message = parse_message(raw, Pseudonyms(), lambda i: f"https://t.me/c/1/{i}")
    assert message is not None
    return classify(raw, message)


NO_TEXT: dict[str, Any] = {"text": "", "text_entities": []}


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({}, None),
        ({"text": "yes", "text_entities": [{"type": "plain", "text": "yes"}]}, None),
        ({"via_bot": "@example_bot"}, BOT),
        ({"inline_bot_buttons": [[{"type": "url", "text": "Go", "data": "x"}]]}, BOT),
        ({"media_type": "sticker", "sticker_emoji": "👍", **NO_TEXT}, STICKER),
        ({"media_type": "animation"}, GIF),  # dropped even with a caption
        ({"photo": "x", **NO_TEXT}, MEDIA_WITHOUT_TEXT),
        ({"photo": "x"}, None),  # photo with caption is kept
        ({"media_type": "voice_message", **NO_TEXT}, MEDIA_WITHOUT_TEXT),
        ({"media_type": "video_file", **NO_TEXT}, MEDIA_WITHOUT_TEXT),
        ({"file": "x", **NO_TEXT}, MEDIA_WITHOUT_TEXT),
        ({"contact_information": {}, **NO_TEXT}, MEDIA_WITHOUT_TEXT),
        ({"location_information": {}, **NO_TEXT}, MEDIA_WITHOUT_TEXT),
        ({"poll": {"question": "Which?", "answers": []}, **NO_TEXT}, None),
        (NO_TEXT, EMPTY),
    ],
)
def test_classify(fields: dict[str, Any], reason: str | None) -> None:
    assert _classify(raw_message(**fields)) == reason


def _workspace(make_export: ExportFactory, messages: list[dict[str, Any]]) -> Workspace:
    export = make_export(chat_id=1111111111, messages=messages)
    init_workspace(export)
    return open_workspace(export)


def _set_bots(workspace: Workspace, bots: list[str]) -> Workspace:
    path = config_path_for(workspace.export)
    write_config(path, load_config(path).model_copy(update={"bots": bots}))
    return open_workspace(workspace.export)


def _word(n: int) -> dict[str, Any]:
    return raw_entities({"type": "plain", "text": " ".join(["word"] * n)})


CHAT = [
    raw_service(1),
    raw_message(2, **_word(2)),  # few words, no reply, nobody answered: counted
    raw_message(3, **_word(4)),  # four words: not counted
    raw_message(4, **_word(1)),  # answered by 5: not counted
    raw_message(5, reply_to_message_id=4, **_word(1)),  # a reply: not counted
    raw_message(6, from_id="user1000000077", **{"from": "Example Helper Bot"}, **_word(10)),
    raw_message(7, media_type="sticker", **NO_TEXT),
    raw_message(8, photo="x", **NO_TEXT),
]


def test_run_prefilter_and_stats(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, CHAT)
    assert run_prefilter(workspace) == IngestResult(messages=7, skipped=1, already_processed=0)
    with workspace.open_store() as store:
        stats = prefilter_stats(store)
    assert stats == PrefilterStats(
        total=8,
        kept=5,
        dropped={MEDIA_WITHOUT_TEXT: 1, "service": 1, STICKER: 1},
        few_words_unanswered=1,
        bot_candidates=[("user1000000077", "Example Helper Bot", 1)],
    )


def test_bots_list_is_applied_and_withdrawn(make_export: ExportFactory) -> None:
    workspace = _set_bots(_workspace(make_export, CHAT), ["user1000000077"])
    run_prefilter(workspace)
    with workspace.open_store() as store:
        stats = prefilter_stats(store, workspace.config.bots)
    assert stats.dropped[LISTED_BOT] == 1
    assert stats.bot_candidates == []  # already listed

    # Removing the id keeps the messages again without re-reading the export.
    workspace = _set_bots(workspace, [])
    assert run_prefilter(workspace).already_processed == len(CHAT)
    with workspace.open_store() as store:
        stats = prefilter_stats(store)
    assert LISTED_BOT not in stats.dropped
    assert stats.kept == 5


def test_bots_list_does_not_override_other_reasons(make_export: ExportFactory) -> None:
    workspace = _workspace(
        make_export, [raw_message(1, from_id="user1000000077", media_type="sticker", **NO_TEXT)]
    )
    run_prefilter(_set_bots(workspace, ["user1000000077"]))
    with workspace.open_store() as store:
        assert [m.drop_reason for m in store.load_messages()] == [STICKER]


def test_repeated_run_does_no_work(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, CHAT)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        before = store.load_messages()
    assert run_prefilter(workspace) == IngestResult(0, 0, len(CHAT))
    with workspace.open_store() as store:
        assert store.load_messages() == before


def test_bot_candidates_by_name(make_export: ExportFactory) -> None:
    chat = [
        raw_message(1, from_id="user1", **{"from": "Parts Notifier bot "}),
        raw_message(2, from_id="user1", **{"from": "Parts Notifier bot "}),
        raw_message(3, from_id="user2", **{"from": "Robot Fan"}),  # "bot" not at the end
        raw_message(4, from_id="user3", **{"from": None}),
        raw_message(5, from_id="user4", **{"from": "PARTSBOT"}),
        # Cyrillic "Bot" and "BOT" endings, written as escapes (no Russian in code).
        raw_message(6, from_id="user5", **{"from": "Parts \u0411\u043e\u0442"}),
        raw_message(7, from_id="user6", **{"from": "PARTS\u0411\u041e\u0422"}),
    ]
    workspace = _workspace(make_export, chat)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        candidates = prefilter_stats(store, ["user4"]).bot_candidates
    assert [c[0] for c in candidates] == ["user1", "user5", "user6"]
    assert candidates[0] == ("user1", "Parts Notifier bot ", 2)
