"""Card extraction with a fake model that reads the rendered excerpt."""

import dataclasses
import datetime as dt
import json
import re
import time
import zlib
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import sarafan.cards as cards_module
from sarafan.cards import (
    PROMPT_KEY,
    SAMPLE_FILE_NAME,
    CardDraft,
    CardsRun,
    Rejections,
    UnitAnswer,
    _tally,
    candidate_groups,
    card_request,
    card_tokens,
    extract_cards,
    instructions,
    merge_candidates,
    merged_cards,
    overlap,
    render_unit,
    request_hash,
    to_cards,
    write_sample,
)
from sarafan.cli import app
from sarafan.config import ChatConfig, TopicSpec, load_config, write_config
from sarafan.llm.client import LLMClient
from sarafan.llm.providers import ProviderError
from sarafan.llm.types import Completion, Prices, Request, Usage
from sarafan.models import OTHER_TOPIC, Card, StoredMessage
from sarafan.prefilter import run_prefilter
from sarafan.storage import CardCandidate
from sarafan.text import chat_script, dominant_script, foreign_script
from sarafan.tokens import CARD_TOKEN_LIMIT
from sarafan.units import ReadUnit, load_units
from sarafan.windows import WindowParams, run_windows
from sarafan.workspace import Workspace, init_workspace, open_workspace
from tests.conftest import ExportFactory, raw_message

START = dt.datetime(2024, 3, 1, 10, tzinfo=dt.UTC)
PRICES = Prices(input=1.0, output=10.0, cache_read=0.1, cache_write=1.25)
LINE = re.compile(r"^\[(\d+)\] \(([^)]*)\) (.*)$")


def msg(message_id: int, text: str = "hello", reply: int | None = None) -> StoredMessage:
    return StoredMessage(
        message_id=message_id,
        date=START + dt.timedelta(days=message_id),
        from_id=f"user{message_id}",
        author=f"user_{message_id}",
        reply_to_message_id=reply,
        text=text,
    )


def draft(**changes: Any) -> CardDraft:
    data: dict[str, Any] = {
        "kind": "qa",
        "anchor": 2,
        "question": "Which oil?",
        "answer": "5W-30, say most.",
        "conditions": "",
        "consensus": "agreed",
        "dispute": "",
        "confirmations": 2,
        "objections": 0,
        "topic": "engine",
        "suggested_topic": "",
        "messages": [3],
    }
    return CardDraft.model_validate(data | changes)


def _config(topics: list[Any] | None = None) -> ChatConfig:
    return ChatConfig.model_validate(
        {
            "chat": {
                "name": "Example Club",
                "id": 1111111111,
                "link_template": "https://t.me/c/1111111111/{message_id}",
            },
            "publish": {"notebook": "Cars"},
            "description": "Example Roadster owners",
            "topics": topics if topics is not None else ["Engine", "Tyres"],
        }
    )


# Rendering and prompt


def test_render_numbers_marks_context_and_replies() -> None:
    messages = {i: msg(i) for i in (1, 5, 6, 9)}
    messages[6] = msg(6, "answer", reply=5)
    messages[9] = msg(9, "late", reply=1)
    unit = ReadUnit("5-6", (5, 6), (1, 9), "h")
    rendered = render_unit(unit, messages, "LATIN")
    assert rendered.text.splitlines() == [
        "[1] (context, 2024-03-02, user_1) hello",
        "[2] (2024-03-06, user_5) hello",
        "[3] (2024-03-07, user_6, reply to [2]) answer",
        "[4] (context, 2024-03-10, user_9, reply to [1]) late",
    ]
    assert rendered.numbers == {1: 1, 2: 5, 3: 6, 4: 9}
    assert rendered.window_numbers == {2, 3}
    lonely = render_unit(ReadUnit("6-6", (6,), (), "h"), messages, "LATIN")
    assert lonely.text.endswith("(2024-03-07, user_6, reply to earlier) answer")


def test_instructions_list_topics_and_rules() -> None:
    text = instructions(_config(["Engine", {"title": "Tyres", "description": "Sizes"}]))
    assert "- Engine\n- Tyres: Sizes" in text
    assert f'or "{OTHER_TOPIC}"' in text
    assert "Never write names" in text
    assert "The chat is about: Example Roadster owners" in text
    assert "(no topics configured)" in instructions(_config([]))


@pytest.mark.parametrize(
    ("changes", "kind"),
    [
        ({"answer": "user_3 says 5W-30"}, "card_names"),
        ({"consensus": "disputed"}, "card_dispute"),
        ({"dispute": "some say 0W-20"}, "card_dispute"),
        ({"confirmations": -1}, "card_counts"),
        ({"question": " "}, "card_empty"),
    ],
)
def test_invalid_drafts_are_rejected(changes: dict[str, Any], kind: str) -> None:
    with pytest.raises(ValidationError) as caught:
        draft(**changes)
    assert caught.value.errors()[0]["type"] == kind


@pytest.mark.parametrize(
    ("text", "tail"),
    [
        ("Most use 5W-30.}],", "}],"),
        ("Most use 5W-30.}", "}"),
        ("Most use 5W-30.]", "]"),
        ('Called "the Roadster"}', '"}'),
        ("Most use 5W-30}],", "}],"),
        ('Most use 5W-30"},', '"},'),
        ('Most use 5W-30"],', '"],'),
        ('Most use 5W-30",', '",'),
        ("Most use 5W-30.} \n", "} \n"),
    ],
)
def test_json_left_over_at_the_end_of_a_field_is_sent_back(text: str, tail: str) -> None:
    data = draft().model_dump()
    with pytest.raises(ValidationError) as caught:
        CardDraft.model_validate(data | {"dispute": text, "consensus": "disputed"}, context={})
    error = caught.value.errors()[0]
    assert error["type"] == "card_json_tail"
    # The retry message names what to drop.
    assert f'dispute ends with "{tail.strip()}", JSON punctuation' in error["msg"]
    # A cached answer read back (no context) is not judged again.
    assert CardDraft.model_validate(data | {"answer": text}).answer == text


@pytest.mark.parametrize(
    "text",
    [
        "Most use 5W-30 (or 0W-20).",
        'Called "the Roadster".',
        "Codes P0300, P0301.",
        "Engines [1.6]",
        "Part number {A-12}",
        "Only for the 1.6 engine [2019-2021]",
    ],
)
def test_ordinary_endings_pass_the_json_check(text: str) -> None:
    data = draft().model_dump() | {"answer": text, "conditions": text}
    assert CardDraft.model_validate(data, context={}).answer == text


# Russian sample text, spelled with escapes: "Most owners use 5W-30 Castrol oil
# and change it every ten thousand kilometres."
RUSSIAN = (
    "\u0411\u043e\u043b\u044c\u0448\u0438\u043d\u0441\u0442\u0432\u043e "
    "\u0432\u043b\u0430\u0434\u0435\u043b\u044c\u0446\u0435\u0432 "
    "\u043b\u044c\u044e\u0442 5W-30 Castrol \u0438 "
    "\u043c\u0435\u043d\u044f\u044e\u0442 \u0435\u0433\u043e "
    "\u043a\u0430\u0436\u0434\u044b\u0435 \u0434\u0435\u0441\u044f\u0442\u044c "
    "\u0442\u044b\u0441\u044f\u0447 \u043a\u0438\u043b\u043e\u043c\u0435\u0442\u0440\u043e\u0432."
)
ENGLISH = "Most owners use 5W-30 Castrol and change it every ten thousand kilometres."


def test_foreign_script() -> None:
    assert foreign_script(ENGLISH, "CYRILLIC") == "LATIN"
    assert foreign_script(RUSSIAN, "CYRILLIC") is None  # brand names are allowed
    assert foreign_script("Castrol Edge 5W-30", "CYRILLIC") is None  # too short to judge
    assert foreign_script(ENGLISH, "LATIN") is None
    assert foreign_script(RUSSIAN, "LATIN") == "CYRILLIC"
    assert foreign_script(ENGLISH, None) is None


def test_foreign_script_requires_a_strict_majority_of_letters() -> None:
    assert foreign_script("a" * 10 + "\u0410" * 10, "LATIN") is None
    assert foreign_script("a" * 10 + "\u0410" * 11, "LATIN") == "CYRILLIC"


def test_answer_in_another_language_is_rejected() -> None:
    data = draft().model_dump() | {"question": RUSSIAN, "answer": ENGLISH}
    with pytest.raises(ValidationError) as caught:
        CardDraft.model_validate(data, context={"script": "CYRILLIC"})
    assert caught.value.errors()[0]["type"] == "card_language"
    assert "answer is written in Latin script" in str(caught.value)
    assert CardDraft.model_validate(data | {"answer": RUSSIAN}, context={"script": "CYRILLIC"})
    assert CardDraft.model_validate(data)  # no context: no check


# From drafts to cards


def test_to_cards_fills_ids_dates_links_and_topics() -> None:
    messages = {i: msg(i) for i in (1, 5, 6, 7)}
    unit = ReadUnit("5-7", (5, 6, 7), (1,), "h")
    rendered = render_unit(unit, messages, "LATIN")  # numbers: 1->1, 2->5, 3->6, 4->7
    answer = UnitAnswer(
        cards=[
            draft(anchor=2, messages=[3, 4, 99]),  # unknown numbers are ignored
            draft(anchor=3, topic="Brakes", suggested_topic=""),  # unknown topic
            draft(anchor=2, topic="other", suggested_topic="Insurance", messages=[]),
            draft(anchor=1),  # anchored in the context: dropped
            draft(anchor=42),  # not in the excerpt: dropped
        ],
        reason="",
    )
    rejections = Rejections()
    cards = to_cards(answer, rendered, messages, _config(), rejections)
    assert (rejections.context_anchor, rejections.bad_anchor) == (1, 1)
    first, second, third = cards
    assert (first.anchor_id, first.message_ids, first.topic) == (5, [5, 6, 7], "Engine")
    assert (first.date_from, first.date_to) == (dt.date(2024, 3, 6), dt.date(2024, 3, 8))
    assert first.source_links[0] == "https://t.me/c/1111111111/5"
    assert first.card_id == "1111111111:5"
    assert (second.topic, second.suggested_topic) == (OTHER_TOPIC, "Brakes")
    assert (third.topic, third.suggested_topic, third.message_ids) == ("other", "Insurance", [5])


def test_card_tokens_estimate() -> None:
    card = to_cards(
        UnitAnswer(cards=[draft(answer="word " * 400)], reason=""),
        render_unit(ReadUnit("2-3", (2, 3), (), "h"), {2: msg(2), 3: msg(3)}, "LATIN"),
        {2: msg(2), 3: msg(3)},
        _config(),
        Rejections(),
    )[0]
    assert card_tokens(card) > CARD_TOKEN_LIMIT


# Merging


def _candidate(unit_id: str, anchor: int, relied: int, position: int = 0) -> CardCandidate:
    ids = list(range(anchor, anchor + relied))
    card = Card(
        chat_id=1,
        anchor_id=anchor,
        kind="qa",
        question="q",
        answer=f"from {unit_id}",
        consensus="single",
        confirmations=0,
        objections=0,
        date_from=dt.date(2024, 1, 1),
        date_to=dt.date(2024, 1, 1),
        message_ids=ids,
        source_links=["l"] * relied,
        topic="Engine",
    )
    return CardCandidate(unit_id, position, card)


def test_merge_prefers_more_messages_then_the_earlier_unit() -> None:
    order = {"1-60": (1, 60), "41-100": (41, 100), "81-140": (81, 140)}
    candidates = [
        _candidate("41-100", 50, 3),
        _candidate("1-60", 50, 2),  # fewer messages: loses
        _candidate("81-140", 90, 2),
        _candidate("41-100", 90, 2),  # tie: the earlier unit wins
        _candidate("gone", 95, 9),  # a unit that no longer exists
    ]
    merged = merge_candidates(candidates, order)
    assert [(c.card.anchor_id, c.unit_id) for c in merged] == [(50, "41-100"), (90, "41-100")]
    assert merge_candidates(reversed(candidates), order) == merged  # deterministic


MERGE_ORDER = {"early": (1, 20), "late": (5, 25), "last": (9, 29)}


def _at_anchor(unit: str, position: int, question: str, evidence: list[int]) -> CardCandidate:
    candidate = _candidate(unit, 10, len(evidence), position)
    return dataclasses.replace(
        candidate,
        card=candidate.card.model_copy(update={"question": question, "message_ids": evidence}),
    )


def test_normalized_question_has_priority_over_shared_evidence() -> None:
    tyres = _at_anchor("early", 0, "Which tyres?", [10, 12])
    wheels = _at_anchor("early", 1, "Which wheels?", [10, 13, 14])
    later = _at_anchor("late", 0, " WHICH  TYRES? ", [10, 13, 14, 15])
    merged = merge_candidates([tyres, wheels, later], MERGE_ORDER)
    assert merged == [
        later,
        dataclasses.replace(wheels, card=wheels.card.model_copy(update={"anchor_slot": 2})),
    ]


@pytest.mark.parametrize("late_kind", ["qa", "experience"])
def test_one_card_per_window_merges_paraphrases_with_different_evidence(
    late_kind: Literal["qa", "experience"],
) -> None:
    early = _at_anchor("early", 0, "Which winter tyres?", [10, 12, 14])
    late = _at_anchor("late", 0, "What winter tyres to pick?", [10, 12, 22, 23])
    late = dataclasses.replace(late, card=late.card.model_copy(update={"kind": late_kind}))
    assert merge_candidates([early, late], MERGE_ORDER) == [late]
    assert late.card.card_id == "1:10"


def test_single_candidate_joins_the_slot_with_more_shared_evidence() -> None:
    tyres = _at_anchor("early", 0, "Which tyres?", [10, 12, 14])
    wheels = _at_anchor("early", 1, "Which wheels?", [10, 13, 15])
    later = _at_anchor("late", 0, "What wheel size fits?", [10, 13, 22, 23])
    groups = candidate_groups([tyres, wheels, later], MERGE_ORDER)
    assert [group[0].card.question for group in groups] == [
        tyres.card.question,
        later.card.question,
    ]
    assert groups[1][1:] == [wheels]


def test_full_windows_in_opposite_orders_use_evidence_order_for_ids() -> None:
    wheels = _at_anchor("early", 0, "Which wheels?", [10, 15, 16])
    tyres = _at_anchor("early", 1, "Which tyres?", [10, 12, 14])
    # Both later candidates overlap more with tyres, but each must get a slot.
    later_tyres = _at_anchor("late", 0, "What tyres fit?", [10, 12, 14, 22])
    later_wheels = _at_anchor("late", 1, "What wheel size fits?", [10, 12, 24, 25])
    candidates = [wheels, tyres, later_tyres, later_wheels]
    expected = [("1:10", later_tyres.card.question), ("1:10:2", later_wheels.card.question)]
    for found in (candidates, list(reversed(candidates))):
        assert [
            (c.card.card_id, c.card.question) for c in merge_candidates(found, MERGE_ORDER)
        ] == (expected)


def test_reextracted_later_window_cannot_change_slot_ids() -> None:
    early_only = _at_anchor("early", 0, "Which tyres?", [10, 12])
    tyres = _at_anchor("late", 1, "Which tyres?", [10, 12, 14])
    wheels = _at_anchor("late", 0, "Which wheels?", [10, 15, 16])
    first = _at_anchor("last", 0, "What wheels fit?", [10, 11, 15, 22, 23])
    second = _at_anchor("last", 1, "What tyres fit?", [10, 12, 24, 25])
    revised = [
        _at_anchor("last", 0, "Tyre sizes?", [10, 12, 26, 27]),
        _at_anchor("last", 1, "Wheel sizes?", [10, 11, 15, 28, 29]),
    ]
    expected = [("1:10", 12), ("1:10:2", 15)]
    for last in ([first, second], revised):
        merged = merge_candidates([early_only, tyres, wheels, *last], MERGE_ORDER)
        assert [(c.card.card_id, 12 if 12 in c.card.message_ids else 15) for c in merged] == (
            expected
        )


def test_largest_unit_preserves_two_questions_with_nested_evidence() -> None:
    early = _at_anchor("early", 0, "Which parts fit?", [10, 11])
    tyres = _at_anchor("late", 1, "Which tyres?", [10, 12])
    wheels = _at_anchor("late", 0, "Which wheel size fits?", [10, 12, 15])
    groups = candidate_groups([early, tyres, wheels], MERGE_ORDER)
    assert [(g[0].card.card_id, g[0].card.question) for g in groups] == [
        ("1:10", wheels.card.question),
        ("1:10:2", tyres.card.question),
    ]
    assert groups[0][1:] == [early]  # a weak match still joins an existing slot


# The stage with a fake model


class CardProvider:
    """One card per window message with a question mark; the next message answers.

    Dedup requests (of the eval, which runs dedup after cards) find no
    repeats; they are kept apart in `dedup_requests`.
    """

    model = "fake-model"

    def __init__(self, invalid_text: str | None = None) -> None:
        self.requests: list[Request] = []
        self.dedup_requests: list[Request] = []
        self.invalid_text = invalid_text

    def options(self) -> dict[str, object]:
        return {}

    def complete(self, request: Request) -> Completion:
        if request.schema_name in {"groups", "merges"}:
            self.dedup_requests.append(request)
            answer = (
                {"groups": []} if request.schema_name == "groups" else {"merges": [], "reason": "-"}
            )
            return Completion(text=json.dumps(answer), usage=Usage(input=100, output=5))
        self.requests.append(request)
        lines = [LINE.match(line) for line in request.turns[0].text.splitlines()]
        parsed = [(int(m[1]), m[2], m[3]) for m in lines if m]
        if self.invalid_text and self.invalid_text in request.turns[0].text:
            return Completion(text="{}", usage=Usage(input=100, output=5))
        cards = [
            {
                "kind": "qa",
                "anchor": number,
                "question": text,
                "answer": "An answer from the chat.",
                "conditions": "",
                "consensus": "single",
                "dispute": "",
                "confirmations": 0,
                "objections": 0,
                "topic": "engine",
                "suggested_topic": "",
                "messages": [number, number + 1],
            }
            for number, marks, text in parsed
            if "?" in text and not marks.startswith("context")
        ]
        reason = "" if cards else "small talk only"
        text = json.dumps({"cards": cards, "reason": reason})
        return Completion(text=text, usage=Usage(input=1000, output=100))

    def count_input_tokens(self, request: Request) -> int:
        return 3000


def said(message_id: int, text: str) -> dict[str, Any]:
    return raw_message(message_id, text=text, text_entities=[{"type": "plain", "text": text}])


CHAT = [said(i, f"question {i}?" if i % 10 == 1 else "reply") for i in range(1, 101)]


def _workspace(
    make_export: ExportFactory, messages: list[dict[str, Any]] = CHAT, folder: str = "chat"
) -> Workspace:
    export = make_export(folder, messages=messages)
    init_workspace(export)
    path = export.parent / "sarafan.toml"
    write_config(
        path,
        load_config(path).model_copy(
            update={"topics": [TopicSpec(title="Engine")], "window_size": 20, "window_step": 10}
        ),
    )
    workspace = open_workspace(export)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        run_windows(store, WindowParams.from_config(workspace.config))
    return workspace


def _extract(workspace: Workspace, provider: CardProvider, **options: Any) -> Any:
    with workspace.open_store() as store:
        client = LLMClient(
            provider,
            PRICES,
            store.llm,
            store.llm,
            stage="cards",
            budget=options.pop("budget", None),
            concurrency=options.pop("concurrency", 1),
        )
        run = extract_cards(store, client, workspace.config, **options)
        merged = merged_cards(store, request_hash(client, workspace.config))
        results = store.load_unit_results("windows", PROMPT_KEY)
    return run, merged, results, client


def test_extract_store_merge_and_reuse(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export)
    run, merged, results, _ = _extract(workspace, CardProvider())
    assert (run.units, run.selected, run.extracted) == (9, 9, 9)
    # Windows 1-20, 11-30, ... overlap: each question appears in two windows.
    assert run.candidates == 18
    assert [c.card.anchor_id for c in merged] == [1, 11, 21, 31, 41, 51, 61, 71, 81, 91]
    assert all(c.card.topic == "Engine" for c in merged)
    assert merged[1].unit_id == "1-20"  # a tie between 1-20 and 11-30: the earlier window
    assert {r.status for r in results.values()} == {"cards"}

    again, _, _, second_client = _extract(workspace, CardProvider())
    assert (again.extracted, again.reused) == (0, 9)
    assert second_client.summary.requests == 0


def test_empty_and_failed_units(make_export: ExportFactory) -> None:
    chat = [said(i, "hello there") for i in range(1, 31)]
    chat[24] = said(25, "anyone?")
    workspace = _workspace(make_export, chat)
    # Windows: 1-20 (small talk only) and 11-30, where the model keeps failing.
    run, merged, results, _ = _extract(workspace, CardProvider(invalid_text="anyone?"))
    assert (run.with_cards, run.empty, run.failed) == (0, 1, 1)
    assert (results["1-20"].status, results["1-20"].reason) == ("empty", "small talk only")
    assert results["11-30"].status == "failed"
    assert "no valid answer" in results["11-30"].reason
    assert merged == []
    # A failed unit is sent again on the next run.
    retry, merged, results, _ = _extract(workspace, CardProvider())
    assert (retry.extracted, retry.reused) == (1, 1)
    assert results["11-30"].status == "cards"
    assert [c.card.anchor_id for c in merged] == [25]


class StrayProvider(CardProvider):
    """Every card points at a message number that is not in the excerpt."""

    def complete(self, request: Request) -> Completion:
        completion = super().complete(request)
        answer = json.loads(completion.text)
        for card in answer["cards"]:
            card["anchor"] = 999
        return Completion(text=json.dumps(answer), usage=completion.usage)


def test_unit_with_every_card_dropped_says_so(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export)
    run, merged, results, _ = _extract(workspace, StrayProvider())
    assert (run.with_cards, run.empty, run.rejections.bad_anchor) == (0, 9, 18)
    assert merged == []
    assert results["1-20"].reason == (
        "all 2 cards dropped: anchored in context or outside the excerpt"
    )


def test_sample_dry_run_and_budget(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export)
    dry, _, results, client = _extract(workspace, CardProvider(), dry_run=True)
    assert dry.estimated_cost == pytest.approx(client.summary.estimated_cost)
    assert results == {}

    first, _, _, _ = _extract(workspace, CardProvider(), sample=0.3, seed=7)
    second, _, _, _ = _extract(workspace, CardProvider(), sample=0.3, seed=7)
    assert first.selected == second.selected == 3
    assert [u.unit_id for u, *_ in first.samples] == sorted(
        [u.unit_id for u, *_ in first.samples], key=lambda i: int(i.split("-")[0])
    )
    assert second.reused == 3  # the same seed picks the same units
    # A rerun reports and samples the stored results instead of nothing.
    assert second.samples == first.samples
    counts = ("with_cards", "empty", "failed", "candidates", "over_limit")
    assert [getattr(second, c) for c in counts] == [getattr(first, c) for c in counts]

    # A request costs $0.002 and its worst case is about $0.086: the budget
    # leaves room for one or two of the six remaining units.
    stopped, _, results, client = _extract(workspace, CardProvider(), budget=0.09, concurrency=4)
    assert "budget" in stopped.stopped
    assert 0 < stopped.extracted < 6
    assert len(results) == 3 + stopped.extracted  # finished units are kept
    assert client.summary.cost <= 0.09


def test_a_changed_rendering_extracts_again(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(make_export)
    _extract(workspace, CardProvider())
    original = cards_module.unit_turn
    monkeypatch.setattr(cards_module, "unit_turn", lambda rendered: original(rendered) + " (v2)")
    # The stored results and cached answers were for another turn text.
    sample, merged, _, client = _extract(workspace, CardProvider(), sample=0.3, seed=7)
    assert (sample.extracted, sample.reused) == (3, 0)
    assert client.summary.requests == 3
    assert {c.unit_id for c in merged} <= {u.unit_id for u, *_ in sample.samples}


def _set_topics(workspace: Workspace, *titles: str) -> Workspace:
    path = workspace.export.parent / "sarafan.toml"
    topics = [TopicSpec(title=t) for t in titles]
    write_config(path, load_config(path).model_copy(update={"topics": topics}))
    return open_workspace(workspace.export)


def test_changed_topics_extract_again(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export)
    _extract(workspace, CardProvider())
    renamed = _set_topics(workspace, "Brakes")
    # Until a unit is extracted again, its old cards are out of date.
    sample, merged, _, _ = _extract(renamed, CardProvider(), sample=0.3, seed=7)
    assert (sample.extracted, sample.reused) == (3, 0)
    assert {c.unit_id for c in merged} <= {u.unit_id for u, *_ in sample.samples}
    assert {(c.card.topic, c.card.suggested_topic) for c in merged} == {(OTHER_TOPIC, "engine")}
    full, merged, _, _ = _extract(renamed, CardProvider())
    assert (full.extracted, full.reused) == (6, 3)
    assert len(merged) == 10
    assert all(c.card.topic == OTHER_TOPIC for c in merged)


class ShuffledProvider(CardProvider):
    """Answers after a delay that differs per unit, so they finish out of order."""

    def complete(self, request: Request) -> Completion:
        time.sleep(zlib.crc32(request.turns[0].text.encode()) % 7 / 200)
        return super().complete(request)


class RateLimitedProvider(CardProvider):
    """Hits a rate limit (after the SDK's retries) from the fourth request on."""

    def complete(self, request: Request) -> Completion:
        if len(self.requests) >= 3:
            raise ProviderError("Anthropic rate limit still hit after 6 retries; try again later")
        return super().complete(request)


def _stored(workspace: Workspace) -> Any:
    with workspace.open_store() as store:
        results = store.load_unit_results("windows", PROMPT_KEY)
        candidates = store.load_candidates("windows", PROMPT_KEY)
    return results, candidates


def test_concurrent_runs_store_the_same_as_sequential(make_export: ExportFactory) -> None:
    one, many = _workspace(make_export), _workspace(make_export, folder="other")
    first, _, _, _ = _extract(one, ShuffledProvider(), sample=0.7, concurrency=1)
    progress: list[tuple[int, int]] = []
    second, *_ = _extract(
        many,
        ShuffledProvider(),
        sample=0.7,
        concurrency=4,
        progress=lambda done, total, cost: progress.append((done, total)),
    )
    assert _stored(one) == _stored(many)
    assert first.samples == second.samples
    assert [u.order for u, *_ in second.samples] == sorted(u.order for u, *_ in second.samples)
    assert progress == [(n, 6) for n in range(1, 7)]
    write_sample(one.state_dir / "a.txt", first)
    write_sample(many.state_dir / "b.txt", second)
    assert (one.state_dir / "a.txt").read_bytes() == (many.state_dir / "b.txt").read_bytes()


def test_a_rate_limit_stops_the_run_and_keeps_finished_units(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export)
    run, _, results, _ = _extract(workspace, RateLimitedProvider(), concurrency=3)
    assert "rate limit" in run.stopped
    assert run.extracted == len(results) == 3
    resumed, merged, results, _ = _extract(workspace, CardProvider(), concurrency=3)
    assert (resumed.reused, resumed.extracted, resumed.stopped) == (3, 6, "")
    assert len(results) == 9
    assert len(merged) == 10


def test_ctrl_c_pays_no_unit_twice(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export)
    provider = ShuffledProvider()

    def interrupt(done: int, total: int, cost: float) -> None:
        raise KeyboardInterrupt  # while storing the first result, others in flight

    with pytest.raises(KeyboardInterrupt):
        _extract(workspace, provider, concurrency=3, progress=interrupt)
    first = len(provider.requests)
    assert 1 < first < 9
    resumed, merged, results, _ = _extract(workspace, provider, concurrency=3)
    assert len(provider.requests) == 9  # the units in flight were cached, not sent again
    assert resumed.extracted == 8  # all but the stored one, some from the cache
    assert len(results) == 9
    assert len(merged) == 10


class DriftingProvider(CardProvider):
    """Answers in English first and in the chat's language when told off."""

    def complete(self, request: Request) -> Completion:
        completion = super().complete(dataclasses.replace(request, turns=request.turns[:1]))
        answer = json.loads(completion.text)
        for card in answer["cards"]:
            card["answer"] = ENGLISH if len(request.turns) == 1 else RUSSIAN
        return Completion(text=json.dumps(answer), usage=completion.usage)


def test_an_answer_in_english_is_asked_again(make_export: ExportFactory) -> None:
    chat = [said(i, RUSSIAN + ("?" if i % 10 == 1 else "")) for i in range(1, 31)]
    workspace = _workspace(make_export, chat)
    run, merged, _, client = _extract(workspace, DriftingProvider())
    assert client.summary.invalid_kinds == {"card_language": 2}  # one per window
    assert {c.card.answer for c in merged} == {RUSSIAN}
    assert run.with_cards == 2
    assert run.wrong_language == {}


def test_cards_command_reports_language_retries(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: DriftingProvider())
    chat = [said(i, RUSSIAN + ("?" if i % 10 == 1 else "")) for i in range(1, 31)]
    workspace = _workspace(make_export, chat)
    result = CliRunner().invoke(app, ["cards", str(workspace.export)])
    assert result.exit_code == 0, result.output
    assert "invalid answers (asked again): card_language 2" in result.output


def test_tally_counts_wrong_language_and_overlapping_cards() -> None:
    unit = ReadUnit("1-3", (1, 2, 3), (), "h")
    messages = {i: msg(i, RUSSIAN) for i in (1, 2, 3)}
    rendered = render_unit(unit, messages, chat_script(messages.values()))
    qa = to_cards(
        UnitAnswer(cards=[draft(anchor=1, messages=[2, 3])], reason=""),
        rendered,
        messages,
        _config(),
        Rejections(),
    )[0]
    english = qa.model_copy(update={"answer": ENGLISH, "kind": "experience"})
    elsewhere = qa.model_copy(update={"message_ids": [1]})
    run = CardsRun(units=1, selected=1)
    _tally(run, unit, rendered, [(qa, 50), (english, 50), (elsewhere, 50)], "")
    assert run.wrong_language == {"answer": 1}
    assert run.overlapping == 1  # qa and its english copy; [1] shares a third with them
    assert overlap([1, 2], [2, 3]) == pytest.approx(1 / 3)
    assert overlap([], []) == 0.0


def test_full_run_forgets_vanished_units(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export)
    _extract(workspace, CardProvider())
    with workspace.open_store() as store:
        run_windows(store, WindowParams(size=30, step=20))  # different windows
    _, merged, results, _ = _extract(workspace, CardProvider())
    assert set(results) == {u.unit_id for u in _units(workspace)}
    assert len(merged) == 10


def _units(workspace: Workspace) -> list[ReadUnit]:
    with workspace.open_store() as store:
        return load_units(store)


def test_units_need_building(make_export: ExportFactory) -> None:
    export = make_export()
    init_workspace(export)
    workspace = open_workspace(export)
    run_prefilter(workspace)
    with workspace.open_store() as store, pytest.raises(Exception, match="sarafan windows"):
        load_units(store)


# Command line


def test_cards_command(make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: CardProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: CardProvider())
    workspace = _workspace(make_export)
    runner = CliRunner()
    export = str(workspace.export)

    dry = runner.invoke(app, ["cards", export, "--sample-percent", "50%", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "projected full run: $" in dry.output

    monkeypatch.setattr("sarafan.commands.common.PROGRESS_SECONDS", 0.0)
    sample = runner.invoke(app, ["cards", export, "--sample-percent", "50%"])
    assert sample.exit_code == 0, sample.output
    assert "cards: windows: 4/4 done, $" in sample.stderr
    assert "windows: 4 of 9 selected" in sample.output  # round(9 * 0.5)
    assert (workspace.state_dir / SAMPLE_FILE_NAME).exists()
    text = (workspace.state_dir / SAMPLE_FILE_NAME).read_text("utf-8")
    assert "=== windows" in text
    assert "--- result" in text

    again = runner.invoke(app, ["cards", export, "--sample-percent", "50%"])
    assert again.exit_code == 0, again.output
    assert "with cards: 4, without: 0 (0%)" in again.output
    assert "projected full run: unknown, every selected unit was already done" in again.output
    assert (workspace.state_dir / SAMPLE_FILE_NAME).read_text("utf-8") == text
    dry_again = runner.invoke(app, ["cards", export, "--sample-percent", "50%", "--dry-run"])
    assert "projected full run: unknown" in dry_again.output

    full = runner.invoke(app, ["cards", export])
    assert full.exit_code == 0, full.output
    assert "cards after merging overlaps: 10" in full.output
    assert (
        "cards per window: 2.0; wrong language: question 0, answer 0, conditions 0, "
        "dispute 0; pairs relying on the same messages: 0"
    ) in full.output
    stats = runner.invoke(app, ["stats", export]).output
    assert "  windows done: 9, with cards: 9, without: 0, failed: 0" in stats
    assert "  out of date by content: 0" in stats
    with workspace.open_store() as store:
        run_windows(store, WindowParams(size=30, step=20))  # different windows
    stats = runner.invoke(app, ["stats", export]).output
    assert "  out of date by content: 8" in stats  # only the last window, 81-100, stays

    for bad in ("abc", "0%", "150%"):
        result = runner.invoke(app, ["cards", export, "--sample-percent", bad])
        assert result.exit_code == 1
        assert "--sample-percent" in result.output


@pytest.mark.parametrize("command", [["cards"], ["cards", "--dry-run"], ["stats"]])
def test_overlap_counts_use_current_stored_cards(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    provider = CardProvider()
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda _: provider)
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda _: provider)
    workspace = _workspace(make_export)
    _extract(workspace, provider)
    with workspace.open_store() as store:
        stored = store.load_unit_results("windows", PROMPT_KEY)["1-20"]
        cards = [
            c.card for c in store.load_candidates("windows", PROMPT_KEY) if c.unit_id == "1-20"
        ]
        extra = cards[0].model_copy(update={"question": "Which wheels?", "message_ids": [1, 3]})
        store.save_unit_result(
            "windows",
            "1-20",
            prompt_version=PROMPT_KEY,
            content_hash=stored.content_hash,
            request_hash=stored.request_hash,
            status="cards",
            reason="",
            cards=[*cards, extra],
        )
    provider.requests.clear()
    result = CliRunner().invoke(app, [command[0], str(workspace.export), *command[1:]])
    assert result.exit_code == 0, result.output
    assert "anchors with multiple cards: 1, cross-window duplicates dropped: 8" in result.output
    assert provider.requests == []


def test_cards_command_reports_a_stop(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: CardProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: CardProvider())
    workspace = _workspace(make_export)

    # Ctrl-C ends with the resume hint.
    class Interrupted(CardProvider):
        def complete(self, request: Request) -> Completion:
            raise KeyboardInterrupt

    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: Interrupted())
    stopped = CliRunner().invoke(app, ["cards", str(workspace.export)])
    assert stopped.exit_code == 130
    assert "interrupted; finished windows are kept, run the same command again" in stopped.output
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: CardProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: CardProvider())
    # A sample stopped before any unit has a result writes no review file.
    nothing = CliRunner().invoke(
        app, ["cards", str(workspace.export), "--sample-percent", "50%", "--budget", "0"]
    )
    assert nothing.exit_code == 1
    assert "left as it was" in nothing.output
    assert not (workspace.state_dir / SAMPLE_FILE_NAME).exists()
    # Each fake request costs $0.00015 at the default Haiku prices.
    result = CliRunner().invoke(app, ["cards", str(workspace.export), "--budget", "0.0004"])
    assert result.exit_code == 1
    assert "stopped early, finished windows are kept" in result.output
    assert "run the same command again to continue" in result.output
    replay = CliRunner().invoke(
        app, ["cards", str(workspace.export), "--replay", str(tmp_path / "none.jsonl")]
    )
    assert replay.exit_code == 1
    assert "replay mode" in replay.output


def test_script_hint_for_non_latin_chats() -> None:
    cyrillic = "\u043a\u0430\u043a\u043e\u0435 \u043c\u0430\u0441\u043b\u043e?"  # "which oil?"
    assert dominant_script(cyrillic + " ok") == "CYRILLIC"
    assert dominant_script("which oil?") == "LATIN"
    assert dominant_script("123 ?!") is None
    unit = ReadUnit("1-1", (1,), (), "h")
    hinted = card_request(_config(), render_unit(unit, {1: msg(1, cyrillic)}, "CYRILLIC"))
    assert "written mostly in Cyrillic script" in hinted.turns[0].text
    plain = card_request(_config(), render_unit(unit, {1: msg(1, "which oil?")}, "LATIN"))
    assert "script" not in plain.turns[0].text


def test_chat_script_counts_the_kept_messages_of_the_whole_chat() -> None:
    # Short Cyrillic replies are outnumbered by the Latin dates, labels and arrows
    # of a rendered window; the script comes from the message texts alone.
    yes, no, sure = "\u0434\u0430?", "\u043d\u0435\u0442", "\u0430\u0433\u0430"
    messages = {1: msg(1, yes), 2: msg(2, no, reply=1), 3: msg(3, sure, reply=5)}
    dropped = msg(4, "a long English sticker caption, dropped by the prefilter")
    messages[4] = dropped.model_copy(update={"drop_reason": "sticker"})
    assert chat_script(messages.values()) == "CYRILLIC"
    assert chat_script([]) is None
    # A window of Latin model names in a Cyrillic chat: Cyrillic cards are not foreign.
    codes = {5: msg(5, "Bosch FR7DCX, NGK BKR6E, Denso K20TT")}
    rendered = render_unit(ReadUnit("5-5", (5,), (), "h"), codes, "CYRILLIC")
    assert "written mostly in Cyrillic script" in card_request(_config(), rendered).turns[0].text
    russian_card = "\u0441\u0432\u0435\u0447\u0438 " * 6 + "Bosch FR7DCX"
    assert foreign_script(russian_card, rendered.script) is None
    assert foreign_script(russian_card, dominant_script(codes[5].text)) == "CYRILLIC"


def test_a_card_in_the_window_script_passes_in_a_two_language_chat() -> None:
    # A Latin-majority chat with a Cyrillic window: Cyrillic cards are fine there,
    # and so are Latin ones; a third script is not.
    english = {i: msg(i, ENGLISH) for i in range(1, 6)}
    russian = {i: msg(i, RUSSIAN) for i in range(6, 8)}
    messages = english | russian
    script = chat_script(messages.values())
    assert script == "LATIN"
    rendered = render_unit(ReadUnit("6-7", (6, 7), (), "h"), messages, script)
    assert rendered.window_script == "CYRILLIC"
    context = card_request(_config(), rendered).context
    greek = "\u03bb\u03ac\u03b4\u03b9 \u03ba\u03b9\u03bd\u03b7\u03c4\u03ae\u03c1\u03b1 " * 3

    def answer(text: str) -> dict[str, object]:
        card = draft(anchor=1, messages=[1, 2], answer=text).model_dump()
        return {"cards": [card], "reason": ""}

    UnitAnswer.model_validate(answer(RUSSIAN), context=context)
    UnitAnswer.model_validate(answer(ENGLISH), context=context)
    with pytest.raises(ValidationError) as caught:
        UnitAnswer.model_validate(answer(greek), context=context)
    assert caught.value.errors()[0]["type"] == "card_language"
    assert foreign_script(greek, "LATIN", "CYRILLIC") == "GREEK"
    # With a language set, only the chat's script passes.
    strict = card_request(_config().model_copy(update={"language": "English"}), rendered)
    assert strict.context == {"script": "LATIN", "window_script": None}
    with pytest.raises(ValidationError) as caught:
        UnitAnswer.model_validate(answer(RUSSIAN), context=strict.context)
    assert caught.value.errors()[0]["type"] == "card_language"
    UnitAnswer.model_validate(answer(ENGLISH), context=strict.context)
    # The report counts against the chat's script either way.
    run = CardsRun(units=1, selected=1)
    cards = to_cards(
        UnitAnswer(cards=[draft(anchor=1, messages=[1, 2], answer=RUSSIAN)], reason=""),
        rendered,
        messages,
        _config(),
        Rejections(),
    )
    unit = ReadUnit("6-7", (6, 7), (), "h")
    _tally(run, unit, rendered, [(card, 50) for card in cards], "")
    assert run.wrong_language == {"answer": 1}
    assert foreign_script(RUSSIAN, None, None) is None


def test_language_setting_names_the_language_in_the_prompt() -> None:
    plain = instructions(_config())
    assert "in the language the chat messages are written in" in plain
    named = instructions(_config().model_copy(update={"language": "Russian"}))
    assert "in Russian, the language of the chat" in named
    assert "in the language the chat messages are written in" not in named
    # The instructions are part of every request's key: setting it sends windows again,
    # leaving it empty keeps the prompt (and the cached answers) as they were.
    assert plain.split("- Write every text field")[0] == named.split("- Write every text field")[0]
