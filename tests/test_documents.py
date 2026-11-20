"""Per-topic documents built from cards. All values are invented."""

import datetime as dt
from typing import Any

import pytest

from sarafan.config import ChatConfig, ChatSection, DocumentLabels
from sarafan.documents import (
    Author,
    Document,
    build_documents,
    card_block,
    escape_headings,
    mentions_participant,
    merged_sources_lines,
    order_cards,
    participant_words,
    sources_line,
)
from sarafan.errors import SarafanError
from sarafan.models import Card, Pseudonym
from sarafan.tokens import CARD_TOKEN_LIMIT, UPPER_BOUND, TokenCounter, chunk_counter

GENERATED = dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC)


def _config(chat: ChatSection | None = None, **publish: object) -> ChatConfig:
    return ChatConfig.model_validate(
        {
            "chat": chat
            or ChatSection(
                name="Example Club",
                id=1234,
                link_template="https://t.me/c/1234/{message_id}",
            ),
            "topics": ["Engine", "Tyres", "Electrics"],
            "publish": {"notebook": "Cars", "topic_min_cards": 2, "topic_max_cards": 4} | publish,
        }
    )


def _card(anchor: int, topic: str = "Engine", **fields: Any) -> Card:
    data: dict[str, Any] = {
        "chat_id": 1234,
        "anchor_id": anchor,
        "kind": "qa",
        "question": f"Question number {anchor}?",
        "answer": "Most owners use 5W-30.",
        "consensus": "agreed",
        "confirmations": 2,
        "objections": 0,
        "date_from": dt.date(2024, 3, 1),
        "date_to": dt.date(2024, 3, 1),
        "message_ids": [anchor, anchor + 1],
        # Links of extraction time; documents rebuild them from message ids.
        "source_links": ["https://t.me/old/1"],
        "topic": topic,
    }
    return Card.model_validate(data | fields)


def _build(cards: list[Card], config: ChatConfig | None = None) -> dict[str, Document]:
    built = build_documents(cards, config or _config(), generated_at=GENERATED)
    return {d.key: d for d in built.documents}


def test_one_document_per_topic_and_misc_for_small_ones() -> None:
    docs = _build(
        [
            _card(10),
            _card(20),
            _card(30, topic="Tyres"),  # one card: below topic_min_cards
            _card(40, topic="other", suggested_topic="Paint"),
            _card(50, topic="Removed topic"),  # not in sarafan.toml any more
        ]
    )
    assert list(docs) == ["Engine", "Misc"]
    assert docs["Engine"].title == "Example Club — Engine"
    assert (docs["Engine"].cards, docs["Misc"].cards) == (2, 3)
    misc = docs["Misc"].content
    assert "*Example Club · Tyres*" in misc  # a card in Misc keeps its own topic
    assert "*Example Club · Misc*" in misc  # cards of `other` carry the Misc title
    assert "*Example Club · Removed topic*" in misc


def test_document_layout() -> None:
    card = _card(
        10,
        conditions="In winter.",
        consensus="disputed",
        dispute="Whether 0W-30 is too thin.",
        objections=1,
        date_to=dt.date(2024, 3, 5),
        message_ids=[10, 11, 15],
    )
    content = _build([card, _card(20)])["Engine"].content
    head, body = content.split("\n---\n\n", 1)
    assert head.splitlines() == [
        "---",
        'source: "telegram"',
        'chat: "Example Club"',
        'topic: "Engine"',
        'period: "2024-03-01 — 2024-03-05"',
        "cards: 2",
        'generated_at: "2026-01-02T03:04:05+00:00"',
    ]
    assert body.startswith("# Example Club — Engine\n\n## ")
    block = card_block(card, _config(), "Engine")
    assert block.splitlines() == [
        "## Question number 10?",
        "*Example Club · Engine*",
        "",
        "Most owners use 5W-30.",
        "",
        "Conditions: In winter.",
        "",
        "Disputed: Whether 0W-30 is too thin. +2/-1, 2024-03-01 — 2024-03-05.",
        "Sources: [10](https://t.me/c/1234/10), [11](https://t.me/c/1234/11), "
        "[15](https://t.me/c/1234/15)",
    ]
    assert block in body
    upload = _build([card, _card(20)])["Engine"].upload
    assert upload.startswith("## Question number 20?\n")  # no frontmatter, no title
    assert upload.endswith(block + "\n")
    assert body == f"# Example Club — Engine\n\n{upload}"


def test_links_follow_the_current_template() -> None:
    chat = _config().chat.model_copy(update={"link_template": "https://t.me/club/{message_id}"})
    content = _build([_card(10), _card(20)], _config(chat=chat))["Engine"].content
    assert "[10](https://t.me/club/10)" in content
    assert "t.me/old" not in content
    assert "t.me/c/" not in content


def test_each_card_is_exactly_one_heading_block() -> None:
    tricky = _card(
        10,
        question="How to fix\n## this?",
        answer="\n".join(
            [
                "Step one:",
                "# not a title",
                "   ### nor a sub-heading",
                "####### seven is no heading",
                "#tag",
            ]
        ),
        conditions="## also here",
    )
    content = _build([tricky, _card(20)])["Engine"].content
    headings = [line for line in content.splitlines() if line.lstrip().startswith("#")]
    assert headings == [
        "# Example Club — Engine",
        "## Question number 20?",
        "## How to fix ## this?",
        "####### seven is no heading",
        "#tag",
    ]
    assert "\\# not a title" in content
    assert "   \\### nor a sub-heading" in content
    assert "Conditions: \\## also here" in content


def test_code_fences_cannot_swallow_the_next_cards() -> None:
    fenced = _card(
        10,
        answer="Use this:\n```bash\nmake build",
        conditions="Either:\n  ~~~\nor",
        consensus="disputed",
        dispute="Whether\n```\nworks",
    )
    content = _build([fenced, _card(20)])["Engine"].content
    fences = [line for line in content.splitlines() if line.lstrip().startswith(("```", "~~~"))]
    assert fences == []
    assert "\\```bash" in content
    assert "  \\~~~" in content
    assert content.count("\n## ") == 2


def test_escape_headings() -> None:
    assert escape_headings("a\n# b\n #\n######  c\n#d") == "a\n\\# b\n \\#\n\\######  c\n#d"


def test_cards_naming_a_participant_are_left_out() -> None:
    built = build_documents(
        [_card(10), _card(20), _card(30, answer="user_7 says 5W-30.")],
        _config(),
        generated_at=GENERATED,
    )
    assert built.named == 1
    assert [d.cards for d in built.documents] == [2]
    assert all("user_7" not in d.content for d in built.documents)


def test_big_topic_is_split_by_year_newest_first() -> None:
    cards = [
        _card(
            10 * (n + 1), date_from=dt.date(2022 + n % 2, 1, 1), date_to=dt.date(2022 + n % 2, 1, 1)
        )
        for n in range(6)
    ]
    docs = _build(cards)
    assert list(docs) == ["Engine (2023)", "Engine (2022)"]
    assert docs["Engine (2023)"].title == "Example Club — Engine (2023)"
    assert 'topic: "Engine"' in docs["Engine (2022)"].content
    assert docs["Engine (2022)"].cards == 3


def test_topic_at_the_card_limit_stays_in_one_document() -> None:
    cards = [
        _card(10, date_from=dt.date(2022, 1, 1), date_to=dt.date(2022, 1, 1)),
        _card(20, date_from=dt.date(2023, 1, 1), date_to=dt.date(2023, 1, 1)),
    ]
    docs = _build(cards, _config(topic_max_cards=2))
    assert list(docs) == ["Engine"]
    assert docs["Engine"].cards == 2


def test_colliding_titles_are_refused() -> None:
    with pytest.raises(SarafanError, match="two documents would be titled 'engine'"):
        _build([_card(10), _card(20), _card(30, topic="other")], _config(misc_title="engine"))


def test_hash_ignores_the_generation_time() -> None:
    cards = [_card(10), _card(20)]
    first = build_documents(cards, _config(), generated_at=GENERATED).documents[0]
    later = build_documents(
        cards, _config(), generated_at=GENERATED + dt.timedelta(days=1)
    ).documents[0]
    assert first.content != later.content
    assert first.content_hash == later.content_hash
    changed = build_documents(
        [_card(10, answer="Most owners use 0W-30."), _card(20)],
        _config(),
        generated_at=GENERATED,
    ).documents[0]
    assert changed.content_hash != first.content_hash


def test_over_limit_cards_are_counted() -> None:
    long = _card(10, answer="word " * 2000)
    built = build_documents([long, _card(20)], _config(), generated_at=GENERATED)
    assert built.over_limit == 1


def test_order_newest_first_with_similar_questions_together() -> None:
    def card(anchor: int, day: int, question: str) -> Card:
        date = dt.date(2024, 3, day)
        return _card(anchor, question=question, date_from=date, date_to=date)

    old_oil = card(10, 1, "Which engine oil should I use in winter?")
    other = card(20, 5, "Where is the cabin filter?")
    new_oil = card(30, 9, "Which engine oil to use in winter time?")
    newest = card(40, 12, "How loud are winter tyres on the motorway?")
    ordered = order_cards([old_oil, other, new_oil, newest])
    assert [c.anchor_id for c in ordered] == [40, 30, 10, 20]


def test_no_cards_no_documents() -> None:
    assert build_documents([], _config(), generated_at=GENERATED).documents == []


def _people(*entries: tuple[str, str | None]) -> list[Pseudonym]:
    return [Pseudonym(key=key, number=n, name=name) for n, (key, name) in enumerate(entries, 1)]


def test_participant_word_lookup() -> None:
    people = _people(
        ("user1", "Ivan Petrov"),
        ("user2", "Max"),  # one word: not checked
        ("@road_runner", None),
        ("user3", None),
        ("user4", "M. O'Reilly"),
    )
    words = participant_words(people)
    hits = [
        "Ask ivan  PETROV about it.",
        "@road_runner fixed it",
        "Road_Runner fixed it",
        "as road_runner said.",
        "Ask m. O'REILLY about it.",
    ]
    misses = [
        "Max torque is low.",
        "Ivan said so.",
        "Ivan Petrovich said so.",
        "xroad_runner",
        "road_runners",
        "someone@road_runner.example",
    ]
    assert all(mentions_participant(_card(1, answer=text), words) for text in hits)
    assert not any(mentions_participant(_card(1, answer=text), words) for text in misses)
    assert participant_words(_people(("user1", "Max"), ("@", None))) == {}


def test_cards_mentioning_a_participant_are_left_out_unless_allowed() -> None:
    cards = [_card(10, answer="Ivan Petrov uses 5W-30."), _card(20, conditions="Ask @road_runner")]
    people = _people(("user1", "Ivan Petrov"), ("@road_runner", None))
    plain = [_card(30), _card(40)]
    built = build_documents([*cards, *plain], _config(), generated_at=GENERATED, pseudonyms=people)
    assert built.mentioning == ["1234:10", "1234:20"]
    assert built.documents[0].cards == 2
    assert "Ivan Petrov" not in built.documents[0].content
    allowed = build_documents(
        [*cards, *plain],
        _config(publish_mentions=True),
        generated_at=GENERATED,
        pseudonyms=people,
    )
    assert allowed.mentioning == ["1234:10", "1234:20"]
    assert allowed.documents[0].cards == 4
    assert build_documents(cards, _config(), generated_at=GENERATED).mentioning == []


AUTHORS = {
    10: Author("user1", "Test Driver"),
    11: Author("user2", "Second [Owner]_*"),
    12: Author("user1", "Test Driver"),
    14: Author("user3", None),  # a deleted account
}


def test_document_labels_come_from_config() -> None:
    labels = DocumentLabels(
        conditions="When",
        sources="References",
        people="Participants",
        agreed="Multiple accounts",
    )
    config = _config(publish_authors=True).model_copy(update={"labels": labels})
    block = card_block(_card(10, conditions="cold engine"), config, "Engine", AUTHORS)
    assert "When: cold engine" in block
    assert "References:" in block
    assert "Participants:" in block
    assert "Multiple accounts." in block


def test_people_line_names_the_asker_first_then_the_others() -> None:
    card = _card(12, message_ids=[10, 11, 12, 14])
    block = card_block(card, _config(publish_authors=True), "Engine", AUTHORS)
    assert block.splitlines()[-1] == (
        "People: Test Driver (asked, 12), Second \\[Owner\\]\\_\\* (11), deleted account (14)"
    )
    assert "Sources: [10](https://t.me/c/1234/10), [11]" in block  # the numbers' links
    report = _card(11, kind="experience", message_ids=[10, 11, 15])  # 15: author unknown
    line = card_block(report, _config(), "Engine", AUTHORS).splitlines()[-1]
    assert line == "People: Second \\[Owner\\]\\_\\* (reported, 11), Test Driver (10)"
    assert card_block(_card(30), _config(), "Engine", {}).endswith("\nPeople: unknown")


def test_authors_only_with_publish_authors() -> None:
    cards = [_card(10, message_ids=[10, 11]), _card(20)]
    plain = build_documents(cards, _config(), generated_at=GENERATED, authors=AUTHORS)
    assert "People:" not in plain.documents[0].content
    named = build_documents(
        cards, _config(publish_authors=True), generated_at=GENERATED, authors=AUTHORS
    ).documents[0]
    assert named.upload.count("\nPeople: ") == 2  # every card, also in what is uploaded
    assert "\nPeople: Test Driver (asked, 10), Second" in named.content
    assert named.upload.count("\n## ") == 1  # still one `##` block per card
    assert named.content_hash != plain.documents[0].content_hash
    with pytest.raises(ValueError, match="needs the authors"):
        build_documents(cards, _config(publish_authors=True), generated_at=GENERATED)


NAMES = {
    "latin": "Participant With A Long Name",
    "cyrillic": "\u0423\u0447\u0430\u0441\u0442\u043d\u0438\u043a "
    "\u041f\u0435\u0442\u0440\u043e\u0432",
    # Mathematical bold script capitals and emoji: several tokens per character.
    "styled": "".join(chr(0x1D4D0 + ord(c) - ord("A")) for c in "PARTICIPANT"),
    "emoji": "\U0001f697\U0001f527 Mechanic \U0001f6e0\ufe0f\U0001f525",
}
ANSWERS = {
    "english": "word ",
    "russian": "\u0441\u043b\u043e\u0432\u043e ",
}


@pytest.fixture(params=["upper bound", "exact"])
def counter(request: pytest.FixtureRequest) -> TokenCounter:
    if request.param == "upper bound":
        return UPPER_BOUND
    exact = chunk_counter()
    if not exact.exact:
        pytest.skip("tiktoken or its o200k_base encoding cannot be loaded (offline?)")
    return exact


@pytest.mark.parametrize("sources", [3, 10])
@pytest.mark.parametrize("answer", list(ANSWERS))
@pytest.mark.parametrize("name", list(NAMES))
def test_people_line_never_takes_a_card_over_the_limit(
    counter: TokenCounter, name: str, answer: str, sources: int
) -> None:
    config = _config(publish_authors=True)
    ids = list(range(100001, 100001 + sources))
    people = {i: Author(f"user{i}", f"{NAMES[name]} {i}") for i in ids}
    fitted = dropped = 0
    for words in range(1, 400, 3):  # from well under the limit to well over it
        card = _card(100001, answer=ANSWERS[answer] * words, message_ids=ids)
        plain = card_block(card, config, "Engine", None, counter)
        named = card_block(card, config, "Engine", people, counter)
        if counter(plain) <= CARD_TOKEN_LIMIT:
            assert counter(named) <= CARD_TOKEN_LIMIT, words  # fits with the line too
            fitted += named != plain
        else:
            assert named == plain, words  # over already: no line, it grows no further
            dropped += 1
    assert dropped
    if counter.exact or sources == 3:  # ten links alone are over the bound
        assert fitted


def test_people_line_shrinks_to_the_asker_then_goes() -> None:
    quarter = TokenCounter("a quarter of the characters", False, lambda text: len(text) // 4)
    config = _config(publish_authors=True)
    ids = list(range(10, 20))
    many = {i: Author(f"user{i}", f"Participant With A Long Name {i}") for i in ids}
    lines = [
        card_block(
            _card(10, answer="word " * words, message_ids=ids), config, "Engine", many, quarter
        ).splitlines()[-1]
        for words in range(1, 300)
    ]
    assert lines[0].startswith("People: Participant With A Long Name 10 (asked, 10), ")
    assert lines[0].endswith(" Participant With A Long Name 19 (19)")
    assert "People: Participant With A Long Name 10 (asked, 10), +9 more" in lines
    assert lines[-1].startswith("Sources: ")  # not even the asker fits


def test_authors_never_add_a_card_over_the_limit(counter: TokenCounter) -> None:
    cards: list[Card] = []
    many: dict[int, Author] = {}
    for n in range(60):  # answers from short to over the limit
        anchor = 1000 * (n + 1)
        ids = list(range(anchor, anchor + 10))
        cards.append(_card(anchor, answer="word " * (20 + 6 * n), message_ids=ids))
        many |= {i: Author(f"user{i}", f"{NAMES['emoji']} {i}") for i in ids}
    config = _config(topic_max_cards=1000)
    plain = build_documents(cards, config, generated_at=GENERATED, counter=counter)
    named = build_documents(
        cards,
        _config(topic_max_cards=1000, publish_authors=True),
        generated_at=GENERATED,
        authors=many,
        counter=counter,
    )
    assert plain.over_limit > 0
    assert named.over_limit == plain.over_limit
    assert named.people_trimmed > 0
    assert named.counter == counter.name


def test_people_line_without_the_anchor_author_marks_nobody() -> None:
    authors = {11: Author("user2", "~~Struck~~")}
    line = card_block(_card(10), _config(), "Engine", authors).splitlines()[-1]
    assert line == "People: \\~\\~Struck\\~\\~ (11)"


def test_sources_link_the_anchor_and_the_next_messages_and_name_the_rest() -> None:
    config = _config()
    card = _card(12, message_ids=[3, 5, 12, 13, 14, 20, 21, 30])
    assert sources_line(card, config) == (
        "Sources: [12](https://t.me/c/1234/12), [13](https://t.me/c/1234/13), "
        "[14](https://t.me/c/1234/14), [20](https://t.me/c/1234/20), "
        "[21](https://t.me/c/1234/21); also 3, 5, 30"
    )
    late = _card(30, message_ids=[3, 5, 12, 13, 14, 20, 21, 30])  # nothing after it
    assert sources_line(late, config) == (
        "Sources: [13](https://t.me/c/1234/13), [14](https://t.me/c/1234/14), "
        "[20](https://t.me/c/1234/20), [21](https://t.me/c/1234/21), "
        "[30](https://t.me/c/1234/30); also 3, 5, 12"
    )
    few = _card(10, message_ids=[10, 11])
    assert sources_line(few, config) == (
        "Sources: [10](https://t.me/c/1234/10), [11](https://t.me/c/1234/11)"
    )


def _merged(anchors: list[int], answer: str = "Most owners use 5W-30.") -> Card:
    ids = sorted({i for a in anchors for i in (a, a + 1)})
    return _card(anchors[0], answer=answer, message_ids=ids, merged_from=anchors)


def test_merged_sources_keep_every_anchor_reachable_as_long_as_they_can() -> None:
    config = _config()
    lines = merged_sources_lines(_merged([10, 20, 30]), config)
    link = "[{0}](https://t.me/c/1234/{0})".format
    assert lines == [
        f"Sources: {link(30)}, {link(20)}, {link(10)}",  # newest first
        f"Sources: {link(30)}, {link(20)}; also 10",
        f"Sources: {link(30)}; also 20, 10",
        f"Sources: {link(30)}; also 20, +1 more",
        f"Sources: {link(30)}, +2 more",
    ]


def test_merged_card_takes_the_fullest_sources_line_that_fits() -> None:
    quarter = TokenCounter("a quarter of the characters", False, lambda text: len(text) // 4)
    anchors = list(range(1000, 1300, 10))  # 30 merged cards
    config = _config()
    seen = []
    for words in range(1, 400, 2):
        block = card_block(_merged(anchors, "word " * words), config, "Engine", None, quarter)
        line = block.splitlines()[-1]
        assert line.startswith("Sources: [1290](")
        seen.append(line)
        if line != merged_sources_lines(_merged(anchors), config)[-1]:
            assert quarter(block) <= CARD_TOKEN_LIMIT
    assert seen[0].count("](") == 30  # short answer: every anchor a link
    assert any("; also " in line and "more" not in line for line in seen)
    assert any(line.endswith(" more") and "; also " in line for line in seen)
    assert seen[-1] == "Sources: [1290](https://t.me/c/1234/1290), +29 more"


def test_people_line_of_a_merged_card_names_the_askers_newest_first() -> None:
    authors = {
        10: Author("user1", "First Asker"),
        11: Author("user9", "Someone Answering"),
        20: Author("user2", "Second Asker"),
        30: Author("user1", "First Asker"),
    }
    card = _merged([10, 20, 30])
    line = card_block(card, _config(publish_authors=True), "Engine", authors).splitlines()[-1]
    assert line == "People: First Asker (asked, 30), Second Asker (asked, 20)"
