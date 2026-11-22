"""Card deduplication with a fake model that groups cards by a tag in their question."""

import datetime as dt
import itertools
import json
import re
import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.config import ChatConfig, ChatSection, TopicSpec, load_config, write_config
from sarafan.dedup import (
    GroupingAnswer,
    MergeAnswer,
    MergeDraft,
    apply_dedup,
    assumed_groups,
    batches,
    cards_hash,
    compare_portions,
    grouping_request,
    join_groups,
    merge_request,
    merged_card,
    request_hash,
    reset_topics,
    run_dedup,
    write_sample,
)
from sarafan.errors import SarafanError
from sarafan.llm.client import LLMClient
from sarafan.llm.providers import ProviderError
from sarafan.llm.types import Completion, LLMError, Prices, Request, Usage
from sarafan.models import OTHER_TOPIC, Card
from sarafan.storage import Store
from sarafan.tokens import TokenCounter
from tests.conftest import ExportFactory
from tests.test_cards import CardProvider, _workspace, said

CHAT_ID = 1234
PRICES = Prices(input=1.0, output=10.0, cache_read=0.1, cache_write=1.25)
TAG = re.compile(r"#(\w+)")
GROUP_LINE = re.compile(r"^\[(\d+)\] (.*)$")
MERGE_HEAD = re.compile(r"^\[(\d+)\] \(([^)]*)\)$")


def _config(portion_size: int = 400, **overrides: object) -> ChatConfig:
    data: dict[str, object] = {
        "chat": ChatSection(
            name="Example Club",
            id=CHAT_ID,
            link_template="https://t.me/c/1234/{message_id}",
        ),
        "publish": {"notebook": "Cars"},
        "topics": ["Engine", "Tyres"],
        "dedup": {"portion_size": portion_size},
    }
    data.update(overrides)
    return ChatConfig.model_validate(data)


def _card(anchor: int, tag: str, topic: str = "Engine", **fields: Any) -> Card:
    """A card whose question carries `#tag`: the fake model groups cards by it."""
    data: dict[str, Any] = {
        "chat_id": CHAT_ID,
        "anchor_id": anchor,
        "kind": "qa",
        "question": f"Question {anchor} about #{tag}?",
        "answer": f"Answer {anchor}.",
        "consensus": "agreed",
        "confirmations": 1,
        "objections": 0,
        "date_from": dt.date(2024, 1, 1) + dt.timedelta(days=anchor),
        "date_to": dt.date(2024, 1, 1) + dt.timedelta(days=anchor + 1),
        "message_ids": [anchor, anchor + 1],
        "source_links": [f"https://t.me/c/1234/{anchor}", f"https://t.me/c/1234/{anchor + 1}"],
        "topic": topic,
    }
    return Card.model_validate(data | fields)


class DedupProvider:
    """Groups cards with the same tag; merges every card of a group into one."""

    model = "fake-model"

    def __init__(self, fail_tag: str | None = None, keep_tag: str | None = None) -> None:
        self.requests: list[Request] = []
        self.fail_tag = fail_tag  # merges holding this tag get invalid answers
        self.keep_tag = keep_tag  # merges holding this tag merge nothing

    def options(self) -> dict[str, object]:
        return {}

    def complete(self, request: Request) -> Completion:
        self.requests.append(request)
        text = request.turns[0].text
        if request.schema_name == "groups":
            tags: dict[str, list[int]] = {}
            for line in text.splitlines():
                match = GROUP_LINE.match(line)
                assert match is not None
                tag = TAG.search(match[2])
                assert tag is not None
                tags.setdefault(tag[1], []).append(int(match[1]))
            groups = [numbers for numbers in tags.values() if len(numbers) > 1]
            return Completion(json.dumps({"groups": groups}), Usage(input=500, output=50))
        if self.fail_tag and f"#{self.fail_tag}" in text:
            return Completion("{}", Usage(input=500, output=5))
        heads = [MERGE_HEAD.match(line) for line in text.splitlines()]
        found = [(int(m[1]), m[2]) for m in heads if m]
        if self.keep_tag and f"#{self.keep_tag}" in text:
            answer: dict[str, Any] = {"merges": [], "reason": "different questions"}
        else:
            disputed = any("disputed" in marks for _, marks in found)
            merge = {
                "cards": [number for number, _ in found],
                "question": "The merged question?",
                "answer": "What the answers agree on.",
                "conditions": "",
                "consensus": "disputed" if disputed else "agreed",
                "dispute": "Newer answers differ." if disputed else "",
            }
            answer = {"merges": [merge], "reason": ""}
        return Completion(json.dumps(answer), Usage(input=800, output=120))

    def count_input_tokens(self, request: Request) -> int:
        return 1000


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    with Store.open(tmp_path / "state.sqlite", CHAT_ID) as s:
        yield s


def _client(store: Store, provider: DedupProvider, **options: Any) -> LLMClient:
    return LLMClient(provider, PRICES, store.llm, store.llm, stage="dedup", **options)


CARDS = [
    _card(10, "oil"),
    _card(20, "filter"),
    _card(30, "oil", kind="experience"),
    _card(40, "belt"),
    _card(50, "filter", consensus="disputed", dispute="Brands differ.", objections=2),
    _card(60, "oil"),
    _card(70, "pressure", topic="Tyres"),
    _card(80, "studs", topic="Tyres"),
]


# Pieces


def test_batches_cover_every_pair_of_cards() -> None:
    cards = [_card(i, f"t{i}") for i in range(1, 12)]
    assert batches(cards, 6) == [cards]  # two portions: one request
    assert batches(cards[:1], 6) == []  # nothing to group
    pairs = batches(cards, 3)  # four portions: six pairs
    assert len(pairs) == 6
    assert all(len(batch) <= 6 for batch in pairs)
    for a, b in itertools.combinations(cards, 2):
        assert any(a in batch and b in batch for batch in pairs)
    assert batches(list(reversed(cards)), 3) == pairs  # date order, whatever came in


def test_join_groups_rechecks_chains_and_big_groups() -> None:
    joined = join_groups(
        [
            frozenset({1, 2}),
            frozenset({1, 2, 3}),  # holds the first whole: sure
            frozenset({5, 6}),
            frozenset({6, 7}),  # chained through 6, never held whole
            frozenset(range(100, 110)),  # above RECHECK_SIZE
        ]
    )
    assert joined.sure == [[1, 2, 3]]
    assert joined.recheck == [[5, 6, 7], list(range(100, 110))]
    assert joined.capped == 0


def test_recheck_boundary_is_eight_cards() -> None:
    eight = frozenset(range(1, 9))
    nine = frozenset(range(11, 20))
    joined = join_groups([eight, nine])
    assert joined.sure == [sorted(eight)]
    assert joined.recheck == [sorted(nine)]


def test_a_joined_group_above_the_cap_falls_back_to_the_answers_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sarafan.dedup.RECHECK_CAP", 4)
    joined = join_groups(
        [
            frozenset({1, 2, 3}),
            frozenset({3, 4}),  # chained through 3
            frozenset({4, 5, 6}),
            frozenset({8, 9}),
            frozenset({9, 10}),  # three cards: rechecked as usual
        ]
    )
    # Largest first, each card once: {1, 2, 3}, then {4, 5, 6}; {3, 4} has
    # one card left and goes.
    assert joined.sure == [[1, 2, 3], [4, 5, 6]]
    assert joined.recheck == [[8, 9, 10]]
    assert joined.capped == 1


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ([[1]], "at least two"),
        ([[1, 1]], "at least two"),
        ([[1, 4]], "card 4 is not in the list"),
        ([[1, 2], [2, 3]], "card 2 is in two groups"),
    ],
)
def test_grouping_answer_checks(groups: list[list[int]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        GroupingAnswer.model_validate({"groups": groups}, context={"count": 3})
    assert GroupingAnswer.model_validate({"groups": []}, context={"count": 3}).groups == []


def _merge(**changes: Any) -> dict[str, Any]:
    merge = {
        "cards": [1, 2],
        "question": "Which oil?",
        "answer": "5W-30, say most.",
        "conditions": "",
        "consensus": "agreed",
        "dispute": "",
    }
    return {"merges": [merge | changes], "reason": ""}


@pytest.mark.parametrize(
    ("changes", "kind"),
    [
        ({"cards": [1]}, "dedup_group"),
        ({"cards": [1, 5]}, "dedup_numbers"),
        ({"answer": "Ask user_3."}, "card_names"),
        ({"answer": " "}, "card_empty"),
        ({"conditions": "Petrol only.}],"}, "card_json_tail"),
        ({"consensus": "disputed"}, "card_dispute"),
        ({"cards": [2, 3]}, "dedup_dispute"),  # card 3 is disputed
        ({"answer": "word " * 500}, "card_size"),
        ({"answer": "This answer is written entirely in English words."}, "card_language"),
    ],
)
def test_merge_answer_checks(changes: dict[str, Any], kind: str) -> None:
    cards = [CARDS[0], CARDS[2], CARDS[4]]
    request = merge_request(_config(language="Russian"), cards, "CYRILLIC")
    context = dict(request.context or {})
    if kind != "card_language":
        context["script"] = None  # the tests keep to Latin script
    with pytest.raises(ValidationError) as caught:
        MergeAnswer.model_validate(_merge(**changes), context=context)
    assert caught.value.errors()[0]["type"] == kind
    MergeAnswer.model_validate(_merge(), context=context | {"script": None})
    two = {"merges": [_merge()["merges"][0], _merge(cards=[2, 3])["merges"][0]], "reason": ""}
    with pytest.raises(ValidationError, match="card 2 is in two merges"):
        MergeAnswer.model_validate(two, context=context | {"script": None})


def test_merged_card_sums_spans_and_keeps_every_message() -> None:
    first = _card(10, "oil", kind="experience", confirmations=2, objections=1)
    second = _card(30, "oil", confirmations=3, message_ids=[30, 31, 35])
    draft = MergeDraft(
        cards=[2, 1],
        question=" Which oil? ",
        answer="5W-30.",
        conditions="",
        consensus="agreed",
        dispute="",
    )
    card = merged_card(draft, [first, second])
    assert card.anchor_id == 10
    assert card.merged_from == [10, 30]
    assert card.kind == "qa"  # one of them is a qa card
    assert (card.confirmations, card.objections) == (5, 1)
    assert (card.date_from, card.date_to) == (first.date_from, second.date_to)
    assert card.message_ids == [10, 11, 30, 31, 35]
    assert card.source_links[:3] == [
        "https://t.me/c/1234/10",
        "https://t.me/c/1234/11",
        "https://t.me/c/1234/30",
    ]
    assert card.question == "Which oil?"
    other = [
        _card(1, "x", topic=OTHER_TOPIC, kind="experience", suggested_topic="Audio"),
        _card(5, "x", topic=OTHER_TOPIC, kind="experience"),
    ]
    merged = merged_card(draft, other)
    assert (merged.kind, merged.suggested_topic) == ("experience", "Audio")


def test_merge_request_measures_the_card_as_published() -> None:
    tokens: list[str] = []

    def record(text: str) -> int:
        tokens.append(text)
        return 10

    counter = TokenCounter("recording", False, record)
    request = merge_request(_config(), [CARDS[0], CARDS[2]], None, counter)
    MergeAnswer.model_validate(_merge(), context=request.context)
    assert tokens[0].startswith("## Which oil?\n*Example Club · Engine*")
    assert "Sources: [30](https://t.me/c/1234/30), [10](https://t.me/c/1234/10)" in tokens[0]


def test_request_hash_follows_what_shapes_the_answers(store: Store) -> None:
    client = _client(store, DedupProvider())
    base = request_hash(client, _config())
    assert request_hash(client, _config()) == base
    assert request_hash(client, _config(portion_size=100)) != base
    assert request_hash(client, _config(language="Russian")) != base
    renamed = _config()
    chat = renamed.chat.model_copy(update={"name": "Another Club"})
    assert request_hash(client, renamed.model_copy(update={"chat": chat})) != base
    moved = renamed.chat.model_copy(update={"link_template": "https://t.me/club/{message_id}"})
    assert request_hash(client, renamed.model_copy(update={"chat": moved})) != base
    assert cards_hash(CARDS) == cards_hash(reversed(CARDS))
    assert cards_hash(CARDS) != cards_hash(CARDS[1:])


# The stage


def _run(
    store: Store, provider: DedupProvider, config: ChatConfig | None = None, **options: Any
) -> Any:
    client = _client(
        store,
        provider,
        concurrency=options.pop("concurrency", 2),
        budget=options.pop("budget", None),
    )
    return run_dedup(store, client, config or _config(), CARDS, **options), client


def _applied(store: Store, config: ChatConfig | None = None, cards: list[Card] = CARDS) -> Any:
    fingerprint = request_hash(_client(store, DedupProvider()), config or _config())
    return apply_dedup(cards, store.load_dedup(), fingerprint)


def test_run_groups_merges_and_publishes_merged_cards(store: Store) -> None:
    provider = DedupProvider()
    run, _ = _run(store, provider)
    assert (run.topics, run.grouped, run.reused, run.grouping_requests) == (2, 2, 0, 2)
    assert (run.merges_sent, run.merged_groups, run.kept_groups, run.failed_groups) == (2, 2, 0, 0)
    engine, tyres = run.counts
    assert (engine.topic, engine.before, engine.groups, engine.merged, engine.replaced) == (
        "Engine",
        6,
        2,
        2,
        5,
    )
    assert engine.after == 3
    assert (tyres.before, tyres.groups, tyres.after) == (2, 0, 2)

    applied = _applied(store)
    assert (applied.ran, applied.stale, applied.merged, applied.replaced) == (True, [], 2, 5)
    by_anchor = {card.anchor_id: card for card in applied.cards}
    assert sorted(by_anchor) == [10, 20, 40, 70, 80]
    oil, filters = by_anchor[10], by_anchor[20]
    assert oil.merged_from == [10, 30, 60]
    assert (oil.confirmations, oil.consensus) == (3, "agreed")
    assert filters.merged_from == [20, 50]
    assert (filters.consensus, filters.objections) == ("disputed", 2)

    again, second = _run(store, DedupProvider())
    assert (again.reused, again.grouped, again.merges_sent) == (2, 0, 0)
    assert second.summary.requests == 0


def test_a_changed_topic_is_grouped_again_and_stale_until_then(store: Store) -> None:
    _run(store, DedupProvider())
    changed = [*CARDS[:-1], _card(80, "studs", topic="Tyres", answer="A newer answer.")]
    applied = _applied(store, cards=changed)
    assert applied.stale == ["Tyres"]
    assert {c.anchor_id for c in applied.cards} == {10, 20, 40, 70, 80}  # Engine still merged
    provider = DedupProvider()
    client = _client(store, provider)
    run = run_dedup(store, client, _config(), changed)
    assert (run.reused, run.grouped, run.merges_sent) == (1, 1, 0)
    assert len(provider.requests) == 1  # only the Tyres grouping
    assert _applied(store, cards=changed).stale == []
    assert _applied(store, config=_config(portion_size=2), cards=changed).stale == [
        "Engine",
        "Tyres",
    ]


def test_resetting_one_topic_keeps_the_others_merged(store: Store) -> None:
    oil = [_card(1, "oil"), _card(2, "oil")]
    tyres = [_card(3, "studs", topic="Tyres"), _card(4, "studs", topic="Tyres")]
    # Without any result, a reset (or a typo) leaves no mark behind.
    assert reset_topics(store, ["Engine", "Engnie"]) == 0
    assert store.load_dedup() == {}
    assert (_applied(store, cards=[*oil, *tyres]).ran, _applied(store).stale) == (False, [])
    client = _client(store, DedupProvider())
    run_dedup(store, client, _config(), [*oil, *tyres])
    assert _applied(store, cards=[*oil, *tyres]).merged == 2
    assert reset_topics(store, ["Engine"]) == 1
    applied = _applied(store, cards=[*oil, *tyres])
    assert (applied.stale, applied.reset, applied.merged) == ([], ["Engine"], 1)
    assert {c.anchor_id for c in applied.cards} == {1, 2, 3}
    run = run_dedup(store, _client(store, DedupProvider()), _config(), [*oil, *tyres])
    assert (run.reused, run.grouped) == (1, 1)  # the next run groups it again
    assert _applied(store, cards=[*oil, *tyres]).merged == 2
    # Marks alone are no result: with every topic reset nothing is stale.
    assert reset_topics(store, ["Engine", "Tyres", "Engnie"]) == 2
    applied = _applied(store, cards=[*oil, *tyres, _card(5, "x", topic="Brakes")])
    assert (applied.ran, applied.stale, applied.reset) == (False, [], ["Engine", "Tyres"])
    assert set(store.load_dedup()) == {"Engine", "Tyres"}
    assert reset_topics(store, None) == 2
    assert store.load_dedup() == {}


def test_a_merged_card_kept_apart_leaves_its_cards_alone(store: Store) -> None:
    _run(store, DedupProvider())
    fingerprint = request_hash(_client(store, DedupProvider()), _config())
    applied = apply_dedup(
        CARDS, store.load_dedup(), fingerprint, keep_apart=lambda c: c.anchor_id == 10
    )
    assert (applied.kept_apart, applied.merged, applied.replaced) == (1, 1, 2)
    assert {c.anchor_id for c in applied.cards} == {10, 20, 30, 40, 60, 70, 80}


def test_dedup_leaves_shared_anchors_alone_even_across_topics(store: Store) -> None:
    _run(store, DedupProvider())
    extra = _card(10, "pressure", "Tyres", anchor_slot=2)
    cards = [*CARDS, extra]
    applied = _applied(store, cards=cards)
    assert CARDS[0] in applied.cards
    assert extra in applied.cards
    assert "Engine" in applied.stale
    run_dedup(store, _client(store, DedupProvider()), _config(), cards)
    applied = _applied(store, cards=cards)
    assert CARDS[0] in applied.cards
    assert extra in applied.cards
    assert applied.stale == []


class SplittingProvider(DedupProvider):
    """Merges only the first two cards of a group of three or more."""

    def complete(self, request: Request) -> Completion:
        completion = super().complete(request)
        if request.schema_name != "merges":
            return completion
        answer = json.loads(completion.text)
        for merge in answer["merges"]:
            merge["cards"] = merge["cards"][:2]
        return Completion(json.dumps(answer), completion.usage)


def test_verdicts_of_the_merge_step(store: Store) -> None:
    run, _ = _run(store, SplittingProvider(keep_tag="filter"))
    v = run.verdicts
    # oil (10, 30, 60): two merged, one left apart; filter (20, 50): kept apart.
    assert (v.groups, v.whole, v.split, v.kept, v.waiting) == (2, 0, 1, 1, 0)
    assert (v.grouped_cards, v.left_apart, v.merged_cards) == (5, 3, 1)
    assert v.merged_pairs == {frozenset({10, 30})}


def test_the_sample_names_the_cards_left_apart(store: Store, tmp_path: Path) -> None:
    run, _ = _run(store, SplittingProvider(keep_tag="filter"), sample=2)
    path = tmp_path / "sample.txt"
    write_sample(path, run)
    blocks = path.read_text("utf-8").split("\n\n")
    oil = next(b for b in blocks if "#oil" in b)
    filters = next(b for b in blocks if "#filter" in b)
    assert oil.endswith("\nleft apart: 60")  # 10 and 30 merged
    assert filters.rstrip().endswith("\nleft apart: 20, 50")  # kept apart


def test_one_topic_is_run_alone_and_the_others_are_left_as_they_are(store: Store) -> None:
    _run(store, DedupProvider())
    before = store.load_dedup()["Tyres"]
    changed = [_card(10, "oil", answer="A newer answer."), *CARDS[1:]]
    provider = DedupProvider()
    run = run_dedup(store, _client(store, provider), _config(), changed, topic="Engine")
    assert (run.topics, run.grouped, run.reused) == (1, 1, 0)
    assert [c.topic for c in run.counts] == ["Engine"]
    assert all("#studs" not in r.turns[0].text for r in provider.requests)
    assert store.load_dedup()["Tyres"] == before  # untouched, still current
    assert _applied(store, cards=changed).stale == []
    # A topic run never forgets other topics, even without their cards.
    run_dedup(store, _client(store, provider), _config(), changed[:6], topic="Engine")
    assert set(store.load_dedup()) == {"Engine", "Tyres"}
    with pytest.raises(SarafanError, match="no current cards in topic 'Brakes'"):
        run_dedup(store, _client(store, provider), _config(), changed, topic="Brakes")


def test_a_one_topic_run_retries_no_recheck_of_another_topic(store: Store) -> None:
    cards = [*CARDS[:6], _card(70, "studs", topic="Tyres"), _card(80, "studs", topic="Tyres")]
    run_dedup(store, _client(store, DedupProvider()), _config(), cards)
    store.save_dedup_merge("Tyres", 0, status="unchecked", reason="recheck failed: x")
    provider = DedupProvider()
    run = run_dedup(store, _client(store, provider), _config(), cards, topic="Engine")
    assert run.rechecked == 0
    assert all("#studs" not in r.turns[0].text for r in provider.requests)
    assert store.load_dedup()["Tyres"].groups[0].status == "unchecked"


def test_results_of_topics_without_cards_are_forgotten(store: Store) -> None:
    _run(store, DedupProvider())
    client = _client(store, DedupProvider())
    run_dedup(store, client, _config(), CARDS[:6])
    assert set(store.load_dedup()) == {"Engine"}


def test_portions_find_repeats_across_them_and_recheck_chains(store: Store) -> None:
    provider = DedupProvider()
    run, client = _run(store, provider, _config(portion_size=2))
    assert run.largest_recheck == 3
    # Engine: six cards in three portions, three pair requests; Tyres: one.
    groupings = [r for r in provider.requests if r.schema_name == "groups"]
    assert len(groupings) == 4 + 1  # and one recheck
    # The three oil cards (10, 30, 60) sit in three portions: no pair holds
    # them all, so the joined group is checked once more on its own cards.
    assert groupings[-1].turns[0].text.splitlines() == [
        "[1] Question 10 about #oil?",
        "[2] report: Question 30 about #oil?",
        "[3] Question 60 about #oil?",
    ]
    applied = _applied(store, _config(portion_size=2))
    assert {c.anchor_id: c.merged_from for c in applied.cards if c.merged_from} == {
        10: [10, 30, 60],
        20: [20, 50],
    }
    assert client.summary.requests == len(provider.requests)


def test_failed_and_kept_merges(store: Store) -> None:
    run, _ = _run(store, DedupProvider(fail_tag="oil", keep_tag="filter"))
    assert (run.merged_groups, run.kept_groups, run.failed_groups) == (0, 1, 1)
    groups = store.load_dedup()["Engine"].groups
    assert [(g.member_ids, g.status) for g in groups] == [
        ([10, 30, 60], "failed"),
        ([20, 50], "kept"),
    ]
    assert groups[1].reason == "different questions"
    applied = _applied(store)
    assert (applied.stale, applied.merged, applied.failed) == ([], 0, 1)
    assert len(applied.cards) == len(CARDS)
    retry, _ = _run(store, DedupProvider())
    assert (retry.merges_sent, retry.merged_groups) == (1, 1)  # only the failed group
    assert _applied(store).merged == 1


def test_sample_merges_a_few_groups_and_writes_them(store: Store, tmp_path: Path) -> None:
    run, _ = _run(store, DedupProvider(), sample=1, seed=3)
    assert (run.grouped, run.merges_sent) == (2, 1)
    assert len(run.samples) == 1
    topic, group, cards = run.samples[0]
    assert (topic, group.status) == ("Engine", "merged")
    assert _applied(store).stale == ["Engine"]  # the other group waits for a full run
    path = tmp_path / "sample.txt"
    write_sample(path, run)
    text = path.read_text("utf-8")
    assert text.startswith("=== Engine, group ")
    assert "--- merged\n* [" in text
    assert len(cards) == len(group.member_ids)
    full, _ = _run(store, DedupProvider())
    assert full.merges_sent == 1
    assert _applied(store).stale == []


def test_dry_run_prices_grouping_and_projects_merges(store: Store) -> None:
    provider = DedupProvider()
    run, _ = _run(store, provider, dry_run=True)
    assert provider.requests == []
    assert run.estimated_cost == pytest.approx(2 * (1000 * 1.0 + 4000 * 10.0) / 1e6)
    assert run.projected_cost == 0.0  # six cards: a fifth of them is no group of two
    assert store.load_dedup() == {}
    _run(store, DedupProvider(fail_tag="oil"))
    again, _ = _run(store, DedupProvider(), dry_run=True)
    assert again.estimated_cost == pytest.approx((1000 * 1.0 + 3000 * 10.0) / 1e6)  # the retry
    many = [_card(i, f"t{i}") for i in range(1, 26)]
    assert [len(g) for g in assumed_groups(many)] == [2, 3]


def test_a_budget_stop_keeps_what_is_done(store: Store) -> None:
    run, _ = _run(store, DedupProvider(), budget=0.01, concurrency=1)
    assert run.stopped.startswith("budget of $0.01 reached")
    assert run.grouped == 0  # grouping answers are cached; nothing half-stored
    run, _ = _run(store, DedupProvider())
    assert run.grouped == 2


class BrokenGrouping(DedupProvider):
    def complete(self, request: Request) -> Completion:
        if request.schema_name == "groups" and "#pressure" in request.turns[0].text:
            return Completion("{}", Usage(input=10, output=1))
        return super().complete(request)


class BrokenRecheck(DedupProvider):
    """Every grouping request of three cards (the recheck here) gets an invalid answer."""

    def complete(self, request: Request) -> Completion:
        lines = request.turns[0].text.splitlines()
        if request.schema_name == "groups" and len(lines) == 3:
            return Completion("{}", Usage(input=10, output=1))
        return super().complete(request)


def test_a_failed_recheck_keeps_its_cards_and_not_the_topic_back(store: Store) -> None:
    run, _ = _run(store, BrokenRecheck(), _config(portion_size=2))
    assert (run.grouped, run.failed_topics, run.unchecked) == (2, [], 1)
    groups = store.load_dedup()["Engine"].groups
    oil = next(g for g in groups if g.member_ids == [10, 30, 60])
    assert oil.status == "unchecked"
    assert oil.reason.startswith("recheck failed: ")
    assert run.still_failing == 1
    applied = _applied(store, _config(portion_size=2))
    assert (applied.stale, applied.failed) == ([], 1)
    assert {c.anchor_id: c.merged_from for c in applied.cards if c.merged_from} == {20: [20, 50]}
    with pytest.raises(LLMError, match="a recheck at portion size 2 failed"):
        compare_portions(_client(store, BrokenRecheck()), _config(), CARDS[:6], (400, 2))
    # It fails again: kept, with the new reason, and nothing else is sent.
    again, client = _run(store, BrokenRecheck(), _config(portion_size=2))
    assert (again.rechecked, again.still_failing, again.merges_sent) == (1, 1, 0)
    assert client.summary.requests == 3  # the recheck and its two retries
    # The next ordinary run gets an answer: the group is merged.
    retry, _ = _run(store, DedupProvider(), _config(portion_size=2))
    assert (retry.rechecked, retry.grouped, retry.merges_sent) == (1, 0, 1)
    assert retry.still_failing == 0
    merged = _applied(store, _config(portion_size=2))
    assert {c.anchor_id: c.merged_from for c in merged.cards if c.merged_from} == {
        10: [10, 30, 60],
        20: [20, 50],
    }


def test_a_failed_grouping_leaves_its_topic_unmerged(store: Store) -> None:
    run, _ = _run(store, BrokenGrouping())
    assert run.failed_topics == ["Tyres"]
    assert set(store.load_dedup()) == {"Engine"}
    assert _applied(store).stale == ["Tyres"]


class RateLimited(DedupProvider):
    def complete(self, request: Request) -> Completion:
        if request.schema_name == "merges":
            raise ProviderError("rate limited")
        return super().complete(request)


def test_a_provider_error_in_merging_stops_the_run(store: Store) -> None:
    run, _ = _run(store, RateLimited(), concurrency=1)
    assert run.stopped == "rate limited"
    assert run.grouped == 2
    assert not store.load_dedup()["Engine"].complete


def test_compare_portions_counts_pairs(store: Store) -> None:
    client = _client(store, DedupProvider())
    engine = CARDS[:6]
    result = compare_portions(client, _config(), engine, (400, 2))
    assert result.sizes == (400, 2)
    assert result.requests == (1, 4)
    assert result.groups == (2, 2)
    assert result.grouped_cards == (5, 5)
    assert result.pairs == (4, 4)
    assert result.only == (0, 0)
    assert result.largest_recheck == (0, 3)
    assert result.capped == (0, 0)
    # The merge step takes every group whole at both sizes.
    for verdicts in result.verdicts:
        assert (verdicts.groups, verdicts.whole, verdicts.split, verdicts.kept) == (2, 2, 0, 0)
        assert (verdicts.grouped_cards, verdicts.left_apart, verdicts.merged_cards) == (5, 0, 2)
    assert result.shared_merged_pairs == 4
    with pytest.raises(LLMError, match="portion size 400"):
        compare_portions(_client(store, BrokenGrouping()), _config(), CARDS[6:], (400, 2))


def test_grouping_request_numbers_the_questions() -> None:
    request = grouping_request(_config(), [CARDS[0], CARDS[2]])
    assert request.turns[0].text == (
        "[1] Question 10 about #oil?\n[2] report: Question 30 about #oil?"
    )
    assert request.context == {"count": 2}


# Command line


class ChatProvider(DedupProvider):
    """Cards as the card tests extract them, then groups and merges by tag."""

    def __init__(self, fail_tag: str | None = None) -> None:
        super().__init__(fail_tag=fail_tag)
        self.cards = CardProvider()

    def complete(self, request: Request) -> Completion:
        if request.schema_name == "cards":
            return self.cards.complete(request)
        return super().complete(request)


TAGS = {1: "oil", 21: "filter", 41: "oil", 61: "filter", 81: "belt"}
TAGGED_CHAT = [
    said(i, f"about #{TAGS[i]}?" if i in TAGS else f"reply {i} #r{i}") for i in range(1, 101)
]


def test_dedup_command_and_publishing(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.commands.common.PROGRESS_SECONDS", 0.0)
    workspace = _workspace(make_export, TAGGED_CHAT)
    export = str(workspace.export)
    out = str(tmp_path / "docs")
    runner = CliRunner()

    nothing = runner.invoke(app, ["dedup", "run", export])
    assert nothing.exit_code == 1
    assert "run `sarafan cards` first" in nothing.output
    assert runner.invoke(app, ["cards", export]).exit_code == 0
    plain = runner.invoke(app, ["publish", export, "--to-dir", out])
    assert (plain.exit_code, plain.stderr) == (0, "")
    assert "documents: 1 from 5 cards" in plain.output
    assert "estimated cost: $" in runner.invoke(app, ["dedup", "run", export, "--dry-run"]).output

    sample = runner.invoke(app, ["dedup", "sample", export, "--count", "1"])
    assert sample.exit_code == 0, sample.output
    assert "dedup: grouping: 1/1 done" in sample.stderr
    for line in (
        "wrote 1 groups to",
        "merge step on the sample: 1 groups answered: merged whole 1",
        "merge step: 1 groups answered: merged whole 1, split 0, kept apart 0; 1 waiting",
    ):
        assert line in sample.output
    assert (workspace.state_dir / "dedup_sample.txt").read_text("utf-8").startswith("=== Engine")
    # Without the opt-in, publish ignores dedup results, stale or not.
    ignored = runner.invoke(app, ["publish", export, "--to-dir", out])
    assert (ignored.exit_code, "documents: 1 from 5 cards" in ignored.output) == (0, True)
    assert "dedup results are not used (use_dedup = false" in ignored.stderr
    _use_dedup(workspace)
    stale = runner.invoke(app, ["publish", export, "--to-dir", out])
    retry = shlex.join(["sarafan", "publish", export, "--to-dir", out, "--partial"])
    assert (
        stale.exit_code,
        "unfinished or out of date for 1 of 1 topics (Engine)" in stale.output,
        f"run it again, or `{retry}`" in stale.output,
    ) == (1, True, True), stale.output
    partial = runner.invoke(app, ["publish", export, "--to-dir", out, "--partial"])
    assert partial.exit_code == 0, partial.output
    assert "publishing them unmerged (--partial)" in partial.stderr

    full = runner.invoke(app, ["dedup", "run", export])
    assert full.exit_code == 0, full.output
    assert "topics: 1, unchanged 1, grouped 0" in full.output
    assert "groups merged: sent 1, merged 1, kept apart 0, failed 0" in full.output
    assert "  Engine: 5 -> 3 (2, 2 from 4, 0)" in full.output
    assert "total: 5 -> 3 cards in 1 current topics" in full.output
    merged = runner.invoke(app, ["publish", export, "--to-dir", out])
    assert merged.exit_code == 0, merged.output
    assert "dedup: 2 merged cards in place of 4" in merged.output
    assert "documents: 1 from 3 cards" in merged.output

    reset = runner.invoke(app, ["dedup", "reset", export, "--topic", "Engine"])
    assert (
        "forgot dedup results of 1 topics\npublish uses the original cards of 'Engine'"
        in reset.output
    )
    again = runner.invoke(app, ["publish", export, "--to-dir", out])
    assert again.exit_code == 0, again.output
    assert "note: dedup undone for Engine; publishing the cards unmerged" in again.stderr
    assert "documents: 1 from 5 cards" in again.output
    everything = runner.invoke(app, ["dedup", "reset", export])
    assert "publish uses the original cards until" in everything.output
    plain = runner.invoke(app, ["publish", export, "--to-dir", out])
    assert "`sarafan dedup` has not run" in plain.stderr


def test_stats_share_current_cards_with_dedup(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: ChatProvider())
    workspace = _workspace(make_export, TAGGED_CHAT)
    export = str(workspace.export)
    runner = CliRunner()
    for command in (["cards", export], ["dedup", "run", export]):
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output
    with patch.object(
        Store, "load_messages", autospec=True, side_effect=Store.load_messages
    ) as load:
        stats = runner.invoke(app, ["stats", export])
    assert stats.exit_code == 0, stats.output
    assert "current cards: 5" in stats.output
    assert "cards 5 -> 3" in stats.output
    load.assert_called_once()


def _use_dedup(workspace: Any) -> None:
    path = workspace.export.parent / "sarafan.toml"
    config = load_config(path)
    publish = config.publish.model_copy(update={"use_dedup": True})
    write_config(path, config.model_copy(update={"publish": publish}))


class TwoTopicProvider(ChatProvider):
    """As ChatProvider, but cards about filters go to the Tyres topic."""

    def complete(self, request: Request) -> Completion:
        completion = super().complete(request)
        if request.schema_name != "cards":
            return completion
        answer = json.loads(completion.text)
        for card in answer["cards"]:
            if "#filter" in card["question"]:
                card["topic"] = "Tyres"
        return Completion(json.dumps(answer), completion.usage)


def test_dedup_command_runs_one_topic(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: TwoTopicProvider())
    workspace = _workspace(make_export, TAGGED_CHAT)
    path = workspace.export.parent / "sarafan.toml"
    topics = [TopicSpec(title="Engine"), TopicSpec(title="Tyres")]
    write_config(path, load_config(path).model_copy(update={"topics": topics}))
    export = str(workspace.export)
    runner = CliRunner()
    assert runner.invoke(app, ["cards", export]).exit_code == 0

    def stored() -> dict[str, Any]:
        with workspace.open_store() as store:
            return store.load_dedup()

    sample = runner.invoke(app, ["dedup", "sample", export, "--topic", "Engine", "--count", "1"])
    assert sample.exit_code == 0, sample.output
    assert "topics: 1, unchanged 0, grouped 1" in sample.output
    text = (workspace.state_dir / "dedup_sample.txt").read_text("utf-8")
    assert text.startswith("=== Engine, group 0: merged")
    assert "=== Tyres" not in text
    assert set(stored()) == {"Engine"}  # Tyres not grouped

    one = runner.invoke(app, ["dedup", "run", export, "--topic", "Engine"])
    assert one.exit_code == 0, one.output
    assert "  Engine: " in one.output
    assert "  Tyres: " not in one.output
    assert set(stored()) == {"Engine"}

    assert runner.invoke(app, ["dedup", "run", export]).exit_code == 0  # the rest
    tyres = stored()["Tyres"]
    again = runner.invoke(app, ["dedup", "run", export, "--topic", "Engine"])
    assert again.exit_code == 0, again.output
    assert stored()["Tyres"] == tyres  # untouched


def test_dedup_command_compares_portion_sizes(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: ChatProvider())
    workspace = _workspace(make_export, TAGGED_CHAT)
    export = str(workspace.export)
    runner = CliRunner()
    assert runner.invoke(app, ["cards", export]).exit_code == 0
    for bad, message in (
        (["--sizes", "400,100"], "compare needs --topic"),
        (["--sizes", "400", "--topic", "Engine"], "two portion sizes"),
        (["--sizes", "400,1", "--topic", "Engine"], "at least 2"),
        (["--sizes", "400,2", "--topic", "Nothing"], "fewer than two current cards"),
    ):
        result = runner.invoke(app, ["dedup", "compare", export, *bad])
        assert result.exit_code == 1, bad
        assert message in result.output
    compare = runner.invoke(
        app, ["dedup", "compare", export, "--sizes", "400,2", "--topic", "Engine"]
    )
    assert compare.exit_code == 0, compare.output
    assert "portion size 400: 1 requests, 2 groups, 4 grouped cards, 2 pairs, 0 pairs" in (
        compare.output
    )
    assert "portion size 2: " in compare.output
    assert (
        "  merge step at 400: 2 groups answered: merged whole 2, split 0, kept apart 0; "
        "0 waiting or failing; of 4 grouped cards 0 left apart, the rest in 2 merged cards"
    ) in compare.output
    assert "  cards before -> after: 5 -> 3" in compare.output
    assert "merged pairs: 2 at 400, 2 at 2, 2 shared" in compare.output
    with workspace.open_store() as store:
        assert store.load_dedup() == {}  # a comparison stores no results
    priced = runner.invoke(
        app, ["dedup", "compare", export, "--sizes", "400,2", "--topic", "Engine", "--dry-run"]
    )
    assert "before rechecks and merges (nothing sent)" in priced.output


def test_publish_warns_about_failed_and_held_back_merges(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "sarafan.llm.factory.make_provider", lambda settings: ChatProvider(fail_tag="filter")
    )
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.dedup.RECHECK_SIZE", 1)  # every group is grouped again
    workspace = _workspace(make_export, TAGGED_CHAT)
    export = str(workspace.export)
    runner = CliRunner()
    assert runner.invoke(app, ["cards", export]).exit_code == 0
    _use_dedup(workspace)
    run = runner.invoke(app, ["dedup", "run", export])
    assert run.exit_code == 0, run.output
    assert "largest joined group grouped again in one request: 2 cards" in run.output
    assert "merged 1, kept apart 0, failed 1" in run.output
    # The merged card mentions someone: its cards are published one by one.
    monkeypatch.setattr(
        "sarafan.pipeline.mentions_participant", lambda card, _: bool(card.merged_from)
    )
    published = runner.invoke(app, ["publish", export, "--to-dir", str(tmp_path / "d")])
    assert published.exit_code == 0, published.output
    assert "1 groups failed in `sarafan dedup` and are published unmerged" in published.stderr
    assert "1 merged cards mention a participant; their cards are published unmerged" in (
        published.stderr
    )
    assert "dedup: 0 merged cards in place of 0" in published.output
    assert "documents: 1 from 5 cards" in published.output


class ChatWithBrokenRecheck(ChatProvider):
    def complete(self, request: Request) -> Completion:
        lines = request.turns[0].text.splitlines()
        if request.schema_name == "groups" and len(lines) == 2:
            return Completion("{}", Usage(input=10, output=1))
        return super().complete(request)


def test_dedup_command_reports_capped_and_unchecked_groups(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.dedup.RECHECK_SIZE", 1)  # every group is grouped again
    workspace = _workspace(make_export, TAGGED_CHAT)
    export = str(workspace.export)
    runner = CliRunner()
    assert runner.invoke(app, ["cards", export]).exit_code == 0
    monkeypatch.setattr("sarafan.dedup.RECHECK_CAP", 1)  # ... unless above the cap
    capped = runner.invoke(app, ["dedup", "run", export])
    assert "split back into the groups the requests returned: 2" in capped.output
    monkeypatch.setattr("sarafan.dedup.RECHECK_CAP", 50)
    monkeypatch.setattr(
        "sarafan.llm.factory.make_provider", lambda settings: ChatWithBrokenRecheck()
    )
    assert runner.invoke(app, ["dedup", "reset", export]).exit_code == 0
    unchecked = runner.invoke(app, ["dedup", "run", export])
    assert unchecked.exit_code == 0, unchecked.output
    assert "2 groups still failing (their merge, or the recheck of a joined group)" in (
        unchecked.stderr
    )
    assert "  Engine: 5 -> 5 (2, 0 from 0, 2)" in unchecked.output
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: ChatProvider())
    retried = runner.invoke(app, ["dedup", "run", export])
    assert "rechecks that failed before, tried again: 2" in retried.output
    assert "  Engine: 5 -> 3 (2, 2 from 4, 0)" in retried.output
    assert "still failing" not in retried.stderr


class Stopping(ChatProvider):
    def complete(self, request: Request) -> Completion:
        if request.schema_name == "merges":
            raise ProviderError("rate limited")
        return super().complete(request)


def test_dedup_command_reports_a_stop(
    make_export: ExportFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: ChatProvider())
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda settings: ChatProvider())
    workspace = _workspace(make_export, TAGGED_CHAT)
    export = str(workspace.export)
    assert CliRunner().invoke(app, ["cards", export]).exit_code == 0
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: Stopping())
    stopped = CliRunner().invoke(app, ["dedup", "run", export])
    assert stopped.exit_code == 1
    assert "stopped early, finished answers are kept: rate limited" in stopped.output
