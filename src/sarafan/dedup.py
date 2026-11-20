"""`sarafan dedup` (experimental): merge cards that say the same thing into one card.

Not part of the standard pipeline: `publish` uses merged cards only with
`use_dedup = true`. On a real topic of 1,956 cards it saved 9-15% of the
cards, which the owner judged not worth the cost.

Works inside one topic at a time, in two steps:

1. Grouping. The model reads the questions of a topic's cards (in date
   order, numbered) and returns groups of cards asking the same question.
   A topic of up to two portions (`[dedup] portion_size` cards each) is one
   request; a larger one is a request per pair of portions, so every two
   cards of a topic meet in at least one request. Groups of different
   requests sharing a card are joined. A joined group that no single answer
   held whole, or one larger than RECHECK_SIZE, is grouped once more on its
   own cards, so a chain of two loose answers cannot merge unrelated cards.
2. Merging. One request per group shows the model the full cards; it merges
   each set of cards that really ask the same question into one card and
   may leave any card out. Our code adds up the counts, spans the dates and
   keeps every message id; the model writes only the texts.

Original cards are never changed. A topic's result is current while its
card set and the requests are what they were grouped from; `publish` uses
merged cards only then.
"""

import hashlib
import itertools
import json
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, ValidationInfo, model_validator
from pydantic_core import PydanticCustomError

from sarafan.cards import (
    card_text,
)
from sarafan.config import ChatConfig
from sarafan.documents import card_block
from sarafan.errors import SarafanError
from sarafan.llm.client import BudgetExceeded, LLMClient, Progress
from sarafan.llm.providers import ProviderError
from sarafan.llm.types import CacheKey, LLMError, Request, Turn
from sarafan.models import OTHER_TOPIC, Card
from sarafan.stages import fingerprint as stage_fingerprint
from sarafan.storage import DedupGroup, DedupStatus, DedupTopic, Store
from sarafan.text import (
    TEXT_FIELDS,
    chat_script,
    check_json_tail,
    check_language,
    check_names,
    dominant_script,
)
from sarafan.tokens import CARD_TOKEN_LIMIT, TokenCounter, chunk_counter

# A new version never reuses answers or results of an old one.
PROMPT_VERSION = 1
GROUPING_OUTPUT_TOKENS = 4000
MERGE_OUTPUT_TOKENS = 3000
# A joined group above this size is grouped again on its own cards.
RECHECK_SIZE = 8
# A joined group above this size is not grouped again as one long list: it
# falls back to the groups the requests returned (see `split_back`).
RECHECK_CAP = 50
SAMPLE_FILE_NAME = "dedup_sample.txt"
# The request hash of a topic whose merges the owner undid with
# `dedup --reset --topic`: published unmerged, and not stale, until the next
# `sarafan dedup` groups it again.
DEFAULT_SAMPLE_GROUPS = 50
# Dry run: merges of topics not grouped yet are priced as if this share of
# their cards were repeats, in groups of two and three.
ASSUMED_REPEAT_SHARE = 0.2


# What the model returns


class GroupingAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    groups: list[list[int]]

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> Self:
        count = (info.context or {}).get("count")
        seen: set[int] = set()
        for group in self.groups:
            if len(set(group)) < 2:  # noqa: PLR2004 - a group is two cards or more
                raise PydanticCustomError(
                    "dedup_group", "every group needs at least two different card numbers"
                )
            for number in group:
                if isinstance(count, int) and not 1 <= number <= count:
                    raise PydanticCustomError(
                        "dedup_numbers",
                        "card {number} is not in the list (1 to {count})",
                        {"number": number, "count": count},
                    )
                if number in seen:
                    raise PydanticCustomError(
                        "dedup_numbers",
                        "card {number} is in two groups; put each card in one group at most",
                        {"number": number},
                    )
                seen.add(number)
        return self


class MergeDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cards: list[int]
    question: str
    answer: str
    conditions: str
    consensus: Literal["agreed", "disputed", "single"]
    dispute: str


# Measures a draft as published: its tokens in document form.
type Measure = Callable[[MergeDraft], int]


class MergeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    merges: list[MergeDraft]
    reason: str  # why cards were left apart; may be empty

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> Self:
        """Numbers, text rules and size; the error types are logged as kinds."""
        context = info.context or {}
        count, measure = context.get("count"), context.get("measure")
        disputed = context.get("disputed")
        flagged = set(disputed) if isinstance(disputed, list) else set()
        seen: set[int] = set()
        for merge in self.merges:
            if len(set(merge.cards)) < 2:  # noqa: PLR2004 - a merge joins two cards or more
                raise PydanticCustomError(
                    "dedup_group", "every merge joins at least two different cards"
                )
            for number in merge.cards:
                if isinstance(count, int) and not 1 <= number <= count:
                    raise PydanticCustomError(
                        "dedup_numbers",
                        "card {number} is not in the list (1 to {count})",
                        {"number": number, "count": count},
                    )
                if number in seen:
                    raise PydanticCustomError(
                        "dedup_numbers",
                        "card {number} is in two merges; use each card once at most",
                        {"number": number},
                    )
                seen.add(number)
            texts = {name: getattr(merge, name) for name in TEXT_FIELDS}
            check_names(texts)
            check_json_tail(texts, info.context)
            if not merge.question.strip() or not merge.answer.strip():
                raise PydanticCustomError("card_empty", "question and answer must not be empty")
            if (merge.consensus == "disputed") != bool(merge.dispute.strip()):
                raise PydanticCustomError(
                    "card_dispute", "dispute must say what is disputed, and only when disputed"
                )
            kept = sorted(set(merge.cards) & flagged)
            if kept and merge.consensus != "disputed":
                raise PydanticCustomError(
                    "dedup_dispute",
                    "card {number} is disputed; a merge holding it is disputed too",
                    {"number": kept[0]},
                )
            check_language(texts, context)
            if callable(measure):
                tokens = measure(merge)
                if isinstance(tokens, int) and tokens > CARD_TOKEN_LIMIT:
                    raise PydanticCustomError(
                        "card_size",
                        "a merged card takes {tokens} tokens as published, over the limit of "
                        "{limit}; shorten its answer and conditions",
                        {"tokens": tokens, "limit": CARD_TOKEN_LIMIT},
                    )
        return self


# Requests


def _language(config: ChatConfig) -> str:
    if config.language:
        return f"in {config.language}, the language of the cards"
    return "in the language the cards are written in"


def grouping_instructions(config: ChatConfig) -> str:
    about = f"The chat is about: {config.description}\n\n" if config.description else ""
    return f"""You find repeated questions among knowledge cards of one topic of a group \
chat. {about}Each line is one card: its number and the question it answers (for an \
experience report, marked "report", what the report is about). Cards are in date order; \
the same question may come again years later, worded differently.

Return groups of card numbers that ask the same question: they ask for the same \
information, so one good answer would serve them all, even when one of them asks a little \
more or is worded quite differently. A shared subject is not enough: two questions about \
the same part or the same procedure that ask different things are different questions, and \
so are the same question about a different model, year, version or situation.
- When unsure whether two cards ask the same thing, put them in one group: a second step \
checks every group against the full cards and keeps different questions apart.
- List only cards that have a repeat; leave every other card out.
- Each number goes into one group at most; a group holds two numbers or more.
- Return no groups when nothing repeats."""


def merge_instructions(config: ChatConfig) -> str:
    about = f"The chat is about: {config.description}\n\n" if config.description else ""
    return f"""You merge knowledge cards of a group chat that may ask the same question. \
{about}You get a few numbered cards, oldest first, each with its kind, dates, consensus, \
the counts of participants who confirmed and objected, its question and answer.

Decide which cards really ask the same question: an answer to one fully answers the \
other. Merge each such set of two cards or more into one card; leave out every card that \
asks something else (a shared subject is not enough). Return no merges, with a one-line \
reason, when no two cards ask the same question.

Rules for a merged card:
- Use only what the cards say. Never add your own knowledge.
- answer: keep what the answers agree on and record what they disagree on. When answers \
contradict each other, for example a later answer refutes an earlier one, set consensus \
to "disputed" and say in "dispute" what the disagreement is about and which view is \
newer. A merge holding a disputed card is disputed. "agreed": the answers agree; \
"single": one person said it and nobody reacted.
- Never write names or user_N labels: say how many participants said something.
- Write every text field (question, answer, conditions, dispute) {_language(config)}, \
even though these instructions are in English.
- question: the question in one sentence. answer: 1-5 sentences. conditions: when the \
answer applies (model, year, situation), or empty. The whole card must stay well under \
400 tokens.
- cards: the numbers of the cards merged into it.
- Never write dates, counts, message ids or links: our code adds them."""


def grouping_turn(cards: Sequence[Card]) -> str:
    lines = []
    for number, card in enumerate(cards, start=1):
        mark = "report: " if card.kind == "experience" else ""
        lines.append(f"[{number}] {mark}{' '.join(card.question.split())}")
    return "\n".join(lines)


def grouping_request(config: ChatConfig, cards: Sequence[Card]) -> Request:
    return Request(
        instructions=grouping_instructions(config),
        turns=(Turn("user", grouping_turn(cards)),),
        schema=GroupingAnswer.model_json_schema(),
        schema_name="groups",
        max_output_tokens=GROUPING_OUTPUT_TOKENS,
        context={"count": len(cards)},
    )


def merge_turn(cards: Sequence[Card]) -> str:
    blocks = []
    for number, card in enumerate(cards, start=1):
        period = card.date_from.isoformat()
        if card.date_to != card.date_from:
            period += f" — {card.date_to.isoformat()}"
        lines = [
            f"[{number}] ({card.kind}, {period}, {card.consensus}, "
            f"+{card.confirmations}/-{card.objections})",
            f"question: {card.question}",
            f"answer: {card.answer}",
        ]
        if card.conditions:
            lines.append(f"conditions: {card.conditions}")
        if card.dispute:
            lines.append(f"dispute: {card.dispute}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def merge_request(
    config: ChatConfig,
    cards: Sequence[Card],
    script: str | None,
    counter: TokenCounter | None = None,
) -> Request:
    """`cards`: one group in date order. Drafts over the size limit are asked again."""
    count = counter or chunk_counter()

    def measure(draft: MergeDraft) -> int:
        return count(card_block(merged_card(draft, cards), config, cards[0].topic, None, count))

    texts = " ".join(card.question + " " + card.answer for card in cards)
    return Request(
        instructions=merge_instructions(config),
        turns=(Turn("user", merge_turn(cards)),),
        schema=MergeAnswer.model_json_schema(),
        schema_name="merges",
        max_output_tokens=MERGE_OUTPUT_TOKENS,
        context={
            "count": len(cards),
            "disputed": [n for n, c in enumerate(cards, start=1) if c.consensus == "disputed"],
            "measure": measure,
            "script": script,
            # With a language set, only the chat's script passes, as in cards.
            "window_script": None if config.language else dominant_script(texts),
        },
    )


def request_hash(client: LLMClient, config: ChatConfig) -> str:
    """What shapes the results besides the cards: instructions, schemas, model, portion
    size, and the chat name and link template that the size check measures with.

    A stored topic result is current only while this matches.
    """
    keys = [
        client.full_key(replace(template, turns=()), client.key("", ""))
        for template in (grouping_request(config, []), merge_request(config, [], None))
    ]
    # The chat name and link template shape a merged card as published, which
    # its size check measured.
    fields: list[object] = [
        PROMPT_VERSION,
        config.dedup.portion_size,
        config.chat.name,
        config.chat.link_template,
        [[k.model, k.request_hash] for k in keys],
    ]
    if labels := config.labels.model_dump(exclude_defaults=True):
        fields.append(labels)
    payload = json.dumps(fields, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def cards_hash(cards: Iterable[Card]) -> str:
    """Of a topic's card set: a changed, added or removed card changes it."""
    texts = sorted((card.anchor_id, card.model_dump_json()) for card in cards)
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest()


def _key(client: LLMClient, cards: Sequence[Card], step: str) -> CacheKey:
    return client.key(cards_hash(cards), f"dedup-{step}-v{PROMPT_VERSION}")


# Grouping


def by_date(cards: Iterable[Card]) -> list[Card]:
    return sorted(cards, key=lambda c: (c.date_from, c.anchor_id))


def batches(cards: Sequence[Card], portion_size: int) -> list[list[Card]]:
    """What each grouping request of a topic holds: the whole topic, or pairs of portions.

    Every two cards of the topic are together in at least one batch.
    """
    ordered = by_date(cards)
    portions = [ordered[i : i + portion_size] for i in range(0, len(ordered), portion_size)]
    if len(portions) <= 2:  # noqa: PLR2004 - two portions fit one request
        return [ordered] if len(ordered) >= 2 else []  # noqa: PLR2004
    return [a + b for a, b in itertools.combinations(portions, 2)]


def answer_groups(answer: GroupingAnswer, cards: Sequence[Card]) -> list[frozenset[int]]:
    """The answer's groups as sets of anchor ids."""
    return [frozenset(cards[n - 1].anchor_id for n in group) for group in answer.groups]


@dataclass(frozen=True)
class Joined:
    sure: list[list[int]]  # final groups
    recheck: list[list[int]]  # to be grouped again on their own cards
    capped: int  # joined groups above RECHECK_CAP, split back into the answers' groups


def join_groups(found: Iterable[frozenset[int]]) -> Joined:
    """Groups of several answers joined where they share a card.

    A joined group is sure when one answer held it whole and it is at most
    RECHECK_SIZE cards; otherwise it is grouped again on its own cards, as
    one request. Above RECHECK_CAP cards that list would be too long to
    group well, so it falls back to the groups the answers returned.
    """
    answers = list(found)
    parent: dict[int, int] = {}

    def root(i: int) -> int:
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for group in answers:
        first, *rest = sorted(group)
        for other in rest:
            parent[root(other)] = root(first)
    joined: dict[int, set[int]] = {}
    for i in list(parent):
        joined.setdefault(root(i), set()).add(i)
    sure: list[list[int]] = []
    recheck: list[list[int]] = []
    capped = 0
    for members in sorted(sorted(m) for m in joined.values()):
        whole = any(set(members) <= group for group in answers)
        if whole and len(members) <= RECHECK_SIZE:
            sure.append(members)
        elif len(members) <= RECHECK_CAP:
            recheck.append(members)
        else:
            capped += 1
            sure += split_back(set(members), answers)
    return Joined(sure, recheck, capped)


def split_back(members: set[int], answers: list[frozenset[int]]) -> list[list[int]]:
    """The answers' own groups inside one joined group, largest first, each card once."""
    used: set[int] = set()
    groups = []
    inside = [group for group in answers if group <= members]
    for group in sorted(inside, key=lambda g: (-len(g), sorted(g))):
        rest = group - used
        if len(rest) >= 2:  # noqa: PLR2004 - a group is two cards or more
            groups.append(sorted(rest))
            used |= rest
    return sorted(groups)


@dataclass
class TopicGrouping:
    """One topic on its way through grouping."""

    topic: str
    cards: list[Card]
    batches: list[list[Card]]
    found: list[frozenset[int]] = field(default_factory=list)
    answered: int = 0  # batches with an answer
    failed: str = ""  # why a grouping request of the topic failed
    groups: list[list[int]] = field(default_factory=list)  # final
    largest_recheck: int = 0  # cards of the largest joined group grouped again
    capped: int = 0  # joined groups above RECHECK_CAP, split back
    # Joined groups whose recheck failed, with why: kept as original cards.
    unchecked: dict[tuple[int, ...], str] = field(default_factory=dict)

    @property
    def requests(self) -> int:
        return len(self.batches)


def group_topics(
    client: LLMClient,
    config: ChatConfig,
    topics: list[TopicGrouping],
    *,
    progress: Progress | None = None,
) -> int:
    """Group every topic: its batches, then a recheck of unsure joined groups.

    Fills `groups` (or `failed`, when a batch request fails) of each topic
    and returns the requests made. A failed recheck does not fail its topic:
    the joined group is listed in `groups` and `unchecked`, and its cards stay
    as they are. A budget stop or provider error propagates after the
    answers in flight are taken; topics left without all answers keep no
    groups.
    """
    jobs: list[tuple[Request, CacheKey]] = []
    owners: list[TopicGrouping] = []
    batch_cards: list[list[Card]] = []
    for topic in topics:
        for batch in topic.batches:
            jobs.append((grouping_request(config, batch), _key(client, batch, "group")))
            owners.append(topic)
            batch_cards.append(batch)
    for done, (index, answer) in enumerate(client.ask_all(jobs, GroupingAnswer), start=1):
        owner = owners[index]
        if isinstance(answer, LLMError):
            owner.failed = str(answer)
        else:
            owner.answered += 1
            owner.found.extend(answer_groups(answer, batch_cards[index]))
        if progress is not None:
            progress(done, len(jobs), client.summary.cost)
    rechecks: list[tuple[TopicGrouping, list[Card]]] = []
    for topic in topics:
        if topic.failed or topic.answered < topic.requests:
            continue
        joined = join_groups(topic.found)
        topic.groups, topic.capped = joined.sure, joined.capped
        by_anchor = {card.anchor_id: card for card in topic.cards}
        rechecks += [(topic, by_date(by_anchor[i] for i in m)) for m in joined.recheck]
        topic.largest_recheck = max(map(len, joined.recheck), default=0)
    jobs = [
        (grouping_request(config, cards), _key(client, cards, "group")) for _, cards in rechecks
    ]
    for index, answer in client.ask_all(jobs, GroupingAnswer):
        topic, cards = rechecks[index]
        if isinstance(answer, LLMError):
            members = sorted(card.anchor_id for card in cards)
            topic.groups.append(members)
            topic.unchecked[tuple(members)] = f"recheck failed: {answer}"
        else:
            topic.groups += [sorted(g) for g in answer_groups(answer, cards)]
    for topic in topics:
        topic.groups.sort()
    return len(owners) + len(rechecks)


# Merging


def merged_card(draft: MergeDraft, group: Sequence[Card]) -> Card:
    """The card of one merge: texts from the model, everything else from the cards."""
    members = sorted((group[n - 1] for n in set(draft.cards)), key=lambda c: c.anchor_id)
    links = {
        i: link for c in members for i, link in zip(c.message_ids, c.source_links, strict=False)
    }
    ids = sorted({i for card in members for i in card.message_ids})
    suggested = next((c.suggested_topic for c in members if c.suggested_topic), "")
    return Card(
        chat_id=members[0].chat_id,
        anchor_id=members[0].anchor_id,
        kind="qa" if any(c.kind == "qa" for c in members) else "experience",
        question=draft.question.strip(),
        answer=draft.answer.strip(),
        conditions=draft.conditions.strip(),
        consensus=draft.consensus,
        dispute=draft.dispute.strip() if draft.consensus == "disputed" else "",
        confirmations=sum(c.confirmations for c in members),
        objections=sum(c.objections for c in members),
        date_from=min(c.date_from for c in members),
        date_to=max(c.date_to for c in members),
        message_ids=ids,
        source_links=[links[i] for i in ids if i in links] or [members[0].source_links[0]],
        topic=members[0].topic,
        suggested_topic=suggested if members[0].topic == OTHER_TOPIC else "",
        merged_from=[c.anchor_id for c in members],
    )


# Publishing


@dataclass
class Applied:
    """The cards to publish once current merges replace the cards they came from."""

    cards: list[Card]
    ran: bool  # dedup results exist for this chat
    stale: list[str] = field(default_factory=list)  # topics without a current, complete result
    reset: list[str] = field(default_factory=list)  # topics whose merges were undone
    kept_apart: int = 0  # merged cards left out for `keep_apart`; their cards stand alone
    merged: int = 0  # merged cards published
    replaced: int = 0  # original cards they stand for
    failed: int = 0  # groups whose merge failed: their cards are published as they are


def topic_cards(cards: Iterable[Card]) -> dict[str, list[Card]]:
    by_topic: dict[str, list[Card]] = {}
    for card in cards:
        by_topic.setdefault(card.topic, []).append(card)
    return by_topic


def dedup_inputs(cards: Iterable[Card]) -> tuple[list[Card], list[Card]]:
    """Separate shared anchors, which the persisted dedup groups cannot address."""
    found = list(cards)
    counts = Counter(card.anchor_id for card in found)
    eligible: list[Card] = []
    shared: list[Card] = []
    for card in found:
        (eligible if counts[card.anchor_id] == 1 else shared).append(card)
    return eligible, shared


def is_current(stored: DedupTopic | None, cards: Sequence[Card], fingerprint: str) -> bool:
    """Grouped from exactly these cards with the current requests."""
    return (
        stored is not None
        and stored.request_hash == fingerprint
        and stored.cards_hash == cards_hash(cards)
    )


def apply_dedup(
    cards: Iterable[Card],
    stored: Mapping[str, DedupTopic],
    fingerprint: str,
    keep_apart: Callable[[Card], bool] | None = None,
) -> Applied:
    """Merged cards in place of their originals, in every topic whose result is current.

    Topics without a current, complete result keep their cards as they are
    and are listed in `stale`; with no stored result at all nothing is stale.
    A topic reset by `dedup --reset --topic` keeps its cards and is not
    stale. A merged card for which `keep_apart` holds (one that would be
    left out of the documents) is dropped and its cards stand alone, so the
    content of the others is not lost with it.
    """
    eligible, shared = dedup_inputs(cards)
    by_topic = topic_cards(eligible)
    # Marks of reset topics alone are no dedup result.
    ran = any(result.request_hash is not None for result in stored.values())
    applied = Applied(cards=shared, ran=ran)
    for topic in sorted(by_topic):
        found = by_topic[topic]
        result = stored.get(topic)
        if result is not None and result.request_hash is None:
            applied.reset.append(topic)
            applied.cards.extend(found)
            continue
        if result is None or not is_current(result, found, fingerprint) or not result.complete:
            if ran:
                applied.stale.append(topic)
            applied.cards.extend(found)
            continue
        merged = [card for group in result.groups for card, _ in group.cards]
        if keep_apart is not None:
            kept = [card for card in merged if not keep_apart(card)]
            applied.kept_apart += len(merged) - len(kept)
            merged = kept
        replaced = {i for card in merged for i in card.merged_from}
        applied.cards.extend(card for card in found if card.anchor_id not in replaced)
        applied.cards.extend(merged)
        applied.merged += len(merged)
        applied.replaced += len(replaced)
        applied.failed += sum(group.status in FAILING for group in result.groups)
    return applied


# Groups whose cards stay as they are until the next run tries them again.
FAILING = frozenset({"failed", "unchecked"})


@dataclass
class Verdicts:
    """What the merge step made of the groups the grouping step proposed."""

    groups: int = 0  # groups with a merge answer
    whole: int = 0  # merged into one card, every card of the group in it
    split: int = 0  # merged, but not whole: several cards, or some cards left out
    kept: int = 0  # nothing merged
    waiting: int = 0  # no answer yet, or failing
    grouped_cards: int = 0  # cards of the groups with an answer
    left_apart: int = 0  # of those: cards no merged card took
    merged_cards: int = 0
    merged_pairs: frozenset[frozenset[int]] = frozenset()  # pairs of cards in one merged card

    def add(self, members: Sequence[int], merged: Sequence[Card] | None) -> None:
        """One group's verdict; `merged` None: no answer (pending or failing)."""
        if merged is None:
            self.waiting += 1
            return
        self.groups += 1
        self.grouped_cards += len(members)
        taken = {i for card in merged for i in card.merged_from}
        self.left_apart += len(set(members) - taken)
        self.merged_cards += len(merged)
        if not merged:
            self.kept += 1
        elif len(merged) == 1 and taken == set(members):
            self.whole += 1
        else:
            self.split += 1
        self.merged_pairs = self.merged_pairs | {
            frozenset(pair)
            for card in merged
            for pair in itertools.combinations(card.merged_from, 2)
        }


def verdicts_of(groups: Iterable[DedupGroup]) -> Verdicts:
    verdicts = Verdicts()
    for group in groups:
        answered = group.status in {"merged", "kept"}
        verdicts.add(group.member_ids, [c for c, _ in group.cards] if answered else None)
    return verdicts


# The stage


@dataclass(frozen=True)
class TopicCounts:
    """Numbers for one topic, for the report: no text."""

    topic: str
    before: int  # cards
    groups: int
    merged: int  # merged cards
    replaced: int  # cards merged into them
    failed: int  # groups whose merge failed

    @property
    def after(self) -> int:
        return self.before - self.replaced + self.merged


@dataclass
class DedupRun:
    topics: int  # topics with cards
    reused: int = 0  # topics whose grouping was still current
    grouped: int = 0  # topics grouped in this run
    grouping_requests: int = 0
    failed_topics: list[str] = field(default_factory=list)  # grouping failed: kept as they are
    merges_sent: int = 0  # groups sent to the merge step in this run
    merged_groups: int = 0  # of those: merged into one card or more
    kept_groups: int = 0  # of those: the model merged nothing
    failed_groups: int = 0  # of those: no valid answer
    counts: list[TopicCounts] = field(default_factory=list)  # current topics, after the run
    largest_recheck: int = 0  # cards of the largest joined group grouped again in one request
    capped: int = 0  # joined groups above RECHECK_CAP, split back into the answers' groups
    unchecked: int = 0  # joined groups whose recheck failed in this run
    rechecked: int = 0  # groups whose recheck failed before and was tried again
    # Groups of current topics left failing after the run (merge or recheck):
    # their cards are published as they are, the next run tries them again.
    still_failing: int = 0
    estimated_cost: float | None = None  # dry run: requests known now
    projected_cost: float | None = None  # dry run: merges of topics not grouped yet
    stopped: str = ""
    samples: list[tuple[str, DedupGroup, list[Card]]] = field(default_factory=list)
    verdicts: Verdicts = field(default_factory=Verdicts)  # current topics in scope
    sample_verdicts: Verdicts | None = None  # the sampled groups


def run_dedup(  # noqa: PLR0913 - one stage run with its options
    store: Store,
    client: LLMClient,
    config: ChatConfig,
    cards: Sequence[Card],
    *,
    sample: int | None = None,
    seed: int = 0,
    dry_run: bool = False,
    topic: str | None = None,
    progress: Callable[[str], Progress] | None = None,
) -> DedupRun:
    """Group every topic whose result is not current, then merge every group not merged yet.

    `cards`: the current cards of the chat. Shared anchors stay unmerged. Results of
    topics that no longer have cards are forgotten after a full run. With
    `sample`, every topic is grouped but only a seeded `sample` of the
    groups is merged, and those groups go into `samples`. With `topic`, only
    that topic is grouped and merged; the others are left as they are. Every
    answer is stored as it arrives, so an interrupted run continues where it
    stopped.
    """
    fingerprint = request_hash(client, config)
    upstream = store.load_stage_input("cards")
    eligible, _ = dedup_inputs(cards)
    by_topic = _scope(eligible, topic)
    stored = store.load_dedup()
    run = DedupRun(topics=len(by_topic))
    pending: list[TopicGrouping] = []
    for name in sorted(by_topic):
        if is_current(stored.get(name), by_topic[name], fingerprint):
            run.reused += 1
        else:
            batches_ = batches(by_topic[name], config.dedup.portion_size)
            pending.append(TopicGrouping(name, by_topic[name], batches_))
    if dry_run:
        return _estimate(client, config, run, pending, stored, by_topic, fingerprint)
    try:
        # Rechecks that failed in an earlier run, in topics grouped then.
        run.rechecked = _recheck_again(store, client, config, by_topic, fingerprint)
        run.grouping_requests = run.rechecked + group_topics(
            client, config, pending, progress=progress("dedup: grouping") if progress else None
        )
    except (BudgetExceeded, ProviderError) as exc:
        run.stopped = str(exc)
    run.largest_recheck = max((g.largest_recheck for g in pending), default=0)
    for grouping in pending:
        if grouping.failed:
            run.failed_topics.append(grouping.topic)
        elif grouping.answered == grouping.requests and not run.stopped:
            _store_grouping(store, grouping, fingerprint)
            run.grouped += 1
            run.capped += grouping.capped
            run.unchecked += len(grouping.unchecked)
    if not run.stopped:
        _merge(store, client, config, run, by_topic, fingerprint, sample, seed, progress)
    if sample is None and topic is None and not run.stopped:
        store.delete_dedup([t for t in store.load_dedup() if t not in by_topic])
    _sum_up(run, store.load_dedup(), by_topic, fingerprint, sampled=sample is not None)
    if (
        upstream is not None
        and sample is None
        and topic is None
        and not (run.stopped or run.failed_topics or run.failed_groups)
    ):
        inputs = stage_fingerprint(upstream, fingerprint, cards_hash(cards))
        store.save_stage_input("dedup", inputs)
    return run


def _scope(cards: Sequence[Card], topic: str | None) -> dict[str, list[Card]]:
    """The cards by topic, or only those of `topic`."""
    by_topic = topic_cards(cards)
    if topic is None:
        return by_topic
    if topic not in by_topic:
        raise SarafanError(f"no current cards in topic {topic!r}")
    return {topic: by_topic[topic]}


def _sum_up(
    run: DedupRun,
    final: Mapping[str, DedupTopic],
    by_topic: Mapping[str, list[Card]],
    fingerprint: str,
    *,
    sampled: bool,
) -> None:
    run.counts = topic_counts(final, by_topic, fingerprint)
    run.still_failing = sum(c.failed for c in run.counts)
    run.verdicts = verdicts_of(
        group
        for name, result in final.items()
        if name in by_topic and is_current(result, by_topic[name], fingerprint)
        for group in result.groups
    )
    if sampled:
        run.sample_verdicts = verdicts_of(group for _, group, _ in run.samples)


def _unchecked(
    stored: Mapping[str, DedupTopic], by_topic: Mapping[str, list[Card]], fingerprint: str
) -> list[tuple[str, DedupGroup, list[Card]]]:
    """Groups whose recheck failed, in current topics, with their cards in date order."""
    return [
        (topic, group, by_date(c for c in by_topic[topic] if c.anchor_id in group.member_ids))
        for topic, result in stored.items()
        if topic in by_topic and is_current(result, by_topic[topic], fingerprint)
        for group in result.groups
        if group.status == "unchecked"
    ]


def _recheck_again(
    store: Store,
    client: LLMClient,
    config: ChatConfig,
    by_topic: Mapping[str, list[Card]],
    fingerprint: str,
) -> int:
    """Group again the joined groups whose recheck failed; returns the requests made.

    A group that gets an answer is replaced by the groups found in it, which
    the merge step then takes; one that fails again keeps its cards and the
    new reason.
    """
    todo = _unchecked(store.load_dedup(), by_topic, fingerprint)
    jobs = [(grouping_request(config, cards), _key(client, cards, "group")) for *_, cards in todo]
    for index, answer in client.ask_all(jobs, GroupingAnswer):
        topic, group, cards = todo[index]
        if isinstance(answer, LLMError):
            store.save_dedup_merge(
                topic, group.group_no, status="unchecked", reason=f"recheck failed: {answer}"
            )
        else:
            found = [sorted(g) for g in answer_groups(answer, cards)]
            store.replace_dedup_group(topic, group.group_no, sorted(found))
    return len(jobs)


def _store_grouping(store: Store, grouping: TopicGrouping, fingerprint: str) -> None:
    """A topic's groups; one whose recheck failed is kept as it is, with the reason."""
    with store.transaction():
        store.save_dedup_topic(
            grouping.topic,
            cards_hash=cards_hash(grouping.cards),
            request_hash=fingerprint,
            groups=grouping.groups,
        )
        for group_no, members in enumerate(grouping.groups):
            reason = grouping.unchecked.get(tuple(members))
            if reason is not None:
                store.save_dedup_merge(grouping.topic, group_no, status="unchecked", reason=reason)


def _merge(  # noqa: PLR0913, PLR0917 - the merge step of one run
    store: Store,
    client: LLMClient,
    config: ChatConfig,
    run: DedupRun,
    by_topic: dict[str, list[Card]],
    fingerprint: str,
    sample: int | None,
    seed: int,
    progress: Callable[[str], Progress] | None,
) -> None:
    script = chat_script(store.load_messages())
    current = {
        topic: result
        for topic, result in store.load_dedup().items()
        if topic in by_topic and is_current(result, by_topic[topic], fingerprint)
    }
    chosen = [(topic, group) for topic, result in current.items() for group in result.groups]
    if sample is not None:
        chosen = random.Random(seed).sample(chosen, min(sample, len(chosen)))
        chosen.sort(key=lambda item: (item[0], item[1].group_no))
    to_send = [(t, g) for t, g in chosen if g.status in {"pending", "failed"}]
    cards_of = {
        (topic, group.group_no): by_date(
            c for c in by_topic[topic] if c.anchor_id in group.member_ids
        )
        for topic, group in chosen
    }
    jobs = [
        (
            merge_request(config, cards_of[t, g.group_no], script),
            _key(client, cards_of[t, g.group_no], "merge"),
        )
        for t, g in to_send
    ]
    line = progress("dedup: merging") if progress else None
    try:
        for index, answer in client.ask_all(jobs, MergeAnswer):
            topic, group = to_send[index]
            run.merges_sent += 1
            _store_merge(store, run, config, topic, group, cards_of[topic, group.group_no], answer)
            if line is not None:
                line(run.merges_sent, len(jobs), client.summary.cost)
    except (BudgetExceeded, ProviderError) as exc:
        run.stopped = str(exc)
    if sample is not None:
        groups = {(t, g.group_no): g for t, r in store.load_dedup().items() for g in r.groups}
        run.samples = [
            (t, groups[t, g.group_no], cards_of[t, g.group_no])
            for t, g in chosen
            if (t, g.group_no) in groups
        ]


def _store_merge(  # noqa: PLR0913, PLR0917 - one group's answer with what it was read from
    store: Store,
    run: DedupRun,
    config: ChatConfig,
    topic: str,
    group: DedupGroup,
    cards: list[Card],
    answer: MergeAnswer | LLMError,
) -> None:
    if isinstance(answer, LLMError):
        run.failed_groups += 1
        store.save_dedup_merge(topic, group.group_no, status="failed", reason=str(answer))
        return
    count = chunk_counter()
    merged = [merged_card(draft, cards) for draft in answer.merges]
    sized = [(card, count(card_block(card, config, topic, None, count))) for card in merged]
    status: DedupStatus = "merged" if merged else "kept"
    if merged:
        run.merged_groups += 1
    else:
        run.kept_groups += 1
    reason = answer.reason.strip() if not merged else ""
    store.save_dedup_merge(topic, group.group_no, status=status, reason=reason, cards=sized)


def reset_topics(store: Store, topics: list[str] | None) -> int:
    """Undo the merges of these topics (all when None); returns how many had results.

    With no topics named every result goes and publishing uses the cards as
    they are. Named topics keep a mark, so publishing uses their cards as
    they are without taking them for stale while other topics stay merged.
    """
    if topics is None:
        return store.delete_dedup()
    with store.transaction():
        had = [t for t in topics if t in store.load_dedup()]
        forgotten = store.delete_dedup(had)
        for topic in had:  # a topic without results (or a typo) gets no mark
            store.save_dedup_topic(
                topic,
                cards_hash=None,
                request_hash=None,
                groups=[],
            )
    return forgotten


def topic_counts(
    stored: Mapping[str, DedupTopic], by_topic: Mapping[str, list[Card]], fingerprint: str
) -> list[TopicCounts]:
    """Per topic with a current result: cards before and after, groups and merges."""
    counts = []
    for topic in sorted(by_topic):
        result = stored.get(topic)
        if result is None or not is_current(result, by_topic[topic], fingerprint):
            continue
        merged = [card for group in result.groups for card, _ in group.cards]
        counts.append(
            TopicCounts(
                topic=topic,
                before=len(by_topic[topic]),
                groups=len(result.groups),
                merged=len(merged),
                replaced=len({i for card in merged for i in card.merged_from}),
                failed=sum(group.status in FAILING for group in result.groups),
            )
        )
    return counts


def _estimate(  # noqa: PLR0913, PLR0917 - a dry run of the stage
    client: LLMClient,
    config: ChatConfig,
    run: DedupRun,
    pending: list[TopicGrouping],
    stored: Mapping[str, DedupTopic],
    by_topic: Mapping[str, list[Card]],
    fingerprint: str,
) -> DedupRun:
    """Grouping and known merges priced exactly; merges of ungrouped topics projected."""
    jobs = [
        (grouping_request(config, batch), _key(client, batch, "group"))
        for topic in pending
        for batch in topic.batches
    ]
    jobs += [
        (grouping_request(config, cards), _key(client, cards, "group"))
        for *_, cards in _unchecked(stored, by_topic, fingerprint)
    ]
    for topic, result in stored.items():
        if topic in by_topic and is_current(result, by_topic[topic], fingerprint):
            for group in result.groups:
                if group.status in {"pending", "failed"}:
                    cards = by_date(c for c in by_topic[topic] if c.anchor_id in group.member_ids)
                    jobs.append((merge_request(config, cards, None), _key(client, cards, "merge")))
    run.estimated_cost = client.estimate_all(jobs)
    assumed = [
        (merge_request(config, cards, None), _key(client, cards, "merge"))
        for topic in pending
        for cards in assumed_groups(topic.cards)
    ]
    run.projected_cost = client.estimate_all(assumed) if assumed else 0.0
    return run


def assumed_groups(cards: Sequence[Card]) -> list[list[Card]]:
    """Groups of two and three consecutive cards covering ASSUMED_REPEAT_SHARE of them."""
    ordered = by_date(cards)
    target = round(len(ordered) * ASSUMED_REPEAT_SHARE)
    groups: list[list[Card]] = []
    at = 0
    for size in itertools.cycle((2, 3)):
        if at + size > target:
            break
        groups.append(ordered[at : at + size])
        at += size
    return groups


# Reports


@dataclass(frozen=True)
class Comparison:
    """Grouping of one topic at two portion sizes: counts only."""

    sizes: tuple[int, int]
    requests: tuple[int, int]  # grouping requests, rechecks included; one merge per group
    groups: tuple[int, int]
    grouped_cards: tuple[int, int]
    pairs: tuple[int, int]  # pairs of cards put in one group
    only: tuple[int, int]  # pairs one size found and the other did not
    largest_recheck: tuple[int, int]  # cards of the largest joined group grouped again
    capped: tuple[int, int]  # joined groups above RECHECK_CAP, split back
    verdicts: tuple[Verdicts, Verdicts]  # of the merge step on each size's groups
    shared_merged_pairs: int  # pairs of cards both sizes ended up merging


def compare_portions(  # noqa: PLR0913 - the topic, the sizes and how to run them
    client: LLMClient,
    config: ChatConfig,
    cards: Sequence[Card],
    sizes: tuple[int, int],
    *,
    script: str | None = None,
    progress: Callable[[str], Progress] | None = None,
) -> Comparison:
    """Group one topic's cards at two portion sizes and merge each size's groups.

    Nothing is stored but the answers. `script`: the chat's, for the
    language check of the merge answers.
    """
    cards, _ = dedup_inputs(cards)
    results = []
    capped: list[int] = []
    verdicts: list[Verdicts] = []
    by_anchor = {card.anchor_id: card for card in cards}
    for size in sizes:
        grouping = TopicGrouping("", list(cards), batches(cards, size))
        requests = group_topics(
            client, config, [grouping], progress=progress(f"dedup: {size}") if progress else None
        )
        if grouping.failed:
            raise LLMError(f"grouping at portion size {size} failed: {grouping.failed}")
        if grouping.unchecked:
            raise LLMError(f"a recheck at portion size {size} failed")
        pairs = {
            frozenset(pair)
            for group in grouping.groups
            for pair in itertools.combinations(group, 2)
        }
        groups = [by_date(by_anchor[i] for i in members) for members in grouping.groups]
        jobs = [(merge_request(config, g, script), _key(client, g, "merge")) for g in groups]
        found = Verdicts()
        line = progress(f"dedup: {size}, merging") if progress else None
        for done, (index, answer) in enumerate(client.ask_all(jobs, MergeAnswer), start=1):
            members = [card.anchor_id for card in groups[index]]
            if isinstance(answer, LLMError):
                found.add(members, None)
            else:
                found.add(members, [merged_card(d, groups[index]) for d in answer.merges])
            if line is not None:
                line(done, len(jobs), client.summary.cost)
        verdicts.append(found)
        results.append((requests, grouping.groups, pairs, grouping.largest_recheck))
        capped.append(grouping.capped)
    (r1, g1, p1, l1), (r2, g2, p2, l2) = results
    return Comparison(
        sizes=sizes,
        requests=(r1, r2),
        groups=(len(g1), len(g2)),
        grouped_cards=(sum(map(len, g1)), sum(map(len, g2))),
        pairs=(len(p1), len(p2)),
        only=(len(p1 - p2), len(p2 - p1)),
        largest_recheck=(l1, l2),
        capped=(capped[0], capped[1]),
        verdicts=(verdicts[0], verdicts[1]),
        shared_merged_pairs=len(verdicts[0].merged_pairs & verdicts[1].merged_pairs),
    )


def write_sample(path: Path, run: DedupRun) -> None:
    """Groups and their merged cards for the owner; real chat text, local only."""
    blocks = []
    for topic, group, cards in run.samples:
        lines = [f"=== {topic}, group {group.group_no}: {group.status}"]
        lines += [f"- {card.date_from.isoformat()} {card_text(card)}" for card in cards]
        lines.append("--- merged")
        if group.reason:
            lines.append(f"({group.reason})")
        for card, tokens in group.cards:
            sources = ", ".join(str(i) for i in card.merged_from)
            lines.append(f"* [{tokens} tokens, from {sources}] {card_text(card)}")
        if group.status in {"merged", "kept"}:
            taken = {i for card, _ in group.cards for i in card.merged_from}
            apart = [str(card.anchor_id) for card in cards if card.anchor_id not in taken]
            lines.append(f"left apart: {', '.join(apart) or 'none'}")
        blocks.append("\n".join(lines))
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
