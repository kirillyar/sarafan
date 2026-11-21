"""`sarafan cards`: extract opinion cards from windows.

The model reads one unit and returns every card it finds, or an empty list
with a short reason. It never writes dates, ids or links: it names the
numbers of the messages it relies on, and this module fills the rest from
them. Cards are anchored at their question message (or the first message of
an experience report); repeated cards from overlapping windows are merged
deterministically, and every candidate stays stored.
"""

import hashlib
import itertools
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, ValidationInfo, model_validator
from pydantic_core import PydanticCustomError

from sarafan.config import ChatConfig, TopicSpec
from sarafan.llm.client import BudgetExceeded, LLMClient, Progress
from sarafan.llm.providers import ProviderError
from sarafan.llm.types import LLMError, Request, Turn
from sarafan.models import OTHER_TOPIC, Card, StoredMessage
from sarafan.stages import cards_input
from sarafan.storage import CardCandidate, Store, UnitResult
from sarafan.text import (
    TEXT_FIELDS,
    chat_script,
    check_json_tail,
    check_language,
    check_names,
    dominant_script,
    foreign_script,
)
from sarafan.tokens import CARD_TOKEN_LIMIT, chunk_counter
from sarafan.units import ReadUnit, load_units

# A new version never reuses answers or results of an old one.
# v2: no English phrasing examples (answers drifted into English), one card
# per piece of content (no qa and experience pair for the same report).
PROMPT_VERSION = 2
PROMPT_KEY = f"cards-v{PROMPT_VERSION}"
OUTPUT_TOKENS = 8000
SAMPLE_FILE_NAME = "cards_sample.txt"

# Two cards of one unit relying on this share of the same messages are
# reported as a likely duplicate.
OVERLAP_SHARE = 0.5


# What the model returns. Numeric bounds and text rules are checked here
# rather than in the JSON schema, which structured outputs keep simple.


class CardDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["qa", "experience"]
    anchor: int
    question: str
    answer: str
    conditions: str
    consensus: Literal["agreed", "disputed", "single"]
    dispute: str
    confirmations: int
    objections: int
    topic: str
    suggested_topic: str
    messages: list[int]

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> Self:
        """Text rules; the error types are logged as the kinds of invalid answers.

        The language check needs the chat's script (and the unit's) in the
        validation context and is skipped without it (e.g. when a cached
        answer is read back). A field mostly in either script passes.
        """
        texts = {name: getattr(self, name) for name in TEXT_FIELDS}
        check_names(texts)
        check_json_tail(texts, info.context)
        if not self.question.strip() or not self.answer.strip():
            raise PydanticCustomError("card_empty", "question and answer must not be empty")
        if (self.consensus == "disputed") != bool(self.dispute.strip()):
            raise PydanticCustomError(
                "card_dispute", "dispute must say what is disputed, and only when disputed"
            )
        if self.confirmations < 0 or self.objections < 0:
            raise PydanticCustomError(
                "card_counts", "confirmations and objections cannot be negative"
            )
        check_language(texts, info.context)
        return self


class UnitAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cards: list[CardDraft]
    reason: str  # why there are no cards; empty when there are


# Rendering


@dataclass(frozen=True)
class RenderedUnit:
    text: str
    numbers: dict[int, int]  # message number in the prompt -> message id
    window_numbers: frozenset[int]  # numbers of unit messages (not context)
    script: str | None  # dominant script of the whole chat: the language cards are in
    window_script: str | None  # of the unit's own message texts; cards may be in it too


def render_unit(
    unit: ReadUnit, messages: dict[int, StoredMessage], script: str | None
) -> RenderedUnit:
    """Messages and context in id order, numbered from 1, with reply arrows.

    `script` is the chat's (`chat_script`), not the unit's: a window full of
    Latin model names and codes is still a window of a Cyrillic chat. Cards
    in the unit's own script pass the language check too, for chats in two
    languages.
    """
    ids = sorted({*unit.message_ids, *unit.context_ids})
    number_of = {message_id: n for n, message_id in enumerate(ids, start=1)}
    lines = []
    for message_id in ids:
        message = messages[message_id]
        marks = [message.date.strftime("%Y-%m-%d"), message.author]
        if message_id in unit.context_ids:
            marks.insert(0, "context")
        target = message.reply_to_message_id
        if target is not None:
            marks.append(
                f"reply to [{number_of[target]}]" if target in number_of else "reply to earlier"
            )
        lines.append(f"[{number_of[message_id]}] ({', '.join(marks)}) {message.text}")
    return RenderedUnit(
        text="\n".join(lines),
        numbers={n: message_id for message_id, n in number_of.items()},
        window_numbers=frozenset(number_of[i] for i in unit.message_ids),
        script=script,
        window_script=unit_script(unit, messages),
    )


def unit_script(unit: ReadUnit, messages: dict[int, StoredMessage]) -> str | None:
    """The dominant script of the unit's message texts (context included)."""
    ids = sorted({*unit.message_ids, *unit.context_ids})
    return dominant_script(" ".join(messages[i].text for i in ids))


def instructions(config: ChatConfig) -> str:
    """The shared, cached part of every card request."""
    topics = "\n".join(_topic_line(t) for t in config.topics) or "(no topics configured)"
    about = f"The chat is about: {config.description}\n\n" if config.description else ""
    language = (
        f"in {config.language}, the language of the chat, even though these instructions \
are in English: every card is in {config.language}, the answer included."
        if config.language
        else "in the language the chat messages are written in, even though these \
instructions are in English: Russian messages give Russian cards, the answer included."
    )
    return f"""You extract knowledge cards from a group chat. {about}You get a numbered \
excerpt of consecutive messages. Messages marked "context" are earlier or later \
messages of the same reply threads, shown so you can follow them.

Return every card the excerpt holds, or no cards and a one-line reason.
A card is either:
- "qa": a question asked in the chat together with a substantive answer, or
- "experience": a standalone report of what someone did or found.
Greetings, thanks, jokes, arguments without facts and unanswered questions give no card.
Each piece of content gives exactly one card. Never return the same content twice, \
for example as both an experience and a qa card: when a report gets a follow-up \
question that the reporter answers, return one qa card for it.

Rules:
- Use only what is said in the excerpt. Never add your own knowledge.
- Record disagreement, do not smooth it over: if participants disagree, set consensus \
to "disputed" and say in "dispute" what the disagreement is about. "agreed" means \
others confirmed the answer; "single" means one person said it and nobody reacted.
- Never write names or user_N labels: say how many participants said or confirmed \
something, without naming them.
- Write every text field (question, answer, conditions, dispute) {language} Never \
translate and never switch to English in the middle of a card.
- question: the question in one sentence (for an experience report, what it is about).
- answer: 1-5 sentences. conditions: when the answer applies (model, year, situation), \
or empty. The whole card must stay well under 400 tokens.
- confirmations / objections: how many participants agreed / disagreed with the answer.
- anchor: the number of the message with the question, or the first message of an \
experience report. It must be a message that is not marked "context"; a card whose \
question lies only in the context belongs to another excerpt, so skip it.
- messages: the numbers of all messages the card relies on, the anchor included.
- topic: exactly one title from the topic list below, or "{OTHER_TOPIC}" with a short \
new topic title in suggested_topic (empty otherwise).
- Never write dates, message ids or links: the numbers are enough.

Topics:
{topics}"""


def _topic_line(topic: TopicSpec) -> str:
    return f"- {topic.title}: {topic.description}" if topic.description else f"- {topic.title}"


def unit_turn(rendered: RenderedUnit) -> str:
    """What the model is told about one unit: its messages and the language hint."""
    body = rendered.text
    script = rendered.script
    if script and script != "LATIN":
        # Models drift into English when the instructions are in English.
        body += (
            f"\n\n(These messages are written mostly in {script.title()} script: write "
            "every card field in their language, not in English.)"
        )
    return body


def card_request(config: ChatConfig, rendered: RenderedUnit) -> Request:
    return Request(
        instructions=instructions(config),
        turns=(Turn("user", unit_turn(rendered)),),
        schema=UnitAnswer.model_json_schema(),
        schema_name="cards",
        max_output_tokens=OUTPUT_TOKENS,
        # With a language set, the owner said what cards are written in: only
        # the chat's script passes. Without it, the window's own passes too.
        context={
            "script": rendered.script,
            "window_script": None if config.language else rendered.window_script,
        },
    )


def request_hash(client: LLMClient, config: ChatConfig) -> str:
    """What shapes a unit's answer besides the unit itself.

    Instructions (with the topic list and chat description), schema, model
    and provider options: a stored result is reused only while this matches.
    """
    template = replace(
        card_request(config, RenderedUnit("", {}, frozenset(), None, None)), turns=()
    )
    key = client.full_key(template, client.key("", ""))
    return hashlib.sha256(f"{key.model}\n{key.request_hash}".encode()).hexdigest()


def unit_request_hash(fingerprint: str, rendered: RenderedUnit) -> str:
    """The request one unit is sent as: `request_hash` plus the unit's turn.

    A stored result is reused only while this matches, so a change in how
    units are rendered or hinted sends them again.
    """
    return hashlib.sha256(f"{fingerprint}\n{unit_turn(rendered)}".encode()).hexdigest()


# From drafts to cards


@dataclass
class Rejections:
    """Drafts dropped while turning them into cards."""

    context_anchor: int = 0  # anchored at a context message
    bad_anchor: int = 0  # anchor number not in the excerpt


def to_cards(
    answer: UnitAnswer,
    rendered: RenderedUnit,
    messages: dict[int, StoredMessage],
    config: ChatConfig,
    rejections: Rejections,
) -> list[Card]:
    titles = {t.title.casefold(): t.title for t in config.topics}
    cards = []
    for draft in answer.cards:
        if draft.anchor not in rendered.numbers:
            rejections.bad_anchor += 1
            continue
        if draft.anchor not in rendered.window_numbers:
            rejections.context_anchor += 1
            continue
        relied = sorted(
            {rendered.numbers[n] for n in [*draft.messages, draft.anchor] if n in rendered.numbers}
        )
        topic = titles.get(draft.topic.strip().casefold())
        suggested = ""
        if topic is None:
            topic = OTHER_TOPIC
            given = draft.topic.strip()
            suggested = draft.suggested_topic.strip() or (
                given if given.casefold() != OTHER_TOPIC else ""
            )
        dates = [messages[i].date.date() for i in relied]
        cards.append(
            Card(
                chat_id=config.chat.id,
                anchor_id=rendered.numbers[draft.anchor],
                kind=draft.kind,
                question=draft.question.strip(),
                answer=draft.answer.strip(),
                conditions=draft.conditions.strip(),
                consensus=draft.consensus,
                dispute=draft.dispute.strip() if draft.consensus == "disputed" else "",
                confirmations=draft.confirmations,
                objections=draft.objections,
                date_from=min(dates),
                date_to=max(dates),
                message_ids=relied,
                source_links=[config.chat.message_link(i) for i in relied],
                topic=topic,
                suggested_topic=suggested,
            )
        )
    return cards


def card_tokens(card: Card) -> int:
    """Tokens of the card's text as published, by `chunk_counter`: exact or an upper bound.

    Before documents exist only the card is known, so labels and links are
    approximated; `documents` counts the real blocks.
    """
    parts = [card.question, card.answer, card.conditions, card.dispute, *card.source_links]
    return chunk_counter()(" ".join(parts)) + 40  # headings and labels


# Merging candidates from overlapping units


@dataclass(frozen=True)
class OverlapCounts:
    multiple_anchors: int
    duplicates_dropped: int


def overlap_counts(cards: list[Card], candidate_count: int) -> OverlapCounts:
    anchors = Counter(card.anchor_id for card in cards)
    return OverlapCounts(sum(count > 1 for count in anchors.values()), candidate_count - len(cards))


def merge_candidates(
    candidates: Iterable[CardCandidate], unit_order: dict[str, tuple[int, int]]
) -> list[CardCandidate]:
    return [group[0] for group in candidate_groups(candidates, unit_order)]


def candidate_groups(
    candidates: Iterable[CardCandidate], unit_order: dict[str, tuple[int, int]]
) -> list[list[CardCandidate]]:
    """Group duplicates across units and put the winner first in each slot.

    The earliest unit with the most cards at an anchor defines its slots.
    Slot order follows each defining card's first evidence ID after the
    anchor that no other defining card cites, with normalized question,
    evidence IDs and position as fallbacks. This order comes from the
    defining unit, so later answers can change winners without changing IDs.
    """
    by_anchor: dict[int, dict[str, list[CardCandidate]]] = {}
    for candidate in candidates:
        if candidate.unit_id in unit_order:
            units = by_anchor.setdefault(candidate.card.anchor_id, {})
            units.setdefault(candidate.unit_id, []).append(candidate)
    merged: list[list[CardCandidate]] = []
    for anchor in sorted(by_anchor):
        groups = _anchor_groups(by_anchor[anchor], unit_order)
        for slot, group in enumerate(groups, start=1):
            group.sort(key=lambda c: (-len(c.card.message_ids), unit_order[c.unit_id], c.position))
            if slot > 1:
                winner = group[0]
                group[0] = replace(
                    winner, card=winner.card.model_copy(update={"anchor_slot": slot})
                )
            merged.append(group)
    return merged


def _anchor_groups(
    units: dict[str, list[CardCandidate]], unit_order: dict[str, tuple[int, int]]
) -> list[list[CardCandidate]]:
    defining = min(units, key=lambda unit: (-len(units[unit]), unit_order[unit], unit))
    if len(units[defining]) == 1:
        return [[members[0] for members in units.values()]]
    groups = [[candidate] for candidate in _ordered_slots(units[defining])]
    for unit, members in units.items():
        if unit != defining:
            _match_unit(groups, members)
    return groups


def _ordered_slots(candidates: list[CardCandidate]) -> list[CardCandidate]:
    citations = Counter(i for candidate in candidates for i in candidate.card.message_ids)

    def key(candidate: CardCandidate) -> tuple[bool, int, str, list[int], int]:
        card = candidate.card
        unique = next(
            (i for i in card.message_ids if i > card.anchor_id and citations[i] == 1), None
        )
        return (
            unique is None,
            unique or 0,
            _question_key(card),
            card.message_ids,
            candidate.position,
        )

    return sorted(candidates, key=key)


def _match_unit(groups: list[list[CardCandidate]], members: list[CardCandidate]) -> None:
    """Assign strongest pairs first, one candidate per slot from this unit."""
    ordered = sorted(members, key=lambda c: c.position)
    pairs = sorted(
        (_match_rank(group[0].card, member.card), slot, index)
        for slot, group in enumerate(groups)
        for index, member in enumerate(ordered)
    )
    taken_slots: set[int] = set()
    taken_members: set[int] = set()
    for _, slot, index in pairs:
        if slot not in taken_slots and index not in taken_members:
            groups[slot].append(ordered[index])
            taken_slots.add(slot)
            taken_members.add(index)


def _question_key(card: Card) -> str:
    return " ".join(card.question.casefold().split())


def _match_rank(first: Card, second: Card) -> tuple[bool, int]:
    return (
        _question_key(first) != _question_key(second),
        -len(set(first.message_ids).intersection(second.message_ids)),
    )


# The stage


@dataclass
class CardsRun:
    units: int
    selected: int  # units this run looked at (all, or the sample)
    sampling: bool = False  # a --sample run: keep what each unit gave in `samples`
    extracted: int = 0  # units sent to the model in this run
    reused: int = 0  # units whose stored result was still valid
    # The counts below cover every selected unit with a result, whether it
    # was sent in this run or reused, so a rerun of a sample reports the same.
    with_cards: int = 0
    empty: int = 0
    failed: int = 0
    candidates: int = 0
    over_limit: int = 0  # candidate cards above CARD_TOKEN_LIMIT
    # Text fields mostly in another script than the chat's: always counted
    # against the chat, so drift the check lets through in a window of its
    # own script (no `language` set) stays visible.
    wrong_language: Counter[str] = field(default_factory=Counter)
    overlapping: int = 0  # pairs of cards of one unit relying on mostly the same messages
    rejections: Rejections = field(default_factory=Rejections)  # this run only
    estimated_cost: float | None = None  # dry run only
    stopped: str = ""  # why the run stopped early, if it did
    samples: list[tuple[ReadUnit, RenderedUnit, list[Card], str]] = field(default_factory=list)


def extract_cards(  # noqa: PLR0913 - one stage run with its options
    store: Store,
    client: LLMClient,
    config: ChatConfig,
    *,
    sample: float | None = None,
    seed: int = 0,
    dry_run: bool = False,
    progress: Progress | None = None,
) -> CardsRun:
    """Extract cards from every unit (or a seeded random share of them).

    A unit whose stored result matches its content hash, the prompt version
    and the request hash (topics, model) is not sent again; failed units are
    retried. A full run also forgets results of units that no longer exist.
    In sample mode, every selected unit with a result (sent now or reused)
    goes into `samples`. Units are sent `[llm] concurrency` at a time and
    each result is stored as it arrives; `progress` hears (done, to send,
    cost so far) after each one.
    """
    upstream = store.load_stage_input("windows")
    units = load_units(store)
    selected = units
    if sample is not None:
        count = max(1, round(len(units) * sample))
        selected = sorted(
            random.Random(seed).sample(units, min(count, len(units))), key=lambda u: u.order
        )
    messages = {m.message_id: m for m in store.load_messages()}
    script = chat_script(messages.values())
    results = store.load_unit_results("windows", PROMPT_KEY)
    stored_cards: dict[str, list[CardCandidate]] = {}
    for candidate in store.load_candidates("windows", PROMPT_KEY):
        stored_cards.setdefault(candidate.unit_id, []).append(candidate)
    fingerprint = request_hash(client, config)
    run = CardsRun(units=len(units), selected=len(selected), sampling=sample is not None)
    to_send: list[tuple[ReadUnit, RenderedUnit, str]] = []
    for unit in selected:
        stored = results.get(unit.unit_id)
        rendered = render_unit(unit, messages, script)
        unit_hash = unit_request_hash(fingerprint, rendered)
        if stored and stored.status != "failed" and _up_to_date(stored, unit, unit_hash):
            run.reused += 1
            if not dry_run:
                kept = sorted(stored_cards.get(unit.unit_id, []), key=lambda c: c.position)
                sized = [(c.card, card_tokens(c.card)) for c in kept]
                _tally(run, unit, rendered, sized, stored.reason)
            continue
        to_send.append((unit, rendered, unit_hash))
    jobs = [
        (card_request(config, rendered), client.key(unit.content_hash, PROMPT_KEY))
        for unit, rendered, _ in to_send
    ]
    if dry_run:
        run.estimated_cost = client.estimate_all(jobs)
        return run
    try:
        # Answers come in completion order; every result is stored on its own
        # and the samples are sorted below, so the order leaves no trace.
        for index, answer in client.ask_all(jobs, UnitAnswer):
            unit, rendered, unit_hash = to_send[index]
            run.extracted += 1
            _store_answer(
                store,
                run,
                unit,
                rendered,
                answer,
                config=config,
                messages=messages,
                unit_hash=unit_hash,
            )
            if progress is not None:
                progress(run.extracted, len(jobs), client.summary.cost)
    except (BudgetExceeded, ProviderError) as exc:
        run.stopped = str(exc)
    run.samples.sort(key=lambda s: s[0].order)
    if sample is None and not run.stopped:
        current = {u.unit_id for u in units}
        store.delete_unit_results("windows", PROMPT_KEY, [i for i in results if i not in current])
    if upstream is not None:
        store.save_stage_input("cards", cards_input(upstream, fingerprint))
    return run


def _up_to_date(stored: UnitResult | None, unit: ReadUnit, unit_hash: str) -> bool:
    return (
        stored is not None
        and stored.content_hash == unit.content_hash
        and stored.request_hash == unit_hash
    )


def _store_answer(  # noqa: PLR0913 - one unit's answer with what it was read from
    store: Store,
    run: CardsRun,
    unit: ReadUnit,
    rendered: RenderedUnit,
    answer: UnitAnswer | LLMError,
    *,
    config: ChatConfig,
    messages: dict[int, StoredMessage],
    unit_hash: str,
) -> None:
    if isinstance(answer, LLMError):  # refused, cut off, or invalid after retries
        run.failed += 1
        store.save_unit_result(
            "windows",
            unit.unit_id,
            prompt_version=PROMPT_KEY,
            content_hash=unit.content_hash,
            request_hash=unit_hash,
            status="failed",
            reason=str(answer),
        )
        return
    cards = to_cards(answer, rendered, messages, config, run.rejections)
    sized = [(card, card_tokens(card)) for card in cards]
    reason = "" if cards else _empty_reason(answer)
    _tally(run, unit, rendered, sized, reason)
    store.save_unit_result(
        "windows",
        unit.unit_id,
        prompt_version=PROMPT_KEY,
        content_hash=unit.content_hash,
        request_hash=unit_hash,
        status="cards" if cards else "empty",
        reason=reason,
        cards=cards,
    )


def _empty_reason(answer: UnitAnswer) -> str:
    if answer.cards:
        return f"all {len(answer.cards)} cards dropped: anchored in context or outside the excerpt"
    return answer.reason.strip() or "no cards"


def _tally(
    run: CardsRun,
    unit: ReadUnit,
    rendered: RenderedUnit,
    sized: list[tuple[Card, int]],
    reason: str,
) -> None:
    script = rendered.script
    cards = [card for card, _ in sized]
    run.candidates += len(cards)
    run.over_limit += sum(tokens > CARD_TOKEN_LIMIT for _, tokens in sized)
    run.wrong_language.update(
        name
        for card in cards
        for name in TEXT_FIELDS
        if foreign_script(getattr(card, name), script) is not None
    )
    run.overlapping += sum(
        overlap(a.message_ids, b.message_ids) >= OVERLAP_SHARE
        for a, b in itertools.combinations(cards, 2)
    )
    if cards:
        run.with_cards += 1
    else:
        run.empty += 1
    if run.sampling:
        run.samples.append((unit, rendered, cards, reason))


def overlap(first: list[int], second: list[int]) -> float:
    """Jaccard similarity of two sets of message ids."""
    a, b = set(first), set(second)
    return len(a & b) / len(a | b) if a | b else 0.0


def merged_cards(store: Store, fingerprint: str) -> list[CardCandidate]:
    """The cards from current units, with overlap duplicates removed."""
    return [group[0] for group in current_card_groups(store, fingerprint)]


def current_card_groups(store: Store, fingerprint: str) -> list[list[CardCandidate]]:
    order = {u.unit_id: u.order for u in current_units(store, fingerprint)}
    return candidate_groups(store.load_candidates("windows", PROMPT_KEY), order)


def current_units(
    store: Store, fingerprint: str, *, units: list[ReadUnit] | None = None
) -> list[ReadUnit]:
    """Units whose stored result matches their content and the current request."""
    results = store.load_unit_results("windows", PROMPT_KEY)
    return matching_units(
        store, fingerprint, load_units(store) if units is None else units, results
    )


def matching_units(
    store: Store, fingerprint: str, units: list[ReadUnit], results: dict[str, UnitResult]
) -> list[ReadUnit]:
    if not units or not results:
        return []
    messages = {m.message_id: m for m in store.load_messages()}
    script = chat_script(messages.values())
    return [
        u
        for u in units
        if _up_to_date(
            results.get(u.unit_id),
            u,
            unit_request_hash(fingerprint, render_unit(u, messages, script)),
        )
    ]


def write_sample(path: Path, run: CardsRun) -> None:
    """ "Unit -> cards or reason" pairs for the owner; real chat text, local only."""
    blocks = []
    for unit, rendered, cards, reason in run.samples:
        lines = [f"=== windows {unit.unit_id}", rendered.text, "--- result"]
        if not cards:
            lines.append(f"no cards: {reason}")
        lines += [f"* {card_text(card)}" for card in cards]
        blocks.append("\n".join(lines))
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def card_text(card: Card) -> str:
    """A card as the owner reads it in a sample."""
    return (
        f"[{card.kind}, {card.consensus}, +{card.confirmations}/-{card.objections}, "
        f"{card.topic}{' -> ' + card.suggested_topic if card.suggested_topic else ''}, "
        f"~{card_tokens(card)} tokens] {card.question}\n  {card.answer}"
        + (f"\n  conditions: {card.conditions}" if card.conditions else "")
        + (f"\n  dispute: {card.dispute}" if card.dispute else "")
    )
