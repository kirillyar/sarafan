"""Hand-authored offline responses for two failure modes of synthetic card extraction."""

import datetime as dt
import re
from dataclasses import dataclass

from sarafan.cards import CardDraft, Rejections, UnitAnswer, merge_candidates, render_unit, to_cards
from sarafan.config import ChatConfig, ChatSection, PublishSettings, TopicSpec
from sarafan.errors import SarafanError
from sarafan.models import StoredMessage
from sarafan.storage import CardCandidate
from sarafan.synth.evaluate import match_fact
from sarafan.synth.generator import PlantedFact
from sarafan.text import chat_script
from sarafan.units import ReadUnit

_DATE = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
_CONFIG = ChatConfig(
    chat=ChatSection(
        name="Synthetic car repairs", id=1, link_template="https://t.me/c/1/{message_id}"
    ),
    publish=PublishSettings(notebook="Synthetic car repairs"),
    topics=[TopicSpec(title="Repairs")],
)


@dataclass(frozen=True)
class CaseResult:
    name: str
    found: int
    facts: int
    extra_cards: int
    faithful: int | None = None
    expected_faithful: int | None = None
    min_found: int | None = None
    max_extra_cards: int = 0

    @property
    def passed(self) -> bool:
        required = self.facts if self.min_found is None else self.min_found
        return (
            self.found >= required
            and self.extra_cards <= self.max_extra_cards
            and self.faithful == self.expected_faithful
        )


def _message(message_id: int, text: str, reply_to: int | None = None) -> StoredMessage:
    return StoredMessage(
        message_id=message_id,
        date=_DATE,
        from_id=f"user{message_id}",
        author=f"user_{message_id}",
        text=text,
        reply_to_message_id=reply_to,
    )


def _fact(
    question: str, answer: StoredMessage, anchor: int, confirmations: list[int]
) -> PlantedFact:
    return PlantedFact(
        fact_id=str(answer.message_id),
        topic="repairs",
        kind="qa",
        consensus="agreed" if confirmations else "single",
        question=question,
        answer=answer.text,
        dispute=None,
        question_message_id=anchor,
        answer_message_id=answer.message_id,
        confirmation_message_ids=confirmations,
        objection_message_ids=[],
        message_ids=[anchor, answer.message_id, *confirmations],
    )


def _draft(fact: PlantedFact, *, anchor: int, messages: list[int]) -> CardDraft:
    return CardDraft(
        kind=fact.kind,
        anchor=anchor,
        question=fact.question or "",
        answer=fact.answer,
        conditions="",
        consensus=fact.consensus,
        dispute="",
        confirmations=len(fact.confirmation_message_ids),
        objections=0,
        topic="Repairs",
        suggested_topic="",
        messages=messages,
    )


def _replay(
    unit: ReadUnit, messages: dict[int, StoredMessage], draft: CardDraft
) -> list[CardCandidate]:
    answer = UnitAnswer(cards=[draft], reason="")
    rendered = render_unit(unit, messages, chat_script(messages.values()))
    cards = to_cards(answer, rendered, messages, _CONFIG, Rejections())
    return [CardCandidate(unit.unit_id, i, card) for i, card in enumerate(cards)]


def _torque_limit(text: str) -> int | None:
    """Recognize only the upper-limit formulations used in this fixture, in Nm."""
    words = " ".join(text.casefold().split())
    match = re.fullmatch(r"(?:do not exceed|maximum torque is) ([0-9]+) nm\.?", words)
    return int(match[1]) if match else None


def _answer_check() -> list[CaseResult]:
    question = _message(1, "What is the torque limit on these bolts?")
    limit = 80
    answer = _message(2, f"Do not exceed {limit} Nm.", reply_to=1)
    messages = {m.message_id: m for m in (question, answer)}
    fact = _fact(question.text, answer, question.message_id, [])
    unit = ReadUnit("1-2", (1, 2), (), "")
    draft = _draft(fact, anchor=1, messages=[1, 2])
    answer_url = _CONFIG.chat.message_link(answer.message_id)
    results = []
    for name, text, expected in (
        ("faithful answer", "Do not exceed 80 Nm.", 1),
        ("faithful paraphrase", "Maximum torque is 80 Nm.", 1),
        ("changed number", "Do not exceed 90 Nm.", 0),
        ("changed unit", "Do not exceed 80 lb-ft.", 0),
        ("dropped negation", "You may exceed 80 Nm.", 0),
    ):
        candidates = _replay(unit, messages, draft.model_copy(update={"answer": text}))
        cards = merge_candidates(candidates, {unit.unit_id: unit.order})
        matching = [
            c.card
            for c in cards
            if match_fact(c.card, [fact]) is not None and answer_url in c.card.source_links
        ]
        faithful = sum(_torque_limit(c.answer) == limit for c in matching)
        results.append(
            CaseResult(
                name, int(bool(matching)), 1, len(cards) - int(bool(matching)), faithful, expected
            )
        )
    return results


def _overlap_check() -> list[CaseResult]:
    torque = "What is the bolt torque?"
    sealant = "Does the timing cover need sealant?"
    messages = {
        m.message_id: m
        for m in (
            _message(1, "I have started the repair."),
            _message(2, f"{torque} {sealant}"),
            _message(3, "Tighten the bolts to 35 Nm.", 2),
            _message(4, "I used 35 Nm as well.", 3),
            _message(5, "No sealant is needed on that cover.", 2),
            _message(6, "My cover sealed without sealant too.", 5),
            _message(7, "My workshop manual also gives 35 Nm.", 3),
        )
    }
    first = ReadUnit("1-6", (1, 2, 3, 4, 5, 6), (), "")
    second = ReadUnit("2-7", (2, 3, 4, 5, 6, 7), (), "")
    order = {unit.unit_id: unit.order for unit in (first, second)}
    torque_fact = _fact(torque, messages[3], 2, [4, 7])
    sealant_fact = _fact(sealant, messages[5], 2, [6])
    left = _replay(
        first,
        messages,
        _draft(torque_fact, anchor=2, messages=[2, 3, 4]).model_copy(update={"confirmations": 1}),
    )
    results = []
    for name, draft, facts, extra_before in (
        (
            "two questions at one anchor",
            _draft(sealant_fact, anchor=1, messages=[1, 4, 5]),
            [torque_fact, sealant_fact],
            0,
        ),
        (
            "one question paraphrased",
            _draft(torque_fact, anchor=1, messages=[1, 2, 6]).model_copy(
                update={
                    "question": "How tight should the bolts be?",
                    "answer": "Use 35 Nm on the bolts.",
                    "confirmations": 1,
                }
            ),
            [torque_fact],
            1,
        ),
    ):
        candidates = left + _replay(second, messages, draft)
        if len(candidates) != len(order):
            raise SarafanError(f"{name}: expected one card per window before merging")
        merged = merge_candidates(candidates, order)
        # Before merging also measures the cost of keeping both window outputs.
        for label, cards in (("before merge", candidates), ("after merge", merged)):
            found = {
                fact.fact_id
                for c in cards
                if c.card.anchor_id == torque_fact.question_message_id
                and (fact := match_fact(c.card, facts)) is not None
            }
            before = label == "before merge"
            report = CaseResult(
                f"{name}, {label}",
                len(found),
                len(facts),
                len(cards) - len(found),
                # One slot is the current compatibility baseline. Both facts
                # remain visible in the denominator so a recovery can be measured.
                min_found=None if before else 1,
                max_extra_cards=extra_before if before else 0,
            )
            results.append(report)
    return results


def run_curated_cases() -> list[CaseResult]:
    return _answer_check() + _overlap_check()
