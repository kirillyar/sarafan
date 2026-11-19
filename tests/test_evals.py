"""Card metrics against a ground truth, and the public eval on the synthetic chat."""

import datetime as dt
from typing import Any

import pytest

from sarafan.models import Card, StoredMessage
from sarafan.storage import CardCandidate
from sarafan.synth.evaluate import card_quality, match_fact
from sarafan.synth.generator import GroundTruth, MessageRole, PlantedFact
from sarafan.units import ReadUnit

START = dt.datetime(2024, 3, 1, 10, tzinfo=dt.UTC)
# "Most owners use 5W-30 and change it often." in Russian, spelled with escapes.
RUSSIAN = "Большинство владельцев льют 5W-30 и часто меняют."


def _fact(fact_id: str, ids: list[int], **fields: Any) -> PlantedFact:
    data: dict[str, Any] = {
        "fact_id": fact_id,
        "topic": "engine",
        "kind": "qa",
        "consensus": "agreed",
        "question": "q",
        "answer": "a",
        "dispute": None,
        "question_message_id": ids[0],
        "answer_message_id": ids[1],
        "confirmation_message_ids": ids[2:],
        "objection_message_ids": [],
        "message_ids": ids,
    }
    return PlantedFact.model_validate(data | fields)


TRUTH = GroundTruth(
    seed=1,
    chat_id=1,
    facts=[
        _fact("oil", [1, 2, 3]),
        _fact(
            "pads",
            [9, 10],
            kind="experience",
            question=None,
            question_message_id=None,
            answer_message_id=10,
            confirmation_message_ids=[],
        ),
        _fact(
            "lamp",
            [21, 22],
            case="follow_up",
            topic="electrics",
            consensus="single",
            report_message_id=20,
            message_ids=[20, 21, 22],
        ),
    ],
    messages=[
        *(
            MessageRole.model_validate(
                {
                    "message_id": i,
                    "role": role,
                    "fact_id": fact,
                    "thread_id": 0,
                    "reply_linked": False,
                }
            )
            for i, role, fact in [
                (1, "question", "oil"),
                (2, "answer", "oil"),
                (3, "confirmation", "oil"),
                (9, "thanks", "pads"),
                (10, "answer", "pads"),
                (20, "report", "lamp"),
                (21, "question", "lamp"),
                (22, "answer", "lamp"),
            ]
        ),
        *(
            MessageRole.model_validate(
                {"message_id": i, "role": role, "thread_id": 1, "reply_linked": False}
            )
            for i, role in [(30, "offtopic"), (31, "offtopic"), (40, "greeting"), (41, "greeting")]
        ),
    ],
)
TITLES = {"engine": "Engine", "electrics": "Electrics"}


def _card(anchor: int, ids: list[int], **fields: Any) -> Card:
    data: dict[str, Any] = {
        "chat_id": 1,
        "anchor_id": anchor,
        "kind": "qa",
        "question": "Which oil?",
        "answer": "Most owners use 5W-30.",
        "consensus": "agreed",
        "confirmations": 1,
        "objections": 0,
        "date_from": dt.date(2024, 3, 1),
        "date_to": dt.date(2024, 3, 1),
        "message_ids": ids,
        "source_links": ["https://t.me/c/1/1"],
        "topic": "Engine",
    }
    return Card.model_validate(data | fields)


def _messages(ids: list[int]) -> dict[int, StoredMessage]:
    return {
        i: StoredMessage(
            message_id=i,
            date=START,
            from_id="user1",
            author="user_1",
            text="a message in English about engines and oil",
            link=f"https://t.me/c/1/{i}",
        )
        for i in ids
    }


def test_match_fact_prefers_the_fact_sharing_more_messages() -> None:
    assert match_fact(_card(1, [1, 2]), TRUTH.facts) == TRUTH.facts[0]
    assert match_fact(_card(3, [3]), TRUTH.facts) is None  # a confirmation alone is not enough
    assert match_fact(_card(20, [20]), TRUTH.facts) == TRUTH.facts[2]  # the report counts
    both = _card(2, [2, 3, 10])  # the oil fact shares two messages, pads one
    assert match_fact(both, TRUTH.facts) == TRUTH.facts[0]


def test_card_quality() -> None:
    units = [
        ReadUnit("windows", "1-12", (1, 2, 3, 9, 10), (), "h1"),
        ReadUnit("windows", "20-31", (20, 21, 22, 30, 31), (), "h2"),
        ReadUnit("windows", "40-41", (40, 41), (), "h3"),
    ]
    oil = CardCandidate("1-12", 0, _card(1, [1, 2]), 50)
    oil_again = CardCandidate("1-12", 1, _card(2, [2, 3], kind="experience"), 50)
    pads = CardCandidate("1-12", 2, _card(10, [10], kind="experience", answer=RUSSIAN), 50)
    lamp = CardCandidate("20-31", 0, _card(20, [20, 21, 22], consensus="agreed"), 50)
    chat = CardCandidate("20-31", 1, _card(30, [30, 31], topic="other"), 50)
    gone = CardCandidate("99-100", 0, _card(1, [1]), 50)  # a unit that no longer exists
    quality = card_quality(
        TRUTH,
        units,
        [oil, oil_again, pads, lamp, chat, gone],
        [oil, oil_again, pads, lamp, chat],
        messages=_messages([1, 2, 3, 9, 10, 20, 21, 22, 30, 31, 40, 41]),
        topic_titles=TITLES,
    )
    assert (quality.facts, quality.found, quality.cards, quality.noise) == (3, 3, 5, 1)
    assert quality.found_by_case == {"follow_up": (1, 1), "plain": (2, 2)}
    assert quality.noise_by_role == {"offtopic": 1}
    assert quality.consensus_match == 2  # the lamp card says agreed, the fact single
    assert quality.topic_match == 2  # the lamp card has the engine topic
    assert quality.extra_merged == 1  # the second oil card
    assert (quality.units, quality.empty_units) == (3, 1)
    assert (quality.units_without_facts, quality.empty_without_facts) == (1, 1)
    assert (quality.candidates, quality.duplicates_in_unit, quality.kind_pairs) == (5, 1, 1)
    assert quality.wrong_language == {"answer": 1}
    metrics = quality.metrics()
    assert metrics["recall"] == 1.0
    assert metrics["noise"] == 0.2
    assert metrics["merged_per_fact"] == pytest.approx(4 / 3, abs=1e-4)
    assert metrics["cards_per_unit"] == pytest.approx(5 / 3, abs=1e-4)
    assert metrics["empty_share_without_facts"] == 1.0
    assert metrics["wrong_language"] == 1.0


def test_card_quality_of_nothing() -> None:
    quality = card_quality(TRUTH, [], [], [], messages={}, topic_titles=TITLES)
    assert quality.metrics()["recall"] == 0.0
    assert quality.metrics()["noise"] == 0.0
