"""Quality on a synthetic chat, measured against its ground truth: episode
assembly, windows, and the cards a run extracted."""

from collections import Counter
from dataclasses import dataclass

from sarafan.cards import TEXT_FIELDS, chat_script, foreign_script, unit_script
from sarafan.models import Card, Episode, StoredMessage, Window
from sarafan.storage import CardCandidate
from sarafan.synth.generator import GroundTruth, PlantedFact
from sarafan.units import ReadUnit


@dataclass(frozen=True)
class EpisodeQuality:
    qa_facts: int
    qa_together: int  # question and answer in the same episode
    episodes: int
    mixed: int  # episodes holding messages of more than one conversation

    @property
    def together_share(self) -> float:
        return self.qa_together / self.qa_facts if self.qa_facts else 1.0

    @property
    def mixed_share(self) -> float:
        return self.mixed / self.episodes if self.episodes else 0.0


def episode_quality(truth: GroundTruth, episodes: list[Episode]) -> EpisodeQuality:
    episode_of = {m: e.episode_id for e in episodes for m in e.message_ids}
    thread_of = {m.message_id: m.thread_id for m in truth.messages}
    qa = [f for f in truth.facts if f.question_message_id is not None]
    together = sum(
        1
        for f in qa
        if f.question_message_id in episode_of
        and episode_of[f.question_message_id] == episode_of.get(f.answer_message_id)
    )
    mixed = sum(1 for e in episodes if len({thread_of[m] for m in e.message_ids}) > 1)
    return EpisodeQuality(
        qa_facts=len(qa), qa_together=together, episodes=len(episodes), mixed=mixed
    )


def window_together_share(truth: GroundTruth, windows: list[Window]) -> float:
    """Share of question-answer facts whose question and answer share a window.

    The answer must be a window message; the question may be a window message
    or attached as context.
    """
    qa = [f for f in truth.facts if f.question_message_id is not None]
    if not qa:
        return 1.0
    together = sum(
        any(
            f.answer_message_id in w.message_ids
            and (f.question_message_id in w.message_ids or f.question_message_id in w.context_ids)
            for w in windows
        )
        for f in qa
    )
    return together / len(qa)


# Cards


# Metrics where a higher value is better; for the rest, lower is better.
HIGHER_IS_BETTER = frozenset({"recall", "consensus_match", "topic_match"})


@dataclass(frozen=True)
class CardQuality:
    """Cards of a run against the planted facts.

    A card matches a fact when it relies on the fact's answer message (or,
    for a report, the report itself); a card citing only the question is
    noise. A card touching several facts goes to the one it shares
    the most messages with. Merged cards are what would be published;
    candidates are every unit's cards before merging.
    """

    facts: int
    found: int  # facts with a merged card
    found_by_case: dict[str, tuple[int, int]]  # case -> (found, facts)
    cards: int  # merged cards
    noise: int  # merged cards matching no fact
    noise_by_role: dict[str, int]  # by the commonest role of the messages they rely on
    consensus_match: int  # found facts whose first card has the planted consensus
    topic_match: int  # found facts whose first card has the planted topic
    extra_merged: int  # merged cards beyond the first per found fact
    units: int
    empty_units: int  # units without a candidate
    units_without_facts: int  # units without the key (answer) message of any fact
    empty_without_facts: int
    candidates: int
    duplicates_in_unit: int  # candidates of a unit matching a fact already matched there
    kind_pairs: int  # facts given both a qa and an experience card by one unit
    wrong_language: dict[str, int]  # merged card fields mostly in another script

    def metrics(self) -> dict[str, float]:
        """The numbers stored per prompt version and compared between runs.

        A share of nothing (no cards, no found fact, no quiet window) is left
        out rather than read as a perfect 0 or 1; a check against a record
        that has it then fails.
        """

        def share(part: int, whole: int) -> float | None:
            return round(part / whole, 4) if whole else None

        with_facts = self.units - self.units_without_facts
        values = {
            "recall": share(self.found, self.facts),
            "noise": share(self.noise, self.cards),
            "consensus_match": share(self.consensus_match, self.found),
            "topic_match": share(self.topic_match, self.found),
            "merged_per_fact": share(self.found + self.extra_merged, self.found),
            "duplicates_in_unit": share(self.duplicates_in_unit, self.candidates),
            "kind_pairs": float(self.kind_pairs),
            "cards_per_unit": share(self.candidates, self.units),
            # Both lower is better: a window with a fact's answer should give
            # a card, a window without one should give none.
            "empty_share_with_facts": share(
                self.empty_units - self.empty_without_facts, with_facts
            ),
            "carded_share_without_facts": share(
                self.units_without_facts - self.empty_without_facts, self.units_without_facts
            ),
            "wrong_language": float(sum(self.wrong_language.values())),
        }
        return {name: value for name, value in values.items() if value is not None}


def match_fact(card: Card, facts: list[PlantedFact]) -> PlantedFact | None:
    relied = set(card.message_ids)
    touched = [f for f in facts if f.key_message_ids & relied]
    if not touched:
        return None
    return max(touched, key=lambda f: (len(relied & set(f.message_ids)), -f.answer_message_id))


def card_quality(  # noqa: PLR0913 - one run's outputs and what they are judged by
    truth: GroundTruth,
    units: list[ReadUnit],
    candidates: list[CardCandidate],
    merged: list[CardCandidate],
    *,
    messages: dict[int, StoredMessage],
    topic_titles: dict[str, str],
) -> CardQuality:
    """`topic_titles`: fact topic key -> the topic title cards should carry."""
    facts = truth.facts
    roles = {m.message_id: m.role for m in truth.messages}
    # A window "has a fact" when it holds a fact's key message (the answer, or
    # the report): the same rule that matches cards to facts.
    fact_messages = {i for f in facts for i in f.key_message_ids}
    by_unit = {u.unit_id: u for u in units}
    script = chat_script(messages.values())

    first: dict[str, Card] = {}
    extra = 0
    noise_roles: Counter[str] = Counter()
    wrong: Counter[str] = Counter()
    for candidate in merged:
        card = candidate.card
        fact = match_fact(card, facts)
        if fact is None:
            relied = Counter(roles.get(i, "unknown") for i in card.message_ids)
            noise_roles[min(relied, key=lambda r: (-relied[r], r))] += 1
        elif fact.fact_id in first:
            extra += 1
        else:
            first[fact.fact_id] = card
        unit = by_unit.get(candidate.unit_id)
        own = unit_script(unit, messages) if unit is not None else None
        wrong.update(n for n in TEXT_FIELDS if foreign_script(getattr(card, n), script, own))

    per_unit: dict[str, list[CardCandidate]] = {}
    for candidate in candidates:
        if candidate.unit_id in by_unit:
            per_unit.setdefault(candidate.unit_id, []).append(candidate)
    duplicates = pairs = 0
    for found in per_unit.values():
        kinds: dict[str, set[str]] = {}
        for candidate in found:
            fact = match_fact(candidate.card, facts)
            if fact is not None:
                kinds.setdefault(fact.fact_id, set())
                duplicates += bool(kinds[fact.fact_id])
                kinds[fact.fact_id].add(candidate.card.kind)
        pairs += sum(k == {"qa", "experience"} for k in kinds.values())

    factless = [u for u in units if not fact_messages & set(u.message_ids)]
    by_case: dict[str, tuple[int, int]] = {}
    for fact in facts:
        found_count, total = by_case.get(fact.case, (0, 0))
        by_case[fact.case] = (found_count + (fact.fact_id in first), total + 1)
    planted = {f.fact_id: f for f in facts}
    return CardQuality(
        facts=len(facts),
        found=len(first),
        found_by_case=dict(sorted(by_case.items())),
        cards=len(merged),
        noise=sum(noise_roles.values()),
        noise_by_role=dict(sorted(noise_roles.items())),
        consensus_match=sum(c.consensus == planted[f].consensus for f, c in first.items()),
        topic_match=sum(c.topic == topic_titles.get(planted[f].topic) for f, c in first.items()),
        extra_merged=extra,
        units=len(units),
        empty_units=sum(u.unit_id not in per_unit for u in units),
        units_without_facts=len(factless),
        empty_without_facts=sum(u.unit_id not in per_unit for u in factless),
        candidates=sum(len(c) for c in per_unit.values()),
        duplicates_in_unit=duplicates,
        kind_pairs=pairs,
        wrong_language=dict(sorted(wrong.items())),
    )
