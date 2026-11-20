"""Quality on a synthetic chat, measured against its ground truth: episode
assembly, windows, the cards a run extracted and the cards dedup merged."""

import itertools
from collections import Counter
from dataclasses import dataclass

from sarafan.cards import TEXT_FIELDS, chat_script, foreign_script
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
HIGHER_IS_BETTER = frozenset({"recall", "consensus_match", "topic_match", "shared_anchor_recall"})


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
    shared_anchors: int  # messages with several planted questions
    complete_shared_anchors: int  # each question has its own card at that anchor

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
            "shared_anchor_recall": share(self.complete_shared_anchors, self.shared_anchors),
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


def _shared_anchors(facts: list[PlantedFact]) -> dict[int, set[str]]:
    by_anchor: dict[int, set[str]] = {}
    for fact in facts:
        if fact.question_message_id is not None:
            by_anchor.setdefault(fact.question_message_id, set()).add(fact.fact_id)
    return {anchor: ids for anchor, ids in by_anchor.items() if len(ids) > 1}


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
    shared = _shared_anchors(facts)
    recovered: dict[int, set[str]] = {}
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
        if fact is not None and card.anchor_id in shared:
            recovered.setdefault(card.anchor_id, set()).add(fact.fact_id)
        wrong.update(n for n in TEXT_FIELDS if foreign_script(getattr(card, n), script))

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
        shared_anchors=len(shared),
        complete_shared_anchors=sum(
            ids <= recovered.get(anchor, set()) for anchor, ids in shared.items()
        ),
    )


# Card deduplication

# Dedup metrics where a higher value is better; for the rest, lower is better.
DEDUP_HIGHER_IS_BETTER = frozenset({"repeats_merged", "contradictions_disputed"})


@dataclass(frozen=True)
class DedupQuality:
    """Merged cards of a dedup run against the planted repeats and near misses.

    Cards are matched to facts as in `card_quality`. A family is a fact with
    its repeats. A pair of facts is merged when one merged card was made
    from a card of each; pairs count only when both facts have a card.
    """

    cards_before: int
    cards_after: int
    merged: int  # merged cards
    replaced: int  # cards merged into them
    repeat_pairs: int  # pairs of facts of one family, both with a card
    repeats_merged: int  # of those: merged
    wrong_merges: int  # merged cards joining cards of different families
    noise_merged: int  # merged cards holding a card that matches no fact
    near_pairs: int  # (fact, its near miss), both with a card
    near_merged: int  # of those: merged, which they must not be
    contradicting: int  # merged repeat pairs whose repeat contradicts the original
    contradicting_disputed: int  # of those: in a disputed merged card
    over_limit: int  # merged cards over the token limit as published
    wrong_language: int  # merged card fields mostly in another script than the chat's

    def metrics(self) -> dict[str, float]:
        """Stored per dedup prompt version; a share of nothing is left out."""

        def share(part: int, whole: int) -> float | None:
            return round(part / whole, 4) if whole else None

        values = {
            "repeats_merged": share(self.repeats_merged, self.repeat_pairs),
            "wrong_merges": float(self.wrong_merges),
            "near_merged": share(self.near_merged, self.near_pairs),
            "contradictions_disputed": share(self.contradicting_disputed, self.contradicting),
            "over_limit": float(self.over_limit),
            "wrong_language": float(self.wrong_language),
        }
        return {name: value for name, value in values.items() if value is not None}


def dedup_quality(  # noqa: PLR0913 - one run's merges and what they are judged by
    truth: GroundTruth,
    before: list[Card],
    merged: list[tuple[Card, int]],
    *,
    cards_after: int,
    messages: dict[int, StoredMessage],
    token_limit: int,
) -> DedupQuality:
    """`before`: the cards dedup read; `merged`: the merged cards with their tokens."""
    facts = truth.facts
    planted = {f.fact_id: f for f in facts}
    script = chat_script(messages.values())
    fact_of = {card.anchor_id: match_fact(card, facts) for card in before}
    carded = {f.fact_id for f in fact_of.values() if f is not None}

    def family(fact_id: str) -> str:
        return planted[fact_id].repeat_of or fact_id

    joined: list[set[str]] = []  # the facts of each merged card
    wrong = noise = 0
    for card, _ in merged:
        members = [fact_of.get(anchor) for anchor in card.merged_from]
        found = {f.fact_id for f in members if f is not None}
        joined.append(found)
        wrong += len({family(f) for f in found}) > 1
        noise += any(f is None for f in members)

    def merged_pair(a: str, b: str) -> list[int]:
        return [n for n, found in enumerate(joined) if {a, b} <= found]

    families: dict[str, list[str]] = {}
    for fact in facts:
        families.setdefault(family(fact.fact_id), []).append(fact.fact_id)
    repeat_pairs = merged_repeats = contradicting = disputed = 0
    for related in families.values():
        for a, b in itertools.combinations(related, 2):
            if a in carded and b in carded:
                repeat_pairs += 1
                holding = merged_pair(a, b)
                merged_repeats += bool(holding)
                if holding and (planted[a].contradicts or planted[b].contradicts):
                    contradicting += 1
                    disputed += any(merged[n][0].consensus == "disputed" for n in holding)
    near = [(f.near_of, f.fact_id) for f in facts if f.near_of]
    near_pairs = [(a, b) for a, b in near if a in carded and b in carded]
    return DedupQuality(
        cards_before=len(before),
        cards_after=cards_after,
        merged=len(merged),
        replaced=len({a for card, _ in merged for a in card.merged_from}),
        repeat_pairs=repeat_pairs,
        repeats_merged=merged_repeats,
        wrong_merges=wrong,
        noise_merged=noise,
        near_pairs=len(near_pairs),
        near_merged=sum(bool(merged_pair(a, b)) for a, b in near_pairs),
        contradicting=contradicting,
        contradicting_disputed=disputed,
        over_limit=sum(tokens > token_limit for _, tokens in merged),
        wrong_language=sum(
            foreign_script(getattr(card, n), script) is not None
            for card, _ in merged
            for n in TEXT_FIELDS
        ),
    )
