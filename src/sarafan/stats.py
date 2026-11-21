"""Diagnostic counts for both stored extraction results and currently usable cards."""

from collections import Counter
from dataclasses import dataclass

from sarafan.cards import PROMPT_KEY, card_tokens
from sarafan.config import ChatConfig
from sarafan.dedup import apply_dedup
from sarafan.dedup import request_hash as dedup_request_hash
from sarafan.documents import mentions_participant, participant_words
from sarafan.llm.factory import make_client
from sarafan.llm.state import LLMTotals
from sarafan.models import Card
from sarafan.pipeline import offline_card_request, select_current_cards
from sarafan.prefilter import PrefilterStats, TopicCount, prefilter_stats, topic_stats
from sarafan.storage import Store
from sarafan.tokens import CARD_TOKEN_LIMIT
from sarafan.units import units_from_windows


@dataclass(frozen=True)
class OverlapCounts:
    multiple_anchors: int
    duplicates_dropped: int


def overlap_counts(cards: list[Card], candidate_count: int) -> OverlapCounts:
    anchors = Counter(card.anchor_id for card in cards)
    return OverlapCounts(sum(count > 1 for count in anchors.values()), candidate_count - len(cards))


@dataclass(frozen=True)
class CardStats:
    stored_statuses: Counter[str]
    stored_candidates: int
    over_token_limit: int
    stale_by_content: int
    current_cards: int
    mentioning: list[str]
    overlaps: OverlapCounts


@dataclass(frozen=True)
class DedupStats:
    topics: int
    stale: int
    reset: int
    failed: int
    merged: int
    replaced: int
    cards_after: int


@dataclass(frozen=True)
class Stats:
    prefilter: PrefilterStats
    needs_reingest: bool
    topics: list[TopicCount]
    windows: int
    streams: int
    window_tokens: int
    cards: CardStats
    dedup: DedupStats | None
    cached_answers: int
    llm: list[LLMTotals]
    invalid_kinds: dict[str, dict[str, int]]


def collect_stats(store: Store, config: ChatConfig) -> Stats:
    prefiltered = prefilter_stats(store, config.bots)
    pseudonyms = store.load_pseudonyms()
    windows = store.load_windows()
    results = store.load_unit_results("windows", PROMPT_KEY)
    candidates = store.load_candidates("windows", PROMPT_KEY)
    current = select_current_cards(
        store, offline_card_request(store, config), units_from_windows(windows), results, candidates
    )
    cards = current.cards
    content = {w.window_id: w.content_hash for w in windows}
    words = participant_words(pseudonyms)
    card_stats = CardStats(
        stored_statuses=Counter(r.status for r in results.values()),
        stored_candidates=len(candidates),
        over_token_limit=sum(card_tokens(c.card) > CARD_TOKEN_LIMIT for c in candidates),
        stale_by_content=sum(content.get(r.unit_id) != r.content_hash for r in results.values()),
        current_cards=len(cards),
        mentioning=[card.card_id for card in cards if mentions_participant(card, words)],
        overlaps=overlap_counts(cards, len(current.candidates)),
    )
    return Stats(
        prefilter=prefiltered,
        needs_reingest=prefiltered.total == 0 and bool(pseudonyms),
        topics=topic_stats(store),
        windows=len(windows),
        streams=len({w.stream for w in windows}),
        window_tokens=sum(w.tokens for w in windows),
        cards=card_stats,
        dedup=_dedup_stats(store, config, cards),
        cached_answers=store.llm.cached_answers(),
        llm=store.llm.llm_totals(),
        invalid_kinds=store.llm.invalid_kinds(),
    )


def _dedup_stats(store: Store, config: ChatConfig, cards: list[Card]) -> DedupStats | None:
    stored = store.load_dedup()
    if not stored:
        return None
    client = make_client(store, config.llm, stage="stats", mode="replay")
    applied = apply_dedup(cards, stored, dedup_request_hash(client, config))
    return DedupStats(
        topics=len(stored),
        stale=len(applied.stale),
        reset=len(applied.reset),
        failed=applied.failed,
        merged=applied.merged,
        replaced=applied.replaced,
        cards_after=len(applied.cards),
    )
