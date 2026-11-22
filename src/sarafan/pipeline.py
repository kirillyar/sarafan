"""Compose the stored card, deduplication and document stages."""

import datetime as dt
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from sarafan.cards import (
    PROMPT_KEY,
    CardsRun,
    OverlapCounts,
    candidate_groups,
    extract_cards,
    matching_units,
    overlap_counts,
    request_hash,
)
from sarafan.config import ChatConfig
from sarafan.dedup import Applied, apply_dedup, dedup_inputs, topic_cards
from sarafan.dedup import request_hash as dedup_request_hash
from sarafan.documents import (
    Author,
    Documents,
    ParticipantWords,
    build_documents,
    mentions_participant,
    participant_words,
)
from sarafan.errors import SarafanError
from sarafan.llm.client import Progress, RunSummary
from sarafan.llm.factory import make_client
from sarafan.models import Card
from sarafan.opennotebook import OpenNotebookClient
from sarafan.publish import (
    FilePublisher,
    OpenNotebookPublisher,
    Publisher,
    PublishReport,
    Selection,
    Waiter,
)
from sarafan.stages import require_cards, require_windows
from sarafan.storage import CardCandidate, Store, UnitResult
from sarafan.units import ReadUnit, load_units
from sarafan.workspace import Workspace


@dataclass(frozen=True)
class CardState:
    units: list[ReadUnit]
    current: int
    failed: int
    candidates: list[CardCandidate]
    merged: list[CardCandidate]

    @property
    def cards(self) -> list[Card]:
        return [candidate.card for candidate in self.merged]


@dataclass(frozen=True)
class CardExtraction:
    run: CardsRun
    summary: RunSummary
    merged_count: int
    overlaps: OverlapCounts


def extract_workspace_cards(  # noqa: PLR0913 - extraction options and callbacks
    workspace: Workspace,
    *,
    sample: float | None = None,
    seed: int = 0,
    dry_run: bool = False,
    budget: float | None = None,
    replay: Path | None = None,
    progress: Progress | None = None,
    on_interrupt: Callable[[int], None] | None = None,
) -> CardExtraction:
    config = workspace.config
    with workspace.open_store() as store:
        require_windows(workspace, store)
        client = make_client(
            store,
            config.llm,
            stage="cards",
            mode="replay" if replay or dry_run else "live",
            budget=budget,
            replay_file=replay,
        )
        client.on_interrupt = on_interrupt
        run = extract_cards(
            store, client, config, sample=sample, seed=seed, dry_run=dry_run, progress=progress
        )
        state = read_cards(store, request_hash(client, config))
    cards = state.cards
    return CardExtraction(
        run, client.summary, len(cards), overlap_counts(cards, len(state.candidates))
    )


def read_cards(store: Store, request: str) -> CardState:
    return select_current_cards(
        store,
        request,
        load_units(store),
        store.load_unit_results("windows", PROMPT_KEY),
        store.load_candidates("windows", PROMPT_KEY),
    )


def select_current_cards(
    store: Store,
    request: str,
    units: list[ReadUnit],
    results: dict[str, UnitResult],
    stored_candidates: list[CardCandidate],
) -> CardState:
    """Select and merge candidates from windows that still match the extraction request."""
    current = matching_units(store, request, units, results)
    failed = sum(results[unit.unit_id].status == "failed" for unit in current)
    order = {unit.unit_id: unit.order for unit in current}
    candidates = [c for c in stored_candidates if c.unit_id in order]
    merged = [group[0] for group in candidate_groups(candidates, order)]
    return CardState(units, len(current), failed, candidates, merged)


def offline_card_request(store: Store, config: ChatConfig) -> str:
    return request_hash(make_client(store, config.llm, stage="cards", mode="replay"), config)


def current_cards(store: Store, workspace: Workspace) -> CardState:
    windows = require_windows(workspace, store)
    request = offline_card_request(store, workspace.config)
    require_cards(store, windows, request)
    return read_cards(store, request)


@dataclass
class Publication:
    documents: Documents
    dedup: Applied | None
    notices: list[str]


def publication(
    store: Store, workspace: Workspace, *, partial: bool, partial_command: str
) -> Publication:
    """The documents to publish; `partial_command` is the retry offered on a refusal."""
    config = workspace.config
    state = current_cards(store, workspace)
    notices: list[str] = []
    total = len(state.units)
    if state.current < total:
        missing = f"{total - state.current} of {total} windows have no current cards"
        if not partial:
            raise SarafanError(
                f"{missing} (changed topics, model or messages since `sarafan cards`); "
                f"run `sarafan cards` first, or `{partial_command}` to publish what there is"
            )
        notices.append(f"warning: {missing}; publishing the rest (--partial)")
    if state.failed:
        failed = f"failed windows in `sarafan cards`: {state.failed}"
        if not partial:
            raise SarafanError(
                f"{failed}; run `sarafan cards` again, or `{partial_command}` "
                "to publish the available cards"
            )
        notices.append(
            f"warning: {failed}; publishing the rest (--partial), run `sarafan cards` again "
            "to include the failed windows"
        )
    pseudonyms = store.load_pseudonyms()
    words = participant_words(pseudonyms)
    cards, applied = _publish_cards(
        store,
        config,
        state.cards,
        words,
        partial=partial,
        partial_command=partial_command,
        notices=notices,
    )
    authors = None
    if config.publish.publish_authors:
        names = {p.key: p.name for p in pseudonyms}
        authors = {
            message.message_id: Author(message.from_id, names.get(message.from_id))
            for message in store.load_messages()
        }
    documents = build_documents(
        cards, config, generated_at=dt.datetime.now(dt.UTC), name_index=words, authors=authors
    )
    if not documents.documents:
        raise SarafanError("no cards to publish; run `sarafan cards` first")
    return Publication(documents, applied, notices)


def _publish_cards(  # noqa: PLR0913 - publication inputs and its notices
    store: Store,
    config: ChatConfig,
    cards: list[Card],
    words: ParticipantWords,
    *,
    partial: bool,
    partial_command: str,
    notices: list[str],
) -> tuple[list[Card], Applied | None]:
    stored = store.load_dedup()
    if not config.publish.use_dedup:
        if stored:
            notices.append("note: dedup results are not used (use_dedup = false in sarafan.toml)")
        return cards, None
    client = make_client(store, config.llm, stage="dedup", mode="replay")
    applied = apply_dedup(
        cards,
        stored,
        dedup_request_hash(client, config),
        keep_apart=(
            None
            if config.publish.publish_mentions
            else lambda card: mentions_participant(card, words)
        ),
    )
    if not applied.ran:
        why = (
            f"dedup undone for {', '.join(applied.reset)}"
            if applied.reset
            else "`sarafan dedup` has not run"
        )
        notices.append(f"note: {why}; publishing the cards unmerged")
    if applied.stale:
        topics = len(topic_cards(dedup_inputs(cards)[0]))
        missing = (
            f"dedup results are missing, unfinished or out of date for {len(applied.stale)} of "
            f"{topics} topics ({', '.join(applied.stale)})"
        )
        if not partial:
            raise SarafanError(
                f"{missing}: the cards, topics, model or portion size changed since "
                f"`sarafan dedup run`; run it again, or `{partial_command}` to publish "
                "those topics unmerged"
            )
        notices.append(f"warning: {missing}; publishing them unmerged (--partial)")
    return applied.cards, applied


def publish_workspace(  # noqa: PLR0913 - publication destination, options and callback
    workspace: Workspace,
    *,
    to_dir: Path | None,
    url: str,
    password: str | None,
    timeout: float | None,
    selection: Selection,
    partial: bool,
    partial_command: str,
    on_prepared: Callable[[Publication], None],
) -> tuple[PublishReport, Selection]:
    config = workspace.config
    if to_dir is None and selection.limit is None:
        selection = Selection(only=selection.only, limit=config.publish.documents_per_run)
    with workspace.open_store() as store, ExitStack() as stack:
        prepared = publication(store, workspace, partial=partial, partial_command=partial_command)
        on_prepared(prepared)
        publisher: Publisher
        if to_dir is not None:
            publisher = FilePublisher(to_dir, config.chat.id)
        else:
            client = stack.enter_context(OpenNotebookClient(url, password=password))
            publisher = OpenNotebookPublisher(
                client,
                store,
                notebook=config.publish.notebook,
                description=config.description,
                waiter=Waiter(timeout=timeout or config.publish.embed_timeout),
            )
        report = publisher.publish(prepared.documents.documents, selection)
    return report, selection
