"""Command-line entry point.

Every command takes the path to a Telegram export (`result.json`); the
workspace (`sarafan.toml` and `.sarafan/`) lives next to it.
"""

import contextlib
import datetime as dt
import os
import sqlite3
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

from sarafan.cards import (
    CARD_TOKEN_LIMIT,
    TEXT_FIELDS,
    card_tokens,
    chat_script,
    current_card_groups,
    current_units,
    extract_cards,
    merged_cards,
    request_hash,
)
from sarafan.cards import PROMPT_KEY as CARDS_PROMPT_KEY
from sarafan.cards import PROMPT_VERSION as CARDS_PROMPT_VERSION
from sarafan.cards import SAMPLE_FILE_NAME as CARDS_SAMPLE_FILE
from sarafan.cards import write_sample as write_cards_sample
from sarafan.config import ChatConfig, LLMSettings
from sarafan.dedup import (
    DEFAULT_SAMPLE_GROUPS,
    RECHECK_CAP,
    Applied,
    DedupRun,
    Verdicts,
    apply_dedup,
    batches,
    compare_portions,
    dedup_inputs,
    grouping_request,
    reset_topics,
    run_dedup,
    topic_cards,
)
from sarafan.dedup import PROMPT_VERSION as DEDUP_PROMPT_VERSION
from sarafan.dedup import SAMPLE_FILE_NAME as DEDUP_SAMPLE_FILE
from sarafan.dedup import request_hash as dedup_request_hash
from sarafan.dedup import write_sample as write_dedup_sample
from sarafan.documents import (
    Author,
    Documents,
    build_documents,
    mentions_participant,
    participant_pattern,
)
from sarafan.errors import SarafanError
from sarafan.evals import (
    CACHE_FILE,
    DEDUP_RESULTS_FILE,
    RECORD_RUNS,
    RESULTS_FILE,
    EvalRun,
    better_direction,
    dedup_record,
    incomplete_of,
    load_results,
    mean_and_spread,
    metrics_of,
    record_runs,
    regressions,
    result_record,
    run_public_eval,
    save_results,
)
from sarafan.llm.check import run_check
from sarafan.llm.client import BudgetExceeded, LLMClient
from sarafan.llm.factory import make_client, offline_provider
from sarafan.llm.providers import ProviderError
from sarafan.models import Card
from sarafan.opennotebook import DEFAULT_URL, OpenNotebookClient
from sarafan.prefilter import (
    FEW_WORDS,
    PrefilterStats,
    TopicCount,
    prefilter_stats,
    run_prefilter,
    topic_stats,
)
from sarafan.private_eval import (
    MARKS_FILE,
    QUESTIONS_FILE,
    TOPS,
    Totals,
    keep_marks,
    load_questions,
    read_results,
    run_private_eval,
    totals,
)
from sarafan.private_eval import (
    RESULTS_FILE as PRIVATE_RESULTS_FILE,
)
from sarafan.publish import (
    FilePublisher,
    OpenNotebookPublisher,
    Publisher,
    PublishReport,
    Selection,
    Waiter,
    run_notebook_check,
)
from sarafan.review import (
    DEFAULT_REVIEW_SIZE,
    ReviewKind,
    read_review,
    review_items,
    review_path,
    write_review,
)
from sarafan.stages import fingerprint as stage_fingerprint
from sarafan.stages import require_cards, require_prefilter, require_windows
from sarafan.storage import Store
from sarafan.tokens import chunk_counter
from sarafan.topics import (
    DEFAULT_MAX_TOPICS,
    DEFAULT_MIN_TOPICS,
    DEFAULT_SAMPLE,
    MERGE_PROMPT_VERSION,
    PORTION_PROMPT_VERSION,
    PROPOSAL_FILE_NAME,
    propose_topics,
    write_proposal,
)
from sarafan.units import load_units
from sarafan.windows import WindowEvaluation, WindowParams, evaluate_windows, run_windows
from sarafan.workspace import Workspace, config_path_for, init_workspace, open_workspace

app = typer.Typer(
    name="sarafan",
    help="Turn a Telegram chat export into searchable knowledge documents.",
    no_args_is_help=True,
)

ExportPath = Annotated[
    Path,
    typer.Argument(help="Path to the Telegram export (result.json)."),
]


PROGRESS_SECONDS = 15.0
RESUME_HINT = "run the same command again to continue"


class ProgressLine:
    """Requests done of the total and the cost so far, on stderr, now and then."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.last = time.monotonic()

    def __call__(self, done: int, total: int, cost: float) -> None:
        now = time.monotonic()
        if now - self.last >= PROGRESS_SECONDS:
            self.last = now
            typer.echo(f"{self.label}: {done}/{total} done, ${cost:.4f} so far", err=True)


def _finishing(in_flight: int) -> None:
    typer.echo(f"finishing {in_flight} requests in flight; Ctrl-C again to quit", err=True)


def _interrupted(what: str) -> typer.Exit:
    """Ctrl-C: the answers of requests in flight are already kept."""
    typer.echo(f"interrupted; finished {what} are kept, {RESUME_HINT}", err=True)
    return typer.Exit(130)


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=1)


def _open(export: Path) -> Workspace:
    try:
        workspace = open_workspace(export)
        workspace.open_store().close()
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    return workspace


@app.command()
def init(
    export: ExportPath,
    from_config: Annotated[
        Path | None,
        typer.Option(
            "--from",
            help="Copy card topics, notebook, description, Misc title, language and LLM settings.",
        ),
    ] = None,
    username: Annotated[
        str | None,
        typer.Option(
            help="Public username of the chat, for message links that open for everyone "
            "(without it, links open only for members; a public channel needs it)."
        ),
    ] = None,
    notebook: Annotated[
        str | None,
        typer.Option(help="open-notebook notebook name [default: chat name]."),
    ] = None,
    description: Annotated[
        str | None,
        typer.Option(help="Short description of the chat subject."),
    ] = None,
) -> None:
    """Create sarafan.toml next to the export."""
    try:
        workspace = init_workspace(
            export,
            username=username,
            notebook=notebook,
            description=description,
            from_config=from_config,
        )
        workspace.open_store().close()
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"wrote {config_path_for(workspace.export)}")


@app.command()
def prefilter(export: ExportPath) -> None:
    """Store new messages of the export and drop those without content."""
    workspace = _open(export)
    try:
        result = run_prefilter(workspace)
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(
        f"new messages: {result.messages}, new service/other: {result.skipped}, "
        f"already processed: {result.already_processed}"
    )
    with workspace.open_store() as store:
        _echo_prefilter_stats(prefilter_stats(store, workspace.config.bots))


@app.command()
def windows(
    export: ExportPath,
    evaluate_only: Annotated[
        bool,
        typer.Option(
            "--evaluate",
            help="Measure the current settings with hidden reply links; store nothing.",
        ),
    ] = False,
) -> None:
    """Cut kept messages into overlapping windows for the card model."""
    workspace = _open(export)
    params = WindowParams.from_config(workspace.config)
    try:
        with workspace.open_store() as store:
            require_prefilter(workspace, store)
            if evaluate_only:
                _echo_window_evaluation(evaluate_windows(store.load_messages(), params))
                return
            result = run_windows(store, params)
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(
        f"windows: {result.total} (new {result.new}, changed {result.changed}, "
        f"unchanged {result.unchanged}, removed {result.removed})"
    )


def _echo_window_evaluation(result: WindowEvaluation) -> None:
    typer.echo("evaluation (nothing stored)")
    typer.echo(
        f"  replies whose target is in the window or its context: {result.covered_share:.1%} "
        f"({result.covered} of {result.replies})"
    )
    typer.echo(
        f"  hidden-link replies whose target is inside the window: {result.hidden_share:.1%} "
        f"({result.hidden_inside} of {result.hidden})"
    )
    typer.echo(f"  windows: {result.windows}, input tokens to send: {result.tokens}")
    typer.echo(f"  overlap factor: {result.overlap:.2f}")
    typer.echo(
        f"  context messages cut by the cap: {result.context_cut} "
        f"in {result.windows_capped} windows"
    )


DryRun = Annotated[
    bool, typer.Option("--dry-run", help="Estimate the cost without calling the model.")
]
Budget = Annotated[
    float | None,
    typer.Option(
        help="Spend at most this many USD: no request starts unless its worst case fits; "
        "finished answers are kept."
    ),
]
Replay = Annotated[
    Path | None,
    typer.Option(help="Answer only from this cache file and fail on a miss (for CI)."),
]


@app.command()
def topics(  # noqa: PLR0913, PLR0917 - Typer maps each parameter to an option
    export: ExportPath,
    sample: Annotated[int, typer.Option(help="Windows to read.", min=1)] = DEFAULT_SAMPLE,
    min_topics: Annotated[int, typer.Option(help="Smallest list size.", min=1)] = (
        DEFAULT_MIN_TOPICS
    ),
    max_topics: Annotated[int, typer.Option(help="Largest list size.", min=1)] = (
        DEFAULT_MAX_TOPICS
    ),
    dry_run: DryRun = False,
    budget: Budget = None,
    replay: Replay = None,
) -> None:
    """Propose a topic list from a sample of windows (never edits sarafan.toml)."""
    if min_topics > max_topics:
        raise _fail("--min-topics must not exceed --max-topics")
    workspace = _open(export)
    config = workspace.config
    try:
        with workspace.open_store() as store:
            require_windows(workspace, store)
            client = make_client(
                store,
                config.llm,
                stage="topics",
                mode="replay" if replay else "live",
                budget=budget,
                replay_file=replay,
            )
            client.on_interrupt = _finishing
            result = propose_topics(
                store,
                client,
                description=config.description,
                existing=config.topics,
                misc_title=config.publish.misc_title,
                language=config.language,
                sample_size=sample,
                min_topics=min_topics,
                max_topics=max_topics,
                dry_run=dry_run,
                progress=ProgressLine("topics: portions"),
            )
    except (BudgetExceeded, ProviderError) as exc:
        raise _fail(f"{exc}; finished portions are kept, {RESUME_HINT}") from exc
    except KeyboardInterrupt as exc:
        raise _interrupted("portions") from exc
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"sample: {result.sample} windows in {result.portions} portions")
    if result.estimated_cost is not None:
        typer.echo(f"estimated cost: ${result.estimated_cost:.4f} (nothing sent)")
        return
    summary = client.summary
    typer.echo(
        f"requests: {summary.requests} (cached {summary.cache_hits}), cost ${summary.cost:.4f}"
    )
    for titles, into in result.merged:
        typer.echo(f"merge: {', '.join(titles)} -> {into}")
    typer.echo(f"topics ({len(result.topics)}):")
    for topic in result.topics:
        mark = "+" if topic.title in result.added else " "
        typer.echo(f" {mark} {topic.title}: {topic.description}")
    path = workspace.root / PROPOSAL_FILE_NAME
    write_proposal(path, result)
    typer.echo(f"wrote {path}; copy what you accept into sarafan.toml")


def _sample_share(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        share = float(value.removesuffix("%")) / 100
    except ValueError as exc:
        raise _fail(f"--sample must be a percentage such as 1%, not {value!r}") from exc
    if not 0 < share <= 1:
        raise _fail("--sample must be above 0% and at most 100%")
    return share


@app.command()
def cards(  # noqa: PLR0913, PLR0917 - Typer maps each parameter to an option
    export: ExportPath,
    sample: Annotated[
        str | None,
        typer.Option(
            help="Only a seeded random share of the units, e.g. 1%; writes them with their "
            "cards to .sarafan/ for review (real text, local only)."
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed of the --sample choice.")] = 0,
    dry_run: DryRun = False,
    budget: Budget = None,
    replay: Replay = None,
) -> None:
    """Extract opinion cards from windows with an LLM."""
    share = _sample_share(sample)
    workspace = _open(export)
    config = workspace.config
    try:
        with workspace.open_store() as store:
            require_windows(workspace, store)
            client = make_client(
                store,
                config.llm,
                stage="cards",
                mode="replay" if replay else "live",
                budget=budget,
                replay_file=replay,
            )
            client.on_interrupt = _finishing
            run = extract_cards(
                store,
                client,
                config,
                sample=share,
                seed=seed,
                dry_run=dry_run,
                progress=ProgressLine("cards: windows"),
            )
            groups = current_card_groups(store, request_hash(client, config))
    except KeyboardInterrupt as exc:
        raise _interrupted("windows") from exc
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"windows: {run.selected} of {run.units} selected, {run.reused} unchanged")
    if run.estimated_cost is not None:
        typer.echo(f"estimated cost: ${run.estimated_cost:.4f} (nothing sent)")
        if share is not None:
            _echo_projection(run.estimated_cost, run.selected - run.reused, run.units)
        return
    summary = client.summary
    u = summary.usage
    typer.echo(
        f"sent: {run.extracted} windows, {summary.requests} requests "
        f"(cached {summary.cache_hits}), "
        f"tokens in {u.input + u.cache_read + u.cache_write} (cache read {u.cache_read}), "
        f"out {u.output}, cost ${summary.cost:.4f}"
    )
    done = run.with_cards + run.empty + run.failed
    skip = run.empty / done if done else 0.0
    typer.echo(
        f"with cards: {run.with_cards}, without: {run.empty} ({skip:.0%}), failed: {run.failed}"
    )
    typer.echo(
        f"card candidates: {run.candidates}, over {CARD_TOKEN_LIMIT} tokens "
        f"({chunk_counter().name}): {run.over_limit}, "
        f"anchored in context (dropped): {run.rejections.context_anchor}"
    )
    per_unit = run.candidates / done if done else 0.0
    languages = ", ".join(f"{name} {run.wrong_language[name]}" for name in TEXT_FIELDS)
    typer.echo(
        f"cards per window: {per_unit:.1f}; wrong language: {languages}; "
        f"pairs relying on the same messages: {run.overlapping}"
    )
    if summary.invalid_kinds:
        kinds = ", ".join(f"{k} {n}" for k, n in summary.invalid_kinds.most_common())
        typer.echo(f"invalid answers (asked again): {kinds}")
    dropped = sum(len(group) - 1 for group in groups)
    typer.echo(f"cards after merging overlaps: {len(groups)} (dropped {dropped} duplicates)")
    if share is not None:
        _echo_projection(summary.cost, run.extracted, run.units)
        path = workspace.state_dir / CARDS_SAMPLE_FILE
        if run.samples:
            write_cards_sample(path, run)
            typer.echo(f"wrote {path}")
        else:
            typer.echo(f"no windows with a result, {path} left as it was")
    if run.stopped:
        raise _fail(f"stopped early, finished windows are kept: {run.stopped}; {RESUME_HINT}")


@app.command()
def publish(  # noqa: PLR0913, PLR0917 - Typer maps each parameter to an option
    export: ExportPath,
    to_dir: Annotated[
        Path | None,
        typer.Option(
            "--to-dir",
            help="Write the documents as files to this folder instead of open-notebook.",
        ),
    ] = None,
    url: Annotated[
        str,
        typer.Option(envvar="OPEN_NOTEBOOK_URL", help="open-notebook address."),
    ] = DEFAULT_URL,
    timeout: Annotated[
        float | None,
        typer.Option(
            help="Seconds to wait for one document to be embedded "
            "(default: [publish] embed_timeout in sarafan.toml).",
            min=1,
        ),
    ] = None,
    only: Annotated[
        str | None,
        typer.Option(
            help="Publish only documents whose title contains this text (any case); "
            "leave all others as they are."
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            help="Upload at most this many changed documents, smallest first "
            "(default: [publish] documents_per_run for open-notebook); run again to continue.",
            min=1,
        ),
    ] = None,
    partial: Annotated[
        bool,
        typer.Option(
            "--partial",
            help="Publish although some units have no current cards (documents shrink and "
            "sources of topics left empty are deleted).",
        ),
    ] = False,
) -> None:
    """Build per-topic documents and publish them to open-notebook (or to files).

    Only changed documents are published again; sources of documents that no
    longer exist are deleted, but only sources sarafan created itself, and
    only by a run after which every current document is published. If
    embedding fails or stalls (a quota, say), the run stops and the next one
    continues.
    The password, if open-notebook has one, comes from OPEN_NOTEBOOK_PASSWORD.
    """
    workspace = _open(export)
    config = workspace.config
    if to_dir is None and limit is None:
        limit = config.publish.documents_per_run
    selection = Selection(only=only, limit=limit)
    try:
        with workspace.open_store() as store, contextlib.ExitStack() as stack:
            built = _documents(store, workspace, partial=partial)
            publisher: Publisher
            if to_dir is not None:
                publisher = FilePublisher(to_dir, config.chat.id)
            else:
                password = os.environ.get("OPEN_NOTEBOOK_PASSWORD") or None
                client = stack.enter_context(OpenNotebookClient(url, password=password))
                publisher = OpenNotebookPublisher(
                    client,
                    store,
                    notebook=config.publish.notebook,
                    description=config.description,
                    waiter=Waiter(timeout=timeout or config.publish.embed_timeout),
                )
            report = publisher.publish(built.documents, selection)
            if report.complete and not report.stopped:
                inputs = stage_fingerprint(
                    store.load_stage_input("cards"),
                    config.publish.model_dump(),
                    str(to_dir.resolve()) if to_dir is not None else url,
                    [(doc.key, doc.content_hash) for doc in built.documents],
                )
                store.save_stage_input("publish", inputs)
    except KeyboardInterrupt as exc:
        typer.echo(
            "interrupted; published documents are kept, a half-published one is deleted "
            f"by the next run; {RESUME_HINT}",
            err=True,
        )
        raise typer.Exit(130) from exc
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    for warning in report.warnings:
        typer.echo(f"warning: {warning}", err=True)
    target = str(to_dir) if to_dir is not None else f"notebook {config.publish.notebook!r} at {url}"
    _echo_publish_report(report, target, only=only, limit=limit)


def _echo_publish_report(
    report: PublishReport, target: str, *, only: str | None, limit: int | None
) -> None:
    done = len(report.created) + len(report.replaced)
    typer.echo(
        f"published to {target}: {len(report.created)} new, {len(report.replaced)} changed, "
        f"{len(report.unchanged)} unchanged, {report.removed} removed"
    )
    for title in [*report.created, *report.replaced]:
        typer.echo(f"  {title}")
    for name in report.removed_documents:
        typer.echo(f"  removed: {name}")
    if report.outside:
        typer.echo(f"left as they are: {report.outside} documents outside --only {only!r}")
    if report.held:
        typer.echo(
            f"kept for now: {len(report.held)} documents that no longer exist; the first run "
            "after which every current document is published removes them"
        )
    if report.waiting:
        typer.echo(
            f"still being embedded from an earlier run: {len(report.waiting)} documents, "
            "not uploaded again; run the same command again later"
        )
    if report.cleaned or report.adopted:
        typer.echo(
            f"unfinished sources of earlier runs: {report.cleaned} deleted, "
            f"{report.adopted} found fully embedded and kept"
        )
    if report.stopped:
        raise _fail(
            f"stopped, embedding failed or timed out: {report.stopped}. "
            f"Published {done} documents, {len(report.left)} left. "
            "If the embedding provider has a quota or rate limit, it may be used up: run the "
            "same command again later. A slow embedding needs a larger --timeout; a document "
            "that fails every time can be passed by with --only."
        )
    if report.left:
        typer.echo(
            f"{len(report.left)} changed documents left (limit {limit}): run the same command "
            "again to continue"
        )


def _current_cards(store: Store, config: ChatConfig) -> tuple[list[Card], int, int, int]:
    """Merged cards of units with a current result: (cards, units, current, failed)."""
    client = make_client(store, config.llm, stage="publish", provider=offline_provider(config.llm))
    return _cards_of(store, config, request_hash(client, config))


def _cards_of(
    store: Store, config: ChatConfig, fingerprint: str
) -> tuple[list[Card], int, int, int]:
    units = load_units(store)
    current = current_units(store, fingerprint)
    results = store.load_unit_results("windows", CARDS_PROMPT_KEY)
    failed = sum(results[u.unit_id].status == "failed" for u in current)
    cards = [c.card for c in merged_cards(store, fingerprint)]
    return cards, len(units), len(current), failed


def _documents(store: Store, workspace: Workspace, *, partial: bool) -> Documents:
    """The documents of the current cards, with warnings about what is left out."""
    config = workspace.config
    upstream = require_windows(workspace, store)
    client = make_client(store, config.llm, stage="publish", provider=offline_provider(config.llm))
    request = request_hash(client, config)
    require_cards(store, upstream, request)
    extracted, units, current, failed = _cards_of(store, config, request)
    if current < units:
        missing = f"{units - current} of {units} windows have no current cards"
        if not partial:
            # Publishing a subset would shrink every document and delete
            # the sources of topics that end up empty.
            raise SarafanError(
                f"{missing} (changed topics, model or messages since `sarafan cards`); "
                "run `sarafan cards` first, or pass --partial to publish what there is"
            )
        typer.echo(f"warning: {missing}; publishing the rest (--partial)", err=True)
    if failed:
        typer.echo(
            f"warning: {failed} windows failed in `sarafan cards`; run it again to include them",
            err=True,
        )
    cards = _deduplicated(store, config, extracted, partial=partial).cards
    pseudonyms = store.load_pseudonyms()
    authors = None
    if config.publish.publish_authors:
        names = {p.key: p.name for p in pseudonyms}
        authors = {
            m.message_id: Author(m.from_id, names.get(m.from_id)) for m in store.load_messages()
        }
    built = build_documents(
        cards,
        config,
        generated_at=dt.datetime.now(dt.UTC),
        pseudonyms=pseudonyms,
        authors=authors,
    )
    if not built.documents:
        raise SarafanError("no cards to publish; run `sarafan cards` first")
    if built.named:
        typer.echo(f"warning: {built.named} cards name a participant and are left out", err=True)
    if built.mentioning:
        typer.echo(
            f"warning: cards mentioning a participant: {len(built.mentioning)} "
            f"({', '.join(built.mentioning)}); "
            + (
                "published (publish_mentions = true)"
                if workspace.config.publish.publish_mentions
                else "left out; set publish_mentions = true in sarafan.toml to include them"
            ),
            err=True,
        )
    typer.echo(
        f"documents: {len(built.documents)} from {sum(d.cards for d in built.documents)} cards"
        + (f", {built.over_limit} cards over {CARD_TOKEN_LIMIT} tokens" if built.over_limit else "")
        + (
            f", {built.people_trimmed} People lines shortened or left out to keep cards "
            "in one chunk"
            if built.people_trimmed
            else ""
        )
        + f" (tokens counted {built.counter})"
    )
    return built


def _deduplicated(store: Store, config: ChatConfig, cards: list[Card], *, partial: bool) -> Applied:
    """Merged cards in place of their originals where `sarafan dedup` results are current.

    Only with `use_dedup = true` (experimental); otherwise the cards as they are.
    """
    if not config.publish.use_dedup:
        if store.load_dedup():
            typer.echo(
                "note: dedup results are not used (use_dedup = false in sarafan.toml)", err=True
            )
        return Applied(cards=cards, ran=False)
    client = make_client(store, config.llm, stage="publish", provider=offline_provider(config.llm))
    pattern = (
        None if config.publish.publish_mentions else participant_pattern(store.load_pseudonyms())
    )
    applied = apply_dedup(
        cards,
        store.load_dedup(),
        dedup_request_hash(client, config),
        keep_apart=lambda card: mentions_participant(card, pattern),
    )
    if not applied.ran:
        why = (
            f"dedup undone for {', '.join(applied.reset)}"
            if applied.reset
            else "`sarafan dedup` has not run"
        )
        typer.echo(f"note: {why}; publishing the cards unmerged", err=True)
        return applied
    if applied.stale:
        topics = len(topic_cards(cards))
        missing = (
            f"dedup results are missing, unfinished or out of date for {len(applied.stale)} of "
            f"{topics} topics ({', '.join(applied.stale)})"
        )
        if not partial:
            raise SarafanError(
                f"{missing}: the cards, topics, model or portion size changed since "
                "`sarafan dedup`; run `sarafan dedup`, or pass --partial to publish those "
                "topics unmerged"
            )
        typer.echo(f"warning: {missing}; publishing them unmerged (--partial)", err=True)
    if applied.failed:
        typer.echo(
            f"warning: {applied.failed} groups failed in `sarafan dedup` and are published "
            "unmerged; run it again to retry them",
            err=True,
        )
    if applied.kept_apart:
        typer.echo(
            f"warning: {applied.kept_apart} merged cards mention a participant; their cards "
            "are published unmerged (each is checked on its own)",
            err=True,
        )
    typer.echo(
        f"dedup: {applied.merged} merged cards in place of {applied.replaced}"
        + (f"; undone for {', '.join(applied.reset)}" if applied.reset else "")
    )
    return applied


@app.command()
def dedup(  # noqa: PLR0913, PLR0917 - Typer maps each parameter to an option
    export: ExportPath,
    sample: Annotated[
        int | None,
        typer.Option(
            help="Group every topic but merge only this many seeded groups; writes them with "
            f"their cards to .sarafan/{DEDUP_SAMPLE_FILE} for review (real text, local only). "
            f"Typical: {DEFAULT_SAMPLE_GROUPS}.",
            min=1,
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed of the --sample choice.")] = 0,
    reset: Annotated[
        bool,
        typer.Option(
            "--reset",
            help="Forget the dedup results (of --topic only, if given); publishing then uses "
            "the original cards. Nothing is sent.",
        ),
    ] = False,
    topic: Annotated[
        str | None,
        typer.Option(
            help="Only this topic (its exact title): group and merge it, or --reset or "
            "--compare it; the other topics are left as they are."
        ),
    ] = None,
    compare: Annotated[
        str | None,
        typer.Option(
            help="Counts only: group --topic at two portion sizes, e.g. 400,100, and show "
            "what each found that the other missed. Stores nothing but the answers.",
        ),
    ] = None,
    dry_run: DryRun = False,
    budget: Budget = None,
    replay: Replay = None,
) -> None:
    """Experimental: merge cards that say the same thing (a question asked again) into one.

    Not part of the standard pipeline: `publish` uses the merged cards only
    with `use_dedup = true` in sarafan.toml.

    Works inside each topic: the model groups the cards asking the same
    question, then writes one card per group. Original cards stay stored;
    `--reset` undoes the merges.
    """
    workspace = _open(export)
    config = workspace.config
    sizes = _portion_sizes(compare) if compare is not None else None
    if sizes is not None and topic is None:
        raise _fail("--compare needs --topic")
    try:
        with workspace.open_store() as store:
            if reset:
                forgotten = reset_topics(store, None if topic is None else [topic])
                typer.echo(
                    f"forgot dedup results of {forgotten} topics; publish uses "
                    + (
                        "the original cards"
                        if topic is None
                        else f"the original cards of {topic!r}"
                    )
                    + " until the next `sarafan dedup`"
                )
                return
            upstream = require_windows(workspace, store)
            client = make_client(
                store,
                config.llm,
                stage="dedup",
                mode="replay" if replay else "live",
                budget=budget,
                replay_file=replay,
            )
            client.on_interrupt = _finishing
            request = request_hash(client, config)
            require_cards(store, upstream, request)
            cards, units, current, _ = _cards_of(store, config, request)
            if current < units:
                typer.echo(
                    f"warning: {units - current} of {units} windows have no current "
                    "cards; run `sarafan cards` first, or their cards are missing here",
                    err=True,
                )
            if not cards:
                raise SarafanError("no cards; run `sarafan cards` first")
            if sizes is not None:
                assert topic is not None
                script = chat_script(store.load_messages())
                eligible, _ = dedup_inputs(cards)
                found = topic_cards(eligible).get(topic, [])
                _compare(client, config, found, topic, sizes, dry_run=dry_run, script=script)
                return
            run = run_dedup(
                store,
                client,
                config,
                cards,
                sample=sample,
                seed=seed,
                dry_run=dry_run,
                topic=topic,
                progress=ProgressLine,
            )
    except KeyboardInterrupt as exc:
        raise _interrupted("groups") from exc
    except (BudgetExceeded, ProviderError) as exc:
        raise _fail(f"{exc}; finished answers are kept, {RESUME_HINT}") from exc
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    _echo_dedup(run, client.summary.cost)
    if dry_run:
        return
    if sample is not None:
        path = workspace.state_dir / DEDUP_SAMPLE_FILE
        write_dedup_sample(path, run)
        typer.echo(f"wrote {len(run.samples)} groups to {path}")
    if run.stopped:
        raise _fail(f"stopped early, finished answers are kept: {run.stopped}; {RESUME_HINT}")


def _portion_sizes(value: str) -> tuple[int, int]:
    try:
        first, second = (int(part) for part in value.split(","))
    except ValueError as exc:
        raise _fail(f"--compare takes two portion sizes such as 400,100, not {value!r}") from exc
    if min(first, second) < 2:  # noqa: PLR2004 - a portion holds two cards at least
        raise _fail("portion sizes must be at least 2")
    return first, second


def _compare(  # noqa: PLR0913 - the comparison and how to run it
    client: LLMClient,
    config: ChatConfig,
    cards: list[Card],
    topic: str,
    sizes: tuple[int, int],
    *,
    dry_run: bool,
    script: str | None,
) -> None:
    if len(cards) < 2:  # noqa: PLR2004 - nothing to group
        raise SarafanError(f"topic {topic!r} has fewer than two current cards")
    if dry_run:
        cost = sum(
            client.estimate_all(
                [
                    (grouping_request(config, batch), client.key("", "dedup-compare"))
                    for batch in batches(cards, size)
                ]
            )
            for size in sizes
        )
        typer.echo(f"estimated cost: ${cost:.4f} before rechecks and merges (nothing sent)")
        return
    result = compare_portions(client, config, cards, sizes, script=script, progress=ProgressLine)
    typer.echo(f"topic: {len(cards)} cards")
    for n in (0, 1):
        typer.echo(
            f"portion size {result.sizes[n]}: {result.requests[n]} requests, "
            f"{result.groups[n]} groups, {result.grouped_cards[n]} grouped cards, "
            f"{result.pairs[n]} pairs, {result.only[n]} pairs the other size missed, "
            f"largest recheck {result.largest_recheck[n]} cards, "
            f"{result.capped[n]} groups above {RECHECK_CAP} split back"
        )
        _echo_verdicts(f"  merge step at {result.sizes[n]}", result.verdicts[n])
        v = result.verdicts[n]
        after = len(cards) - v.grouped_cards + v.left_apart + v.merged_cards
        typer.echo(f"  cards before -> after: {len(cards)} -> {after}")
    typer.echo(
        f"merged pairs: {len(result.verdicts[0].merged_pairs)} at {result.sizes[0]}, "
        f"{len(result.verdicts[1].merged_pairs)} at {result.sizes[1]}, "
        f"{result.shared_merged_pairs} shared"
    )
    summary = client.summary
    typer.echo(
        f"requests: {summary.requests} (cached {summary.cache_hits}), cost ${summary.cost:.4f}"
    )


def _echo_dedup(run: DedupRun, cost: float) -> None:
    typer.echo(
        f"topics: {run.topics}, unchanged {run.reused}, grouped {run.grouped}"
        + (
            f", failed {len(run.failed_topics)} ({', '.join(run.failed_topics)})"
            if run.failed_topics
            else ""
        )
    )
    if run.estimated_cost is not None:
        typer.echo(
            f"estimated cost: ${run.estimated_cost:.4f} for grouping and known groups, about "
            f"${run.projected_cost or 0:.4f} more for merging topics not grouped yet if "
            "a fifth of their cards repeat, before rechecks (nothing sent)"
        )
        return
    typer.echo(
        f"grouping requests: {run.grouping_requests}; groups merged: sent {run.merges_sent}, "
        f"merged {run.merged_groups}, kept apart {run.kept_groups}, failed {run.failed_groups}; "
        f"cost ${cost:.4f}"
    )
    if run.largest_recheck:
        typer.echo(
            f"largest joined group grouped again in one request: {run.largest_recheck} cards"
        )
    if run.capped:
        typer.echo(
            f"joined groups above {RECHECK_CAP} cards, split back into the groups the "
            f"requests returned: {run.capped}"
        )
    if run.rechecked:
        typer.echo(f"rechecks that failed before, tried again: {run.rechecked}")
    if run.still_failing:
        typer.echo(
            f"warning: {run.still_failing} groups still failing (their merge, or the recheck "
            "of a joined group); their cards are published as they are; run `sarafan dedup` "
            "again to retry them",
            err=True,
        )
    _echo_verdicts("merge step", run.verdicts)
    if run.sample_verdicts is not None:
        _echo_verdicts("merge step on the sample", run.sample_verdicts)
    if not run.counts:
        return
    typer.echo("per topic: cards before -> after (groups, merged cards from cards, failed)")
    for c in run.counts:
        typer.echo(
            f"  {c.topic}: {c.before} -> {c.after} ({c.groups}, {c.merged} from {c.replaced}, "
            f"{c.failed})"
        )
    before = sum(c.before for c in run.counts)
    after = sum(c.after for c in run.counts)
    typer.echo(f"total: {before} -> {after} cards in {len(run.counts)} current topics")


def _echo_verdicts(label: str, v: Verdicts) -> None:
    typer.echo(
        f"{label}: {v.groups} groups answered: merged whole {v.whole}, split {v.split}, "
        f"kept apart {v.kept}; {v.waiting} waiting or failing; of {v.grouped_cards} grouped "
        f"cards {v.left_apart} left apart, the rest in {v.merged_cards} merged cards"
    )


@app.command()
def stats(export: ExportPath) -> None:
    """Show counts for each pipeline stage."""
    workspace = _open(export)
    with workspace.open_store() as store:
        prefiltered = prefilter_stats(store, workspace.config.bots)
        if prefiltered.total == 0 and store.load_pseudonyms():
            # Messages were stored before, so a schema upgrade cleared them.
            typer.echo("hint: no messages stored; run `sarafan prefilter` again", err=True)
        typer.echo("prefilter")
        _echo_prefilter_stats(prefiltered, indent="  ")
        typer.echo("forum topics (messages, kept)")
        for count in topic_stats(store):
            typer.echo(f"  {_topic_label(count)}: {count.messages}, {count.kept}")
        _echo_window_totals(store)
        _echo_card_totals(store)
        _echo_mentions(store, workspace.config)
        _echo_dedup_totals(store, workspace.config)
        _echo_llm_totals(store)


@app.command()
def prune(
    export: ExportPath,
    apply: Annotated[bool, typer.Option(help="Delete the reported rows.")] = False,
) -> None:
    """Preview obsolete extraction results and unreachable cached answers."""
    workspace = _open(export)
    other_prompts = (
        PORTION_PROMPT_VERSION,
        MERGE_PROMPT_VERSION,
        f"dedup-group-v{DEDUP_PROMPT_VERSION}",
        f"dedup-merge-v{DEDUP_PROMPT_VERSION}",
    )
    try:
        with (
            workspace.open_store() as store,
            store.prune(CARDS_PROMPT_KEY, other_prompts, apply=apply) as counts,
        ):
            typer.echo("rows eligible for pruning:")
            for table, count in counts.items():
                typer.echo(f"  {table}: {count}")
    except (SarafanError, sqlite3.Error) as exc:
        raise _fail(str(exc)) from exc
    typer.echo("pruned obsolete rows" if apply else "preview only; use --apply to delete")


@app.command()
def run(
    export: ExportPath,
    budget: Budget = None,
    to_dir: Annotated[
        Path | None, typer.Option(help="Write documents to this folder instead of open-notebook.")
    ] = None,
) -> None:
    """Run prefilter, windows, cards and publish. Pause for card topics or a budget."""
    workspace = _open(export)
    prefilter(export)
    windows(export)
    if not workspace.config.topics:
        typer.echo("add card topics to sarafan.toml or run `sarafan topics` for a proposal")
        return
    if budget is None:
        typer.echo("pass --budget to allow card extraction and continue to publish")
        return
    cards(export, budget=budget)
    publish(export, to_dir=to_dir, url=os.environ.get("OPEN_NOTEBOOK_URL") or DEFAULT_URL)


def _echo_projection(cost: float, sent: int, units: int) -> None:
    """The cost of a full run from the cost of the units sent (or priced) now."""
    if sent:
        typer.echo(f"projected full run: ${cost / sent * units:.2f}")
    else:
        typer.echo("projected full run: unknown, every selected unit was already done")


def _echo_card_totals(store: Store) -> None:
    results = store.load_unit_results("windows", CARDS_PROMPT_KEY)
    statuses = Counter(r.status for r in results.values())
    candidates = store.load_candidates("windows", CARDS_PROMPT_KEY)
    over = sum(card_tokens(c.card) > CARD_TOKEN_LIMIT for c in candidates)
    typer.echo(f"cards (from windows, prompt v{CARDS_PROMPT_VERSION})")
    typer.echo(
        f"  windows done: {len(results)}, with cards: {statuses['cards']}, "
        f"without: {statuses['empty']}, failed: {statuses['failed']}"
    )
    typer.echo(
        f"  candidates: {len(candidates)}, over {CARD_TOKEN_LIMIT} tokens: {over} "
        f"(counted {chunk_counter().name})"
    )
    try:
        current = {u.unit_id: u.content_hash for u in load_units(store)}
    except SarafanError:  # no units built
        current = {}
    stale = sum(current.get(r.unit_id) != r.content_hash for r in results.values())
    typer.echo(f"  out of date by content: {stale}")


def _echo_mentions(store: Store, config: ChatConfig) -> None:
    try:
        cards = _current_cards(store, config)[0]
    except SarafanError:  # no units built
        cards = []
    pattern = participant_pattern(store.load_pseudonyms())
    mentioning = [card.card_id for card in cards if mentions_participant(card, pattern)]
    typer.echo(f"  current cards: {len(cards)}, mentioning a participant: {len(mentioning)}")
    if mentioning:
        typer.echo(f"    {', '.join(mentioning)}")


def _echo_dedup_totals(store: Store, config: ChatConfig) -> None:
    """Only when `sarafan dedup` (experimental) left results."""
    stored = store.load_dedup()
    if not stored:
        return
    try:
        cards = _current_cards(store, config)[0]
    except SarafanError:  # no units built
        cards = []
    client = make_client(store, config.llm, stage="stats", provider=offline_provider(config.llm))
    applied = apply_dedup(cards, stored, dedup_request_hash(client, config))
    used = "used by publish" if config.publish.use_dedup else "not used (use_dedup = false)"
    typer.echo(f"dedup (experimental), {used}")
    typer.echo(
        f"  topics with results: {len(stored)}, missing or out of date: {len(applied.stale)}, "
        f"undone: {len(applied.reset)}, groups failing: {applied.failed}"
    )
    typer.echo(
        f"  merged cards: {applied.merged} in place of {applied.replaced}; "
        f"cards {len(cards)} -> {len(applied.cards)}"
    )


def _echo_window_totals(store: Store) -> None:
    stored = store.load_windows()
    streams = {w.stream for w in stored}
    typer.echo("windows")
    typer.echo(
        f"  windows: {len(stored)} in {len(streams)} streams, "
        f"input tokens: {sum(w.tokens for w in stored)}"
    )


def _echo_llm_totals(store: Store) -> None:
    totals = store.llm_totals()
    typer.echo("llm")
    typer.echo(f"  cached answers: {store.cached_answers()}")
    for row in totals:
        u = row.usage
        typer.echo(
            f"  {row.stage} ({row.model}): {row.requests} requests ({row.failed} failed), "
            f"tokens in {u.input}, out {u.output}, cache read {u.cache_read}, "
            f"cache write {u.cache_write}, ${row.cost:.4f}"
        )
    typer.echo(f"  total cost: ${sum(row.cost for row in totals):.4f}")
    for stage, kinds in store.invalid_kinds().items():
        listed = ", ".join(f"{kind} {count}" for kind, count in kinds.items())
        typer.echo(f"  invalid answers ({stage}): {listed}")


def _topic_label(count: TopicCount) -> str:
    """Topic titles are real chat content: local output only."""
    if count.status == "topic":
        return f"#{count.topic_id} {count.title}"
    return "no topic" if count.status == "none" else "unknown topic"


def _echo_prefilter_stats(stats: PrefilterStats, indent: str = "") -> None:
    """Print stage counts; bot candidates show real names (local output only)."""
    typer.echo(f"{indent}messages in: {stats.total}")
    typer.echo(f"{indent}kept: {stats.kept}")
    typer.echo(f"{indent}dropped: {sum(stats.dropped.values())}")
    for reason, count in stats.dropped.items():
        typer.echo(f"{indent}  {reason}: {count}")
    typer.echo(
        f"{indent}would drop (rule not applied), few words without replies "
        f"(<= {FEW_WORDS} words): {stats.few_words_unanswered}"
    )
    if stats.bot_candidates:
        typer.echo(f"{indent}bot candidates (add ids to `bots` in sarafan.toml):")
        for from_id, name, count in stats.bot_candidates:
            typer.echo(f"{indent}  {from_id}  {name}  {count} messages")


@app.command("llm-check")
def llm_check(
    export: Annotated[
        Path | None,
        typer.Argument(help="Export whose sarafan.toml [llm] settings to use [default: defaults]."),
    ] = None,
) -> None:
    """Send one tiny request twice to the real provider (costs a fraction of a cent)."""
    settings = _open(export).config.llm if export is not None else LLMSettings()
    try:
        results = run_check(settings)
    except Exception as exc:  # any SDK error: show it, not a traceback
        raise _fail(f"{type(exc).__name__}: {exc}") from exc
    typer.echo(f"model: {settings.model} ({settings.provider}, effort {settings.effort})")
    for number, result in enumerate(results, start=1):
        u = result.completion.usage
        status = "refused" if result.completion.refused else "valid" if result.valid else "invalid"
        typer.echo(
            f"call {number}: {status}, tokens in {u.input}, out {u.output}, "
            f"cache read {u.cache_read}, cache write {u.cache_write}, ${result.cost:.6f}"
        )
    cached = results[-1].completion.usage.cache_read > 0
    typer.echo(
        "prompt caching: works" if cached else "prompt caching: no cache read on the repeated call"
    )
    if not all(r.valid for r in results):
        raise typer.Exit(code=1)


@app.command("notebook-check")
def notebook_check(
    url: Annotated[
        str,
        typer.Option(envvar="OPEN_NOTEBOOK_URL", help="open-notebook address."),
    ] = DEFAULT_URL,
    timeout: Annotated[
        float,
        typer.Option(help="Seconds to wait for the test document to be embedded.", min=1),
    ] = 120.0,
) -> None:
    """Publish one tiny invented document to a new notebook, then delete both.

    Checks the whole publishing flow against a live open-notebook (spends a
    few embedding tokens). Touches nothing but what it creates.
    """
    password = os.environ.get("OPEN_NOTEBOOK_PASSWORD") or None
    try:
        with OpenNotebookClient(url, password=password) as client:
            check = run_notebook_check(client, Waiter(timeout=timeout))
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    for warning in check.warnings:
        typer.echo(f"warning: {warning}", err=True)
    typer.echo(
        f"open-notebook at {url}: uploaded, embedded ({check.chunks} chunks) and deleted "
        f"a test document in {check.seconds:.1f} s (notebook {check.notebook}, deleted)"
    )


# Evals on the synthetic chat

eval_app = typer.Typer(
    help="Evals: the public one on the synthetic chat, the private one on a real chat.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

EvalsDir = Annotated[
    Path,
    typer.Option("--dir", help="Folder with the committed answer cache and the recorded results."),
]


DedupResults = Annotated[
    bool,
    typer.Option("--dedup", help="The dedup prompt versions instead of the card ones."),
]


@eval_app.command("run")
def eval_run(  # noqa: PLR0913, PLR0917 - Typer maps each parameter to an option
    evals_dir: EvalsDir = Path("evals"),
    live: Annotated[
        bool,
        typer.Option(
            "--live",
            help="Ask the model for answers the cache lacks and record them (costs money).",
        ),
    ] = False,
    save: Annotated[
        bool,
        typer.Option(
            "--save", help="Record the results for the current prompt version instead of checking."
        ),
    ] = False,
    runs: Annotated[
        int | None,
        typer.Option(
            help=f"With --live --save: live runs to record (default {RECORD_RUNS}); the first "
            "is committed for replay, all give the mean and spread.",
            min=1,
        ),
    ] = None,
    budget: Budget = None,
    keep: Annotated[
        Path | None,
        typer.Option(help="Build the chat in this new folder and keep it, to look at the cards."),
    ] = None,
    shared_anchor: Annotated[
        bool, typer.Option(help="Use the two-question case and its separate recording.")
    ] = False,
) -> None:
    """Run the eval (from the committed answers by default) and check it against the record.

    Cards and dedup are recorded per their own prompt version, in their own
    results files.
    """
    if runs is not None and not (live and save):
        raise _fail("--runs is for recording, with --live --save")
    count = (runs or RECORD_RUNS) if live and save else 1
    if shared_anchor:
        evals_dir /= "shared-anchor"
    done = _eval_runs(
        evals_dir, count, live=live, budget=budget, keep=keep, shared_anchor=shared_anchor
    )
    stages = [
        ("cards", CARDS_PROMPT_VERSION, evals_dir / RESULTS_FILE, done[0].quality.metrics()),
        (
            "dedup",
            DEDUP_PROMPT_VERSION,
            evals_dir / DEDUP_RESULTS_FILE,
            done[0].dedup_quality.metrics(),
        ),
    ]
    recorded = {}
    for stage, version, path, _ in stages:
        results = load_results(path)
        if str(version) in results:
            recorded[stage] = metrics_of(results, version)
    _echo_eval(done, recorded.get("cards", {}), live=live)
    _echo_dedup_eval(done, recorded.get("dedup", {}))
    if save:
        records = {"cards": result_record(done), "dedup": dedup_record(done)}
        for stage, version, path, _ in stages:
            save_results(path, version, records[stage])
            typer.echo(f"saved the results of {stage} prompt v{version} to {path}")
        return
    failed = 0
    for stage, version, path, metrics in stages:
        if stage not in recorded:
            raise _fail(
                f"no recorded results for {stage} prompt v{version} in {path}; "
                "record them with `sarafan eval run --live --save`"
            )
        worse = regressions(recorded[stage], metrics)
        for name, old_value, new_value in worse:
            now = f"{new_value:.4f}" if new_value is not None else "none (a share of nothing)"
            typer.echo(f"worse: {stage} {name} {old_value:.4f} -> {now}", err=True)
        failed += len(worse)
    if failed:
        raise _fail(f"{failed} metrics are worse than recorded")
    typer.echo("no metric is worse than recorded")


def _eval_runs(  # noqa: PLR0913 - options of one eval or recording
    evals_dir: Path,
    count: int,
    *,
    live: bool,
    budget: float | None,
    keep: Path | None,
    shared_anchor: bool,
) -> list[EvalRun]:
    with contextlib.ExitStack() as stack:
        if keep is None:
            workdir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        elif keep.exists() and any(keep.iterdir()):
            raise _fail(f"{keep} is not empty")
        else:
            workdir = keep
        cache, progress = evals_dir / CACHE_FILE, ProgressLine("eval: windows")
        try:
            if count > 1:
                return record_runs(
                    workdir,
                    cache,
                    runs=count,
                    budget=budget,
                    progress=progress,
                    shared_anchor=shared_anchor,
                )
            return [
                run_public_eval(
                    workdir,
                    cache,
                    live=live,
                    budget=budget,
                    progress=progress,
                    shared_anchor=shared_anchor,
                )
            ]
        except KeyboardInterrupt as exc:
            raise _interrupted("answers") from exc
        except SarafanError as exc:
            fixture = " --shared-anchor" if shared_anchor else ""
            hint = (
                f"; run `sarafan eval run{fixture} --live` to record answers"
                if "replay" in str(exc)
                else ""
            )
            raise _fail(f"{exc}{hint}") from exc


def _echo_eval(done: list[EvalRun], before: dict[str, float], *, live: bool) -> None:
    run = done[0]
    quality, metrics = run.quality, run.quality.metrics()
    typer.echo(
        f"public eval: prompt v{CARDS_PROMPT_VERSION}, {run.model}, {quality.facts} facts, "
        f"{quality.units} windows, {quality.cards} merged cards"
    )
    if live:
        requests = sum(r.requests for r in done)
        cost = sum(r.cost for r in done)
        typer.echo(f"sent: {requests} requests in {len(done)} runs, cost ${cost:.4f}")
    _echo_metrics(before, metrics)
    cases = ", ".join(f"{c} {f}/{t}" for c, (f, t) in quality.found_by_case.items())
    typer.echo(f"found by case: {cases}")
    noise = ", ".join(f"{r} {n}" for r, n in quality.noise_by_role.items()) or "none"
    typer.echo(f"noise by role: {noise}")
    _echo_spread([r.quality.metrics() for r in done])


def _echo_dedup_eval(done: list[EvalRun], before: dict[str, float]) -> None:
    quality = done[0].dedup_quality
    typer.echo(
        f"dedup: prompt v{DEDUP_PROMPT_VERSION}, cards {quality.cards_before} -> "
        f"{quality.cards_after}, {quality.merged} merged cards from {quality.replaced}; "
        f"planted repeat pairs merged {quality.repeats_merged}/{quality.repeat_pairs}, "
        f"near misses merged {quality.near_merged}/{quality.near_pairs}"
    )
    _echo_metrics(before, quality.metrics())
    _echo_spread([r.dedup_quality.metrics() for r in done])


def _echo_metrics(before: dict[str, float], metrics: dict[str, float]) -> None:
    typer.echo(f"{'metric':<28}{'recorded':>10}{'now':>10}  better")
    for name in list(before | metrics):
        old = f"{before[name]:.4f}" if name in before else "-"
        new = f"{metrics[name]:.4f}" if name in metrics else "-"
        typer.echo(f"{name:<28}{old:>10}{new:>10}  {better_direction(name)}")


def _echo_spread(runs: list[dict[str, float]]) -> None:
    if len(runs) > 1:
        summary = mean_and_spread(runs)
        typer.echo(f"over {len(runs)} runs:")
        for name, value in summary.mean.items():
            typer.echo(f"{name:<28}mean {value:.4f}  spread {summary.spread[name]:.4f}")
        for name, present in summary.incomplete.items():
            typer.echo(f"{name:<28}incomplete: in {present} of {len(runs)} runs, no mean")


@eval_app.command("diff")
def eval_diff(
    old: Annotated[int, typer.Argument(help="Prompt version to compare from.")],
    new: Annotated[int, typer.Argument(help="Prompt version to compare to.")],
    evals_dir: EvalsDir = Path("evals"),
    dedup: DedupResults = False,
) -> None:
    """Compare the mean metrics of two prompt versions, against the spread of their runs."""
    results = load_results(evals_dir / (DEDUP_RESULTS_FILE if dedup else RESULTS_FILE))
    try:
        before, after = metrics_of(results, old, "mean"), metrics_of(results, new, "mean")
        spread = metrics_of(results, old, "spread")
        for name, value in metrics_of(results, new, "spread").items():
            spread[name] = max(spread.get(name, 0.0), value)
        incomplete = {
            name: version for version in (old, new) for name in incomplete_of(results, version)
        }
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(
        f"{'metric':<28}{'v' + str(old):>10}{'v' + str(new):>10}{'change':>10}{'spread':>10}"
    )
    worse = {name for name, _, _ in regressions(before, after)}
    for name in list(before | after | dict.fromkeys(incomplete, 0.0)):
        a, b = before.get(name), after.get(name)
        change = b - a if a is not None and b is not None else None
        width = spread.get(name, 0.0)
        if name in incomplete:
            mark = f"  incomplete in v{incomplete[name]}"
        elif change is not None and change and abs(change) <= width:
            mark = "  within spread"
        elif name in worse:
            mark = "  worse"
        else:
            mark = ""
        left = f"{a:.4f}" if a is not None else "-"
        right = f"{b:.4f}" if b is not None else "-"
        shown = f"{change:+.4f}" if change is not None else ""
        typer.echo(f"{name:<28}{left:>10}{right:>10}{shown:>10}{width:>10.4f}{mark}")
    typer.echo("spread: the larger range (max - min) of either version's runs")


@eval_app.command("table")
def eval_table(evals_dir: EvalsDir = Path("evals"), dedup: DedupResults = False) -> None:
    """Print the mean (and spread) of every prompt version as a Markdown table."""
    path = evals_dir / (DEDUP_RESULTS_FILE if dedup else RESULTS_FILE)
    results = load_results(path)
    if not results:
        raise _fail(f"no recorded results in {path}")
    versions = sorted(results, key=int)
    means = {v: metrics_of(results, int(v), "mean") for v in versions}
    spreads = {v: metrics_of(results, int(v), "spread") for v in versions}
    incomplete = {v: incomplete_of(results, int(v)) for v in versions}
    names = list(means[versions[-1]] | incomplete[versions[-1]])
    typer.echo("| Metric (better) | " + " | ".join(f"v{v}" for v in versions) + " |")
    typer.echo("|---|" + "---:|" * len(versions))
    for name in names:
        cells = [
            f"{means[v][name]:.3f} ({spreads[v].get(name, 0.0):.3f})"
            if name in means[v]
            else "incomplete"
            if name in incomplete[v]
            else "-"
            for v in versions
        ]
        typer.echo(f"| {name} ({better_direction(name)}) | " + " | ".join(cells) + " |")


# The private eval on a real chat

private_app = typer.Typer(
    help="The owner's questions on a real chat, asked of open-notebook search and marked "
    "by hand (real chat text, written to .sarafan/).",
    no_args_is_help=True,
)
eval_app.add_typer(private_app, name="private")


@private_app.command("run")
def private_run(
    export: ExportPath,
    questions: Annotated[
        Path | None,
        typer.Option(help=f"Questions file (default: {QUESTIONS_FILE} next to the export)."),
    ] = None,
    url: Annotated[
        str,
        typer.Option(envvar="OPEN_NOTEBOOK_URL", help="open-notebook address."),
    ] = DEFAULT_URL,
) -> None:
    """Ask every question of the chat's notebook and write the top results for marking.

    Marks made before are kept for results that come back; only new results
    need marking. The password, if open-notebook has one, comes from
    OPEN_NOTEBOOK_PASSWORD.
    """
    workspace = _open(export)
    password = os.environ.get("OPEN_NOTEBOOK_PASSWORD") or None
    try:
        asked = load_questions(questions or workspace.root / QUESTIONS_FILE)
        with OpenNotebookClient(url, password=password) as client:
            run = run_private_eval(
                client, workspace.config.publish.notebook, asked, workspace.state_dir
            )
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    path = workspace.state_dir / PRIVATE_RESULTS_FILE
    typer.echo(
        f"wrote {run.results} results of {len(asked)} questions from notebook "
        f"{run.notebook!r} to {path}; {run.reused} marked before"
    )
    _echo_private_totals(run.totals)


@private_app.command("totals")
def private_totals(export: ExportPath) -> None:
    """Store the marks of the results file and count the questions found."""
    workspace = _open(export)
    try:
        marked, marks = read_results(workspace.state_dir / PRIVATE_RESULTS_FILE)
        keep_marks(workspace.state_dir / MARKS_FILE, marks)
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    _echo_private_totals(totals(marked))


def _echo_private_totals(result: Totals) -> None:
    found = ", ".join(f"top {top} {result.found[top]}" for top in TOPS)
    typer.echo(
        f"{result.questions} questions: found within {found}; not found {result.not_found}; "
        f"waiting for marks {result.unmarked}"
    )


# Manual samples

review_app = typer.Typer(
    help="Manual samples the owner marks by hand (real chat text, written to .sarafan/).",
    no_args_is_help=True,
)
app.add_typer(review_app, name="review")

ReviewKindArg = Annotated[
    ReviewKind,
    typer.Argument(
        help="cards (faithful? noise?), losses (units without cards: anything lost?) "
        "or merges (cards merged from overlapping units: wrongly?)."
    ),
]


@review_app.command("write")
def review_write(
    export: ExportPath,
    kind: ReviewKindArg,
    size: Annotated[int, typer.Option(help="Items in the sample.", min=1)] = DEFAULT_REVIEW_SIZE,
    seed: Annotated[int, typer.Option(help="Seed of the random choice.")] = 0,
    force: Annotated[
        bool, typer.Option("--force", help="Replace a sample that already exists (and its marks).")
    ] = False,
) -> None:
    """Write a sample of the current cards to .sarafan/ for the owner to mark."""
    workspace = _open(export)
    config = workspace.config
    path = review_path(workspace.state_dir, kind)
    if path.exists() and not force:
        raise _fail(f"{path} exists and may hold marks; pass --force to replace it")
    try:
        with workspace.open_store() as store:
            # The client only fingerprints the request; nothing is sent.
            client = make_client(store, config.llm, stage="cards", mode="replay")
            fingerprint = request_hash(client, config)
            items = review_items(store, fingerprint, kind, size=size, seed=seed)
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    if not items:
        raise _fail(f"nothing to sample for {kind}; run `sarafan cards` first")
    write_review(path, kind, items)
    typer.echo(f"wrote {len(items)} items to {path}")


@review_app.command("totals")
def review_totals(export: ExportPath, kind: ReviewKindArg) -> None:
    """Count the owner's marks in a written sample."""
    workspace = _open(export)
    path = review_path(workspace.state_dir, kind)
    try:
        totals = read_review(path, kind)
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"{path}: {totals.items} items")
    for name, counts in totals.marks.items():
        marked = counts["yes"] + counts["no"]
        share = f", {counts['yes'] / marked:.0%} yes of marked" if marked else ""
        typer.echo(
            f"{name}: yes {counts['yes']}, no {counts['no']}, unmarked {counts['unmarked']}{share}"
        )
