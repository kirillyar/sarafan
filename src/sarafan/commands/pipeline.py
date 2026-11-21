"""Chat setup, extraction and the full pipeline command."""

import sqlite3
from pathlib import Path
from typing import Annotated

import typer

from sarafan.cards import PROMPT_KEY as CARDS_PROMPT_KEY
from sarafan.cards import SAMPLE_FILE_NAME as CARDS_SAMPLE_FILE
from sarafan.cards import write_sample as write_cards_sample
from sarafan.commands.common import (
    RESUME_HINT,
    Budget,
    DryRun,
    ExportPath,
    ProgressLine,
    Replay,
    fail,
    finishing,
    interrupted,
    open_cli_workspace,
)
from sarafan.commands.publish import publish_and_report
from sarafan.commands.stats import echo_overlap_counts, echo_prefilter_stats
from sarafan.dedup import PROMPT_VERSION as DEDUP_PROMPT_VERSION
from sarafan.errors import SarafanError
from sarafan.llm.client import BudgetExceeded
from sarafan.llm.factory import make_client
from sarafan.llm.providers import ProviderError
from sarafan.pipeline import CardExtraction, extract_workspace_cards
from sarafan.prefilter import prefilter_stats, run_prefilter
from sarafan.stages import require_prefilter, require_windows
from sarafan.text import TEXT_FIELDS
from sarafan.tokens import CARD_TOKEN_LIMIT, chunk_counter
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
from sarafan.windows import WindowEvaluation, WindowParams, evaluate_windows, run_windows
from sarafan.workspace import Workspace, config_path_for, init_workspace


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
        raise fail(str(exc)) from exc
    typer.echo(f"wrote {config_path_for(workspace.export)}")


def prefilter(export: ExportPath) -> None:
    """Store new messages of the export and drop those without content."""
    _show_prefilter(open_cli_workspace(export))


def _show_prefilter(workspace: Workspace) -> None:
    try:
        result = run_prefilter(workspace)
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    typer.echo(
        f"new messages: {result.messages}, new service/other: {result.skipped}, "
        f"already processed: {result.already_processed}"
    )
    with workspace.open_store() as store:
        echo_prefilter_stats(prefilter_stats(store, workspace.config.bots))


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
    _show_windows(open_cli_workspace(export), evaluate_only=evaluate_only)


def _show_windows(workspace: Workspace, *, evaluate_only: bool = False) -> None:
    params = WindowParams.from_config(workspace.config)
    try:
        with workspace.open_store() as store:
            require_prefilter(workspace, store)
            if evaluate_only:
                _echo_window_evaluation(evaluate_windows(store.load_messages(), params))
                return
            result = run_windows(store, params)
    except SarafanError as exc:
        raise fail(str(exc)) from exc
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
        raise fail("--min-topics must not exceed --max-topics")
    workspace = open_cli_workspace(export)
    config = workspace.config
    try:
        with workspace.open_store() as store:
            require_windows(workspace, store)
            client = make_client(
                store,
                config.llm,
                stage="topics",
                mode="replay" if replay or dry_run else "live",
                budget=budget,
                replay_file=replay,
            )
            client.on_interrupt = finishing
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
        raise fail(f"{exc}; finished portions are kept, {RESUME_HINT}") from exc
    except KeyboardInterrupt as exc:
        raise interrupted("portions") from exc
    except SarafanError as exc:
        raise fail(str(exc)) from exc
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
        raise fail(f"--sample-percent must be a percentage such as 1%, not {value!r}") from exc
    if not 0 < share <= 1:
        raise fail("--sample-percent must be above 0% and at most 100%")
    return share


def cards(  # noqa: PLR0913, PLR0917 - Typer maps each parameter to an option
    export: ExportPath,
    sample: Annotated[
        str | None,
        typer.Option(
            "--sample-percent",
            help="Only a seeded random share of the units, e.g. 1%; writes them with their "
            "cards to .sarafan/ for review (real text, local only).",
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed of the --sample-percent choice.")] = 0,
    dry_run: DryRun = False,
    budget: Budget = None,
    replay: Replay = None,
) -> None:
    """Extract opinion cards from windows with an LLM."""
    share = _sample_share(sample)
    _show_cards(
        open_cli_workspace(export),
        share=share,
        seed=seed,
        dry_run=dry_run,
        budget=budget,
        replay=replay,
    )


def _show_cards(  # noqa: PLR0913 - extraction options
    workspace: Workspace,
    *,
    share: float | None = None,
    seed: int = 0,
    dry_run: bool = False,
    budget: float | None = None,
    replay: Path | None = None,
) -> None:
    try:
        extraction = extract_workspace_cards(
            workspace,
            sample=share,
            seed=seed,
            dry_run=dry_run,
            budget=budget,
            replay=replay,
            progress=ProgressLine("cards: windows"),
            on_interrupt=finishing,
        )
    except KeyboardInterrupt as exc:
        raise interrupted("windows") from exc
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    _echo_cards(extraction, workspace.state_dir)


def _echo_cards(extraction: CardExtraction, state_dir: Path) -> None:
    run, summary = extraction.run, extraction.summary
    typer.echo(f"windows: {run.selected} of {run.units} selected, {run.reused} unchanged")
    if run.estimated_cost is not None:
        typer.echo(f"estimated cost: ${run.estimated_cost:.4f} (nothing sent)")
        echo_overlap_counts(extraction.overlaps)
        if run.sampling:
            _echo_projection(run.estimated_cost, run.selected - run.reused, run.units)
        return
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
    typer.echo(f"cards after merging overlaps: {extraction.merged_count}")
    echo_overlap_counts(extraction.overlaps)
    if run.sampling:
        _echo_projection(summary.cost, run.extracted, run.units)
        path = state_dir / CARDS_SAMPLE_FILE
        if run.samples:
            write_cards_sample(path, run)
            typer.echo(f"wrote {path}")
        else:
            typer.echo(f"no windows with a result, {path} left as it was")
    if run.stopped:
        raise fail(f"stopped early, finished windows are kept: {run.stopped}; {RESUME_HINT}")


def prune(
    export: ExportPath,
    apply: Annotated[bool, typer.Option(help="Delete the reported rows.")] = False,
) -> None:
    """Preview obsolete extraction results and unreachable cached answers."""
    workspace = open_cli_workspace(export)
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
        raise fail(str(exc)) from exc
    typer.echo("pruned obsolete rows" if apply else "preview only; use --apply to delete")


def run(
    export: ExportPath,
    budget: Budget = None,
    to_dir: Annotated[
        Path | None, typer.Option(help="Write documents to this folder instead of open-notebook.")
    ] = None,
) -> None:
    """Run prefilter, windows, cards and publish. Pause for card topics or a budget."""
    workspace = open_cli_workspace(export)
    _show_prefilter(workspace)
    _show_windows(workspace)
    if not workspace.config.topics:
        typer.echo("add card topics to sarafan.toml or run `sarafan topics` for a proposal")
        return
    if budget is None:
        typer.echo("pass --budget to allow card extraction and continue to publish")
        return
    _show_cards(workspace, budget=budget)
    publish_and_report(workspace, to_dir=to_dir)


def _echo_projection(cost: float, sent: int, units: int) -> None:
    """The cost of a full run from the cost of the units sent (or priced) now."""
    if sent:
        typer.echo(f"projected full run: ${cost / sent * units:.2f}")
    else:
        typer.echo("projected full run: unknown, every selected unit was already done")
