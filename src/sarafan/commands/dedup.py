"""Commands for experimental card deduplication."""

from pathlib import Path
from typing import Annotated

import typer

from sarafan.cards import request_hash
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
from sarafan.config import ChatConfig
from sarafan.dedup import (
    DEFAULT_SAMPLE_GROUPS,
    RECHECK_CAP,
    DedupRun,
    Verdicts,
    batches,
    compare_portions,
    dedup_inputs,
    grouping_request,
    reset_topics,
    run_dedup,
    topic_cards,
)
from sarafan.dedup import SAMPLE_FILE_NAME as DEDUP_SAMPLE_FILE
from sarafan.dedup import write_sample as write_dedup_sample
from sarafan.errors import SarafanError
from sarafan.llm.client import BudgetExceeded, LLMClient
from sarafan.llm.factory import make_client
from sarafan.llm.providers import ProviderError
from sarafan.models import Card
from sarafan.pipeline import read_cards
from sarafan.stages import require_cards, require_windows
from sarafan.storage import Store
from sarafan.text import chat_script
from sarafan.workspace import Workspace

app = typer.Typer(
    no_args_is_help=True,
    help="Experimental: group and merge repeated cards. Publishing uses merges only when enabled.",
)


DedupTopicArg = Annotated[str | None, typer.Option(help="Exact title of a single card topic.")]


@app.command("run")
def dedup_run(
    export: ExportPath,
    topic: DedupTopicArg = None,
    dry_run: DryRun = False,
    budget: Budget = None,
    replay: Replay = None,
) -> None:
    """Group repeated cards and merge each group, resuming saved work."""
    _run_dedup(export, topic, None, 0, dry_run=dry_run, budget=budget, replay=replay)


@app.command("sample")
def dedup_sample(  # noqa: PLR0913, PLR0917 - Typer maps parameters to options
    export: ExportPath,
    count: Annotated[
        int, typer.Option(min=1, help="How many groups to merge.")
    ] = DEFAULT_SAMPLE_GROUPS,
    seed: Annotated[int, typer.Option(help="Seed of the sample.")] = 0,
    topic: DedupTopicArg = None,
    dry_run: DryRun = False,
    budget: Budget = None,
    replay: Replay = None,
) -> None:
    """Merge a random sample of groups and write it for review."""
    _run_dedup(export, topic, count, seed, dry_run=dry_run, budget=budget, replay=replay)


@app.command("reset")
def dedup_reset(export: ExportPath, topic: DedupTopicArg = None) -> None:
    """Forget merge results. Original cards and cached model answers are kept."""
    workspace = open_cli_workspace(export)
    with workspace.open_store() as store:
        forgotten = reset_topics(store, None if topic is None else [topic])
    typer.echo(f"forgot dedup results of {forgotten} topics")
    if workspace.config.publish.use_dedup:
        scope = "the original cards" if topic is None else f"the original cards of {topic!r}"
        typer.echo(f"publish uses {scope} until the next `sarafan dedup run`")
    else:
        typer.echo("publish uses original cards because [publish] use_dedup = false")


@app.command("compare")
def dedup_compare(  # noqa: PLR0913, PLR0917 - Typer maps parameters to options
    export: ExportPath,
    topic: DedupTopicArg = None,
    sizes: Annotated[str, typer.Option(help="Two portion sizes separated by a comma.")] = "400,100",
    dry_run: DryRun = False,
    budget: Budget = None,
    replay: Replay = None,
) -> None:
    """Compare two portion sizes for one card topic and cache the answers."""
    if topic is None:
        raise fail("compare needs --topic")
    portions = _portion_sizes(sizes)
    workspace = open_cli_workspace(export)
    try:
        with workspace.open_store() as store:
            client, cards = _dedup_client(
                store, workspace, dry_run=dry_run, budget=budget, replay=replay
            )
            found = topic_cards(dedup_inputs(cards)[0]).get(topic, [])
            script = chat_script(store.load_messages())
            _compare(
                client, workspace.config, found, topic, portions, dry_run=dry_run, script=script
            )
    except KeyboardInterrupt as exc:
        raise interrupted("groups") from exc
    except (BudgetExceeded, ProviderError) as exc:
        raise fail(f"{exc}; finished answers are kept, {RESUME_HINT}") from exc


def _dedup_client(
    store: Store, workspace: Workspace, *, dry_run: bool, budget: float | None, replay: Path | None
) -> tuple[LLMClient, list[Card]]:
    upstream = require_windows(workspace, store)
    config = workspace.config
    client = make_client(
        store,
        config.llm,
        stage="dedup",
        mode="replay" if replay or dry_run else "live",
        budget=budget,
        replay_file=replay,
    )
    client.on_interrupt = finishing
    request = request_hash(client, config)
    require_cards(store, upstream, request)
    state = read_cards(store, request)
    units = len(state.units)
    if state.current < units:
        typer.echo(
            f"warning: {units - state.current} of {units} windows have no current cards; "
            "run `sarafan cards` first, or their cards are missing here",
            err=True,
        )
    cards = state.cards
    if not cards:
        raise SarafanError("no cards; run `sarafan cards` first")
    return client, cards


def _run_dedup(  # noqa: PLR0913 - the options of a full or sampled dedup run
    export: Path,
    topic: str | None,
    sample: int | None,
    seed: int,
    *,
    dry_run: bool,
    budget: float | None,
    replay: Path | None,
) -> None:
    workspace = open_cli_workspace(export)
    try:
        with workspace.open_store() as store:
            client, cards = _dedup_client(
                store, workspace, dry_run=dry_run, budget=budget, replay=replay
            )
            run = run_dedup(
                store,
                client,
                workspace.config,
                cards,
                sample=sample,
                seed=seed,
                dry_run=dry_run,
                topic=topic,
                progress=ProgressLine,
            )
    except KeyboardInterrupt as exc:
        raise interrupted("groups") from exc
    except (BudgetExceeded, ProviderError) as exc:
        raise fail(f"{exc}; finished answers are kept, {RESUME_HINT}") from exc
    _echo_dedup(run, client.summary.cost)
    if dry_run:
        return
    if sample is not None:
        path = workspace.state_dir / DEDUP_SAMPLE_FILE
        write_dedup_sample(path, run)
        typer.echo(f"wrote {len(run.samples)} groups to {path}")
    if run.stopped:
        raise fail(f"stopped early, finished answers are kept: {run.stopped}; {RESUME_HINT}")
    if not workspace.config.publish.use_dedup:
        typer.echo("publish will leave these cards unmerged because [publish] use_dedup = false")


def _portion_sizes(value: str) -> tuple[int, int]:
    try:
        first, second = (int(part) for part in value.split(","))
    except ValueError as exc:
        raise fail(f"--sizes takes two portion sizes such as 400,100, not {value!r}") from exc
    if min(first, second) < 2:  # noqa: PLR2004 - a portion holds two cards at least
        raise fail("portion sizes must be at least 2")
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
            "of a joined group); their cards are published as they are. Run `sarafan dedup run` "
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
