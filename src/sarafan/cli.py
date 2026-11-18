"""Command-line entry point.

Every command takes the path to a Telegram export (`result.json`); the
workspace (`sarafan.toml` and `.sarafan/`) lives next to it.
"""

import time
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

from sarafan.cards import (
    CARD_TOKEN_LIMIT,
    TEXT_FIELDS,
    extract_cards,
    merged_cards,
    request_hash,
)
from sarafan.cards import PROMPT_VERSION as CARDS_PROMPT_VERSION
from sarafan.cards import SAMPLE_FILE_NAME as CARDS_SAMPLE_FILE
from sarafan.cards import write_sample as write_cards_sample
from sarafan.config import LLMSettings
from sarafan.episodes import (
    AssemblyParams,
    Evaluation,
    episode_stats,
    evaluate,
    run_episodes,
    write_sample,
)
from sarafan.errors import SarafanError
from sarafan.llm.check import run_check
from sarafan.llm.client import BudgetExceeded
from sarafan.llm.factory import make_client
from sarafan.llm.providers import ProviderError
from sarafan.prefilter import (
    FEW_WORDS,
    PrefilterStats,
    TopicCount,
    prefilter_stats,
    run_prefilter,
    topic_stats,
)
from sarafan.storage import Store
from sarafan.topics import (
    DEFAULT_MAX_TOPICS,
    DEFAULT_MIN_TOPICS,
    DEFAULT_SAMPLE,
    PROPOSAL_FILE_NAME,
    propose_topics,
    write_proposal,
)
from sarafan.units import UnitKind, load_units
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


def _not_implemented(command: str, export: Path) -> None:
    _open(export)
    typer.echo(f"sarafan {command}: not implemented yet", err=True)
    raise typer.Exit(code=1)


@app.command()
def init(
    export: ExportPath,
    from_config: Annotated[
        Path | None,
        typer.Option(
            "--from",
            help="Copy topics, notebook, description and Misc title from another sarafan.toml.",
        ),
    ] = None,
    username: Annotated[
        str | None,
        typer.Option(help="Public username of the chat, for message links."),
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
def episodes(
    export: ExportPath,
    sample: Annotated[
        int | None,
        typer.Option(
            help="Also write this many random episodes with their text to .sarafan/ "
            "for review (real text, local only).",
            min=1,
        ),
    ] = None,
    evaluate_only: Annotated[
        bool,
        typer.Option(
            "--evaluate",
            help="Measure the current settings with hidden reply links; store nothing.",
        ),
    ] = False,
) -> None:
    """Assemble discussion episodes from the kept messages."""
    if evaluate_only and sample is not None:
        raise _fail("--evaluate and --sample cannot be combined")
    workspace = _open(export)
    with workspace.open_store() as store:
        if not store.load_pseudonyms():
            raise _fail("no messages stored; run `sarafan prefilter` first")
        if evaluate_only:
            params = AssemblyParams.from_config(workspace.config)
            _echo_evaluation(evaluate(store.load_messages(), params))
            return
    result = run_episodes(workspace)
    typer.echo(
        f"episodes: {result.total} (new {result.new}, changed {result.changed}, "
        f"unchanged {result.unchanged}, removed {result.removed})"
    )
    if sample is not None:
        typer.echo(f"wrote {write_sample(workspace, sample)}")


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
    with workspace.open_store() as store:
        if not store.load_pseudonyms():
            raise _fail("no messages stored; run `sarafan prefilter` first")
        if evaluate_only:
            _echo_window_evaluation(evaluate_windows(store.load_messages(), params))
            return
        result = run_windows(store, params)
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
    sample: Annotated[int, typer.Option(help="Episodes to read.", min=1)] = DEFAULT_SAMPLE,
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
    """Propose a topic list from a sample of episodes (never edits sarafan.toml)."""
    if min_topics > max_topics:
        raise _fail("--min-topics must not exceed --max-topics")
    workspace = _open(export)
    config = workspace.config
    try:
        with workspace.open_store() as store:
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
                misc_title=config.misc_title,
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
    """Extract opinion cards from windows (or episodes) with an LLM."""
    share = _sample_share(sample)
    workspace = _open(export)
    config = workspace.config
    try:
        with workspace.open_store() as store:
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
                progress=ProgressLine(f"cards: {config.unit}"),
            )
            merged = len(merged_cards(store, config.unit, request_hash(client, config)))
    except KeyboardInterrupt as exc:
        raise _interrupted(config.unit) from exc
    except SarafanError as exc:
        raise _fail(str(exc)) from exc
    unit = config.unit
    typer.echo(f"{unit}: {run.selected} of {run.units} selected, {run.reused} unchanged")
    if run.estimated_cost is not None:
        typer.echo(f"estimated cost: ${run.estimated_cost:.4f} (nothing sent)")
        if share is not None:
            _echo_projection(run.estimated_cost, run.selected - run.reused, run.units)
        return
    summary = client.summary
    u = summary.usage
    typer.echo(
        f"sent: {run.extracted} {unit}, {summary.requests} requests (cached {summary.cache_hits}), "
        f"tokens in {u.input + u.cache_read + u.cache_write} (cache read {u.cache_read}), "
        f"out {u.output}, cost ${summary.cost:.4f}"
    )
    done = run.with_cards + run.empty + run.failed
    skip = run.empty / done if done else 0.0
    typer.echo(
        f"with cards: {run.with_cards}, without: {run.empty} ({skip:.0%}), failed: {run.failed}"
    )
    typer.echo(
        f"card candidates: {run.candidates}, over {CARD_TOKEN_LIMIT} tokens: {run.over_limit}, "
        f"anchored in context (dropped): {run.rejections.context_anchor}"
    )
    per_unit = run.candidates / done if done else 0.0
    languages = ", ".join(f"{name} {run.wrong_language[name]}" for name in TEXT_FIELDS)
    typer.echo(
        f"cards per {unit[:-1]}: {per_unit:.1f}; wrong language: {languages}; "
        f"pairs relying on the same messages: {run.overlapping}"
    )
    if summary.invalid_kinds:
        kinds = ", ".join(f"{k} {n}" for k, n in summary.invalid_kinds.most_common())
        typer.echo(f"invalid answers (asked again): {kinds}")
    typer.echo(f"cards after merging overlaps: {merged}")
    if share is not None:
        _echo_projection(summary.cost, run.extracted, run.units)
        path = workspace.state_dir / CARDS_SAMPLE_FILE
        if run.samples:
            write_cards_sample(path, run)
            typer.echo(f"wrote {path}")
        else:
            typer.echo(f"no {unit} with a result, {path} left as it was")
    if run.stopped:
        raise _fail(f"stopped early, finished {unit} are kept: {run.stopped}; {RESUME_HINT}")


@app.command()
def publish(export: ExportPath) -> None:
    """Build per-topic documents and upload them to open-notebook."""
    _not_implemented("publish", export)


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
        typer.echo("topics (messages, kept)")
        for count in topic_stats(store):
            typer.echo(f"  {_topic_label(count)}: {count.messages}, {count.kept}")
        stats = episode_stats(store)
        typer.echo("episodes")
        typer.echo(f"  episodes: {stats.episodes}, messages in them: {stats.messages}")
        typer.echo(f"  single-message share: {stats.single_share:.1%}")
        typer.echo("  sizes (messages: episodes)")
        for label, episodes_of_size in stats.sizes.items():
            typer.echo(f"    {label}: {episodes_of_size}")
        _echo_window_totals(store)
        _echo_card_totals(store, workspace.config.unit)
        _echo_llm_totals(store)


def _echo_projection(cost: float, sent: int, units: int) -> None:
    """The cost of a full run from the cost of the units sent (or priced) now."""
    if sent:
        typer.echo(f"projected full run: ${cost / sent * units:.2f}")
    else:
        typer.echo("projected full run: unknown, every selected unit was already done")


def _echo_card_totals(store: Store, unit: UnitKind) -> None:
    results = store.load_unit_results(unit, CARDS_PROMPT_VERSION)
    statuses = Counter(r.status for r in results.values())
    candidates = store.load_candidates(unit, CARDS_PROMPT_VERSION)
    over = sum(c.tokens > CARD_TOKEN_LIMIT for c in candidates)
    typer.echo(f"cards (from {unit}, prompt v{CARDS_PROMPT_VERSION})")
    typer.echo(
        f"  {unit} done: {len(results)}, with cards: {statuses['cards']}, "
        f"without: {statuses['empty']}, failed: {statuses['failed']}"
    )
    typer.echo(f"  candidates: {len(candidates)}, over {CARD_TOKEN_LIMIT} tokens: {over}")
    try:
        current = {u.unit_id: u.content_hash for u in load_units(store, unit)}
    except SarafanError:  # no units built
        current = {}
    stale = sum(current.get(r.unit_id) != r.content_hash for r in results.values())
    typer.echo(f"  out of date by content: {stale}")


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


def _echo_evaluation(result: Evaluation) -> None:
    summary = result.summary
    typer.echo("evaluation (nothing stored)")
    typer.echo(
        f"  hidden replies in their target's episode: {result.hidden_share:.1%} "
        f"({result.hidden_joined} of {result.hidden})"
    )
    typer.echo(
        f"  visible replies separated from their target: {result.separated_share:.1%} "
        f"({result.visible_separated} of {result.visible})"
    )
    typer.echo(f"  episodes: {summary.episodes}, single-message share: {summary.single_share:.1%}")
    typer.echo(f"  largest episode before the size cut: {result.largest_draft} messages")
    typer.echo("  sizes (messages: episodes)")
    for label, episodes_of_size in summary.sizes.items():
        typer.echo(f"    {label}: {episodes_of_size}")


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
