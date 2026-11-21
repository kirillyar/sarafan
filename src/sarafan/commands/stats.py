"""Format the stored and current state of a chat for the terminal."""

import typer

from sarafan.cards import PROMPT_VERSION as CARDS_PROMPT_VERSION
from sarafan.cards import OverlapCounts
from sarafan.commands.common import ExportPath, limited_ids, open_cli_workspace
from sarafan.config import ChatConfig
from sarafan.prefilter import PrefilterStats, TopicCount
from sarafan.stats import CardStats, DedupStats, Stats, collect_stats
from sarafan.text import FEW_WORDS
from sarafan.tokens import CARD_TOKEN_LIMIT, chunk_counter


def stats(export: ExportPath) -> None:
    """Show counts for each pipeline stage."""
    workspace = open_cli_workspace(export)
    with workspace.open_store() as store:
        report = collect_stats(store, workspace.config)
    if report.needs_reingest:
        typer.echo("hint: no messages stored; run `sarafan prefilter` again", err=True)
    typer.echo("prefilter")
    echo_prefilter_stats(report.prefilter, indent="  ")
    typer.echo("forum topics (messages, kept)")
    for topic in report.topics:
        typer.echo(f"  {_topic_label(topic)}: {topic.messages}, {topic.kept}")
    typer.echo("windows")
    typer.echo(
        f"  windows: {report.windows} in {report.streams} streams, "
        f"input tokens: {report.window_tokens}"
    )
    _echo_card_totals(report.cards)
    if report.dedup is not None:
        _echo_dedup_totals(report.dedup, report.cards.current_cards, workspace.config)
    _echo_llm_totals(report)


def _echo_card_totals(cards: CardStats) -> None:
    statuses = cards.stored_statuses
    typer.echo(f"cards (from windows, prompt v{CARDS_PROMPT_VERSION})")
    typer.echo(
        f"  windows done: {statuses.total()}, with cards: {statuses['cards']}, "
        f"without: {statuses['empty']}, failed: {statuses['failed']}"
    )
    typer.echo(
        f"  candidates: {cards.stored_candidates}, over {CARD_TOKEN_LIMIT} tokens: "
        f"{cards.over_token_limit} (counted {chunk_counter().name})"
    )
    typer.echo(f"  out of date by content: {cards.stale_by_content}")
    typer.echo(
        f"  current cards: {cards.current_cards}, mentioning a participant: {len(cards.mentioning)}"
    )
    echo_overlap_counts(cards.overlaps, indent="  ")
    if cards.mentioning:
        typer.echo(f"    {limited_ids(cards.mentioning)}")


def echo_overlap_counts(counts: OverlapCounts, *, indent: str = "") -> None:
    typer.echo(
        f"{indent}anchors with multiple cards: {counts.multiple_anchors}, "
        f"cross-window duplicates dropped: {counts.duplicates_dropped}"
    )


def _echo_dedup_totals(dedup: DedupStats, current_cards: int, config: ChatConfig) -> None:
    used = "used by publish" if config.publish.use_dedup else "not used (use_dedup = false)"
    typer.echo(f"dedup (experimental), {used}")
    typer.echo(
        f"  topics with results: {dedup.topics}, missing or out of date: {dedup.stale}, "
        f"undone: {dedup.reset}, groups failing: {dedup.failed}"
    )
    typer.echo(
        f"  merged cards: {dedup.merged} in place of {dedup.replaced}; "
        f"cards {current_cards} -> {dedup.cards_after}"
    )


def _echo_llm_totals(report: Stats) -> None:
    totals = report.llm
    typer.echo("llm")
    typer.echo(f"  cached answers: {report.cached_answers}")
    for row in totals:
        u = row.usage
        typer.echo(
            f"  {row.stage} ({row.model}): {row.requests} requests ({row.failed} failed), "
            f"tokens in {u.input}, out {u.output}, cache read {u.cache_read}, "
            f"cache write {u.cache_write}, ${row.cost:.4f}"
        )
        if row.estimated_requests:
            typer.echo(
                f"    requests without reported usage: {row.estimated_requests}"
                " (cost includes their budget upper bounds)"
            )
    typer.echo(f"  total cost: ${sum(row.cost for row in totals):.4f}")
    for stage, kinds in report.invalid_kinds.items():
        listed = ", ".join(f"{kind} {count}" for kind, count in kinds.items())
        typer.echo(f"  invalid answers ({stage}): {listed}")


def _topic_label(count: TopicCount) -> str:
    """Topic titles are real chat content: local output only."""
    if count.status == "topic":
        return f"#{count.topic_id} {count.title}"
    return "no topic" if count.status == "none" else "unknown topic"


def echo_prefilter_stats(stats: PrefilterStats, indent: str = "") -> None:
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
