"""Publish documents and report the outcome."""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from sarafan.commands.common import RESUME_HINT, ExportPath, fail, limited_ids, open_cli_workspace
from sarafan.config import ChatConfig
from sarafan.dedup import Applied
from sarafan.errors import SarafanError
from sarafan.opennotebook import DEFAULT_URL
from sarafan.pipeline import Publication, publish_workspace
from sarafan.publish import PublishReport, Selection
from sarafan.tokens import CARD_TOKEN_LIMIT
from sarafan.workspace import Workspace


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
            help="Publish available cards when windows failed or extraction is unfinished. "
            "Use original cards where dedup is stale. Documents can shrink and sources "
            "can be deleted.",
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
    publish_and_report(
        open_cli_workspace(export),
        to_dir=to_dir,
        url=url,
        timeout=timeout,
        selection=Selection(only=only, limit=limit),
        partial=partial,
    )


def publish_and_report(  # noqa: PLR0913 - publication destination and options
    workspace: Workspace,
    *,
    to_dir: Path | None = None,
    url: str | None = None,
    timeout: float | None = None,
    selection: Selection | None = None,
    partial: bool = False,
) -> None:
    config = workspace.config
    if url is None:
        url = os.environ.get("OPEN_NOTEBOOK_URL") or DEFAULT_URL
    try:
        report, selection = publish_workspace(
            workspace,
            to_dir=to_dir,
            url=url,
            password=os.environ.get("OPEN_NOTEBOOK_PASSWORD") or None,
            timeout=timeout,
            selection=selection or Selection(),
            partial=partial,
            partial_command=partial_publish_command(workspace, to_dir=to_dir, url=url),
            on_prepared=lambda prepared: _echo_publication(prepared, config),
        )
    except KeyboardInterrupt as exc:
        typer.echo(
            "interrupted; published documents are kept, a half-published one is deleted "
            f"by the next run; {RESUME_HINT}",
            err=True,
        )
        raise typer.Exit(130) from exc
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    for warning in report.warnings:
        typer.echo(f"warning: {warning}", err=True)
    target = str(to_dir) if to_dir is not None else f"notebook {config.publish.notebook!r} at {url}"
    _echo_publish_report(report, target, only=selection.only, limit=selection.limit)


def partial_publish_command(workspace: Workspace, *, to_dir: Path | None, url: str) -> str:
    """`sarafan publish --partial` to the same target, ready to copy into a shell."""
    args = ["sarafan", "publish", str(workspace.export)]
    if to_dir is not None:
        args += ["--to-dir", str(to_dir)]
    elif url != DEFAULT_URL:
        args += ["--url", url]
    args.append("--partial")
    return subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)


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
        raise fail(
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


def _echo_publication(result: Publication, config: ChatConfig) -> None:
    for notice in result.notices:
        typer.echo(notice, err=True)
    if result.dedup is not None and result.dedup.ran:
        _echo_applied_dedup(result.dedup)
    built = result.documents
    if built.named:
        typer.echo(f"warning: {built.named} cards name a participant and are left out", err=True)
    if built.mentioning:
        typer.echo(
            f"warning: cards mentioning a participant: {len(built.mentioning)} "
            f"({limited_ids(built.mentioning)}); "
            + (
                "published (publish_mentions = true)"
                if config.publish.publish_mentions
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


def _echo_applied_dedup(applied: Applied) -> None:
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
