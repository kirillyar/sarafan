"""Shared Typer arguments, workspace access and terminal feedback."""

import time
from pathlib import Path
from typing import Annotated

import typer

from sarafan.errors import SarafanError
from sarafan.workspace import Workspace, open_workspace

ExportPath = Annotated[
    Path,
    typer.Argument(help="Path to the Telegram export (result.json)."),
]
DryRun = Annotated[
    bool, typer.Option("--dry-run", help="Estimate the cost without calling the model.")
]
Budget = Annotated[
    float | None,
    typer.Option(
        help="LLM budget in USD for this invocation: no request starts unless its worst case fits; "
        "finished answers are kept."
    ),
]
Replay = Annotated[
    Path | None,
    typer.Option(help="Answer only from this cache file and fail on a miss (for CI)."),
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


def finishing(in_flight: int) -> None:
    typer.echo(f"finishing {in_flight} requests in flight; Ctrl-C again to quit", err=True)


def interrupted(what: str) -> typer.Exit:
    """Ctrl-C: the answers of requests in flight are already kept."""
    typer.echo(f"interrupted; finished {what} are kept, {RESUME_HINT}", err=True)
    return typer.Exit(130)


def fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=1)


def open_cli_workspace(export: Path) -> Workspace:
    try:
        workspace = open_workspace(export)
        workspace.open_store().close()
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    return workspace


def limited_ids(ids: list[str]) -> str:
    limit = 20
    listed = ", ".join(ids[:limit])
    return f"{listed}, and {len(ids) - limit} more" if len(ids) > limit else listed
