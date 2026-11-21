"""Commands for writing and tallying manual review samples."""

from typing import Annotated

import typer

from sarafan.cards import request_hash
from sarafan.commands.common import ExportPath, fail, open_cli_workspace
from sarafan.errors import SarafanError
from sarafan.llm.factory import make_client
from sarafan.review import (
    DEFAULT_REVIEW_SIZE,
    ReviewKind,
    read_review,
    review_items,
    review_path,
    write_review,
)

app = typer.Typer(
    help="Manual samples the owner marks by hand (real chat text, written to .sarafan/).",
    no_args_is_help=True,
)


ReviewKindArg = Annotated[
    ReviewKind,
    typer.Argument(
        help="cards (faithful? noise?), losses (units without cards: anything lost?) "
        "or merges (cards merged from overlapping units: wrongly?)."
    ),
]


@app.command("write")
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
    workspace = open_cli_workspace(export)
    config = workspace.config
    path = review_path(workspace.state_dir, kind)
    if path.exists() and not force:
        raise fail(f"{path} exists and may hold marks; pass --force to replace it")
    try:
        with workspace.open_store() as store:
            # The client only fingerprints the request; nothing is sent.
            client = make_client(store, config.llm, stage="cards", mode="replay")
            fingerprint = request_hash(client, config)
            items = review_items(store, fingerprint, kind, size=size, seed=seed)
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    if not items:
        raise fail(f"nothing to sample for {kind}; run `sarafan cards` first")
    write_review(path, kind, items)
    typer.echo(f"wrote {len(items)} items to {path}")


@app.command("totals")
def review_totals(export: ExportPath, kind: ReviewKindArg) -> None:
    """Count the owner's marks in a written sample."""
    workspace = open_cli_workspace(export)
    path = review_path(workspace.state_dir, kind)
    try:
        totals = read_review(path, kind)
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    typer.echo(f"{path}: {totals.items} items")
    for name, counts in totals.marks.items():
        marked = counts["yes"] + counts["no"]
        share = f", {counts['yes'] / marked:.0%} yes of marked" if marked else ""
        typer.echo(
            f"{name}: yes {counts['yes']}, no {counts['no']}, unmarked {counts['unmarked']}{share}"
        )
