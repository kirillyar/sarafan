"""Command-line entry point.

Every command takes the path to a Telegram export (`result.json`); the
workspace (`sarafan.toml` and `.sarafan/`) lives next to it.
"""

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    name="sarafan",
    help="Turn a Telegram chat export into searchable knowledge documents.",
    no_args_is_help=True,
)

ExportPath = Annotated[
    Path,
    typer.Argument(help="Path to the Telegram export (result.json)."),
]


def _not_implemented(command: str) -> None:
    typer.echo(f"sarafan {command}: not implemented yet", err=True)
    raise typer.Exit(code=1)


@app.command()
def init(export: ExportPath) -> None:
    """Create sarafan.toml next to the export."""
    _not_implemented("init")


@app.command()
def prefilter(export: ExportPath) -> None:
    """Drop messages that carry no knowledge."""
    _not_implemented("prefilter")


@app.command()
def episodes(export: ExportPath) -> None:
    """Assemble discussion episodes from the kept messages."""
    _not_implemented("episodes")


@app.command()
def topics(export: ExportPath) -> None:
    """Propose a topic list from a sample of episodes."""
    _not_implemented("topics")


@app.command()
def cards(export: ExportPath) -> None:
    """Extract opinion cards from episodes with an LLM."""
    _not_implemented("cards")


@app.command()
def publish(export: ExportPath) -> None:
    """Build per-topic documents and upload them to open-notebook."""
    _not_implemented("publish")


@app.command()
def stats(export: ExportPath) -> None:
    """Show counts for each pipeline stage."""
    _not_implemented("stats")
