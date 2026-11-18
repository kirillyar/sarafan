"""Command-line entry point.

Every command takes the path to a Telegram export (`result.json`); the
workspace (`sarafan.toml` and `.sarafan/`) lives next to it.
"""

from pathlib import Path
from typing import Annotated

import typer

from sarafan.errors import SarafanError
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
    """Drop messages that carry no knowledge."""
    _not_implemented("prefilter", export)


@app.command()
def episodes(export: ExportPath) -> None:
    """Assemble discussion episodes from the kept messages."""
    _not_implemented("episodes", export)


@app.command()
def topics(export: ExportPath) -> None:
    """Propose a topic list from a sample of episodes."""
    _not_implemented("topics", export)


@app.command()
def cards(export: ExportPath) -> None:
    """Extract opinion cards from episodes with an LLM."""
    _not_implemented("cards", export)


@app.command()
def publish(export: ExportPath) -> None:
    """Build per-topic documents and upload them to open-notebook."""
    _not_implemented("publish", export)


@app.command()
def stats(export: ExportPath) -> None:
    """Show counts for each pipeline stage."""
    _not_implemented("stats", export)
