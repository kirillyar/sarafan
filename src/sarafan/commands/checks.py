"""Live provider and notebook checks."""

import os
from pathlib import Path
from typing import Annotated

import typer

from sarafan.commands.common import fail, open_cli_workspace
from sarafan.config import LLMSettings
from sarafan.errors import SarafanError
from sarafan.llm.check import run_check
from sarafan.opennotebook import DEFAULT_URL, OpenNotebookClient
from sarafan.publish import Waiter, run_notebook_check


def llm_check(
    export: Annotated[
        Path | None,
        typer.Argument(help="Export whose sarafan.toml [llm] settings to use [default: defaults]."),
    ] = None,
) -> None:
    """Send one tiny request twice to the real provider (costs a fraction of a cent)."""
    settings = open_cli_workspace(export).config.llm if export is not None else LLMSettings()
    try:
        results = run_check(settings)
    except Exception as exc:  # any SDK error: show it, not a traceback
        raise fail(f"{type(exc).__name__}: {exc}") from exc
    typer.echo(f"model: {settings.model} ({settings.provider}, effort {settings.effort})")
    for number, result in enumerate(results, start=1):
        u = result.completion.usage
        status = "refused" if result.completion.refused else "valid" if result.valid else "invalid"
        if u is None or result.cost is None:
            typer.echo(f"call {number}: {status}, token usage and cost unknown")
            continue
        typer.echo(
            f"call {number}: {status}, tokens in {u.input}, out {u.output}, "
            f"cache read {u.cache_read}, cache write {u.cache_write}, ${result.cost:.6f}"
        )
    repeated_usage = results[-1].completion.usage
    if repeated_usage is None:
        typer.echo("prompt caching: unknown (token usage missing on the repeated call)")
    elif repeated_usage.cache_read > 0:
        typer.echo("prompt caching: works")
    else:
        typer.echo("prompt caching: no cache read on the repeated call")
    if not all(r.valid for r in results):
        raise typer.Exit(code=1)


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
        raise fail(str(exc)) from exc
    for warning in check.warnings:
        typer.echo(f"warning: {warning}", err=True)
    typer.echo(
        f"open-notebook at {url}: uploaded, embedded ({check.chunks} chunks) and deleted "
        f"a test document in {check.seconds:.1f} s (notebook {check.notebook}, deleted)"
    )
