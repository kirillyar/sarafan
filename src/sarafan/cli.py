"""Build the public Sarafan command-line interface."""

import sqlite3

import typer
from typer._click import Context
from typer.core import TyperGroup

from sarafan.commands import checks, dedup, evals, pipeline, publish, review, stats
from sarafan.commands.common import fail
from sarafan.errors import SarafanError


class CommandGroup(TyperGroup):
    def list_commands(self, ctx: Context) -> list[str]:
        commands = super().list_commands(ctx)
        pipeline_order = (
            "init",
            "run",
            "prefilter",
            "windows",
            "topics",
            "cards",
            "dedup",
            "publish",
        )
        return [
            *(name for name in pipeline_order if name in commands),
            *(name for name in commands if name not in pipeline_order),
        ]

    def invoke(self, ctx: Context) -> object:
        try:
            return super().invoke(ctx)
        except sqlite3.Error as exc:
            raise fail(f"state database error: {exc}") from exc
        except SarafanError as exc:
            raise fail(str(exc)) from exc


app = typer.Typer(
    name="sarafan",
    cls=CommandGroup,
    help="Turn a Telegram chat export into searchable knowledge documents.",
    no_args_is_help=True,
)
app.command()(pipeline.init)
app.command()(pipeline.prefilter)
app.command()(pipeline.windows)
app.command()(pipeline.topics)
app.command()(pipeline.cards)
app.command()(publish.publish)
app.command()(stats.stats)
app.command()(pipeline.prune)
app.command()(pipeline.run)
app.command("llm-check")(checks.llm_check)
app.command("notebook-check")(checks.notebook_check)
app.add_typer(dedup.app, name="dedup")
app.add_typer(evals.app, name="eval")
app.add_typer(review.app, name="review")
