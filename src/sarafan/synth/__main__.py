"""`python -m sarafan.synth --seed 42 --out demo` writes the demo set."""

from pathlib import Path
from typing import Annotated

import typer

from sarafan.synth.generator import write

DEMO_SEED = 42


def main(
    out: Annotated[Path, typer.Option(help="Folder for result.json and ground_truth.json.")],
    seed: Annotated[int, typer.Option(help="Random seed; the same seed gives the same files.")] = (
        DEMO_SEED
    ),
    forum: Annotated[bool, typer.Option(help="Make the chat a forum with topics.")] = False,
    shared_anchor: Annotated[
        bool, typer.Option(help="Add a message asking two questions.")
    ] = False,
) -> None:
    """Generate a synthetic Telegram export with known questions and answers."""
    export_path, truth_path = write(seed, out, forum=forum, shared_anchor=shared_anchor)
    typer.echo(f"wrote {export_path} and {truth_path}")


if __name__ == "__main__":
    typer.run(main)
