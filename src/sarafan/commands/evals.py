"""Public replay and private search evaluation commands."""

import contextlib
import os
import tempfile
from pathlib import Path
from typing import Annotated

import typer

from sarafan.cards import PROMPT_VERSION as CARDS_PROMPT_VERSION
from sarafan.commands.common import (
    Budget,
    ExportPath,
    ProgressLine,
    fail,
    interrupted,
    open_cli_workspace,
)
from sarafan.dedup import PROMPT_VERSION as DEDUP_PROMPT_VERSION
from sarafan.errors import SarafanError
from sarafan.evals import (
    CACHE_FILE,
    DEDUP_RESULTS_FILE,
    RECORD_RUNS,
    RESULTS_FILE,
    EvalRun,
    better_direction,
    dedup_record,
    incomplete_of,
    load_results,
    mean_and_spread,
    metrics_of,
    record_runs,
    regressions,
    result_record,
    run_public_eval,
    save_results,
)
from sarafan.opennotebook import DEFAULT_URL, OpenNotebookClient
from sarafan.private_eval import (
    MARKS_FILE,
    QUESTIONS_FILE,
    TOPS,
    Totals,
    keep_marks,
    load_questions,
    read_results,
    run_private_eval,
    totals,
)
from sarafan.private_eval import RESULTS_FILE as PRIVATE_RESULTS_FILE
from sarafan.synth.replay_cases import run_curated_cases

app = typer.Typer(
    help="Evals: the public one on the synthetic chat, the private one on a real chat.",
    no_args_is_help=True,
)


EvalsDir = Annotated[
    Path,
    typer.Option("--dir", help="Folder with the committed answer cache and the recorded results."),
]


DedupResults = Annotated[
    bool,
    typer.Option("--dedup", help="The dedup prompt versions instead of the card ones."),
]


@app.command("run")
def eval_run(  # noqa: PLR0913, PLR0917 - Typer maps each parameter to an option
    evals_dir: EvalsDir = Path("evals"),
    live: Annotated[
        bool,
        typer.Option(
            "--live",
            help="Ask the model for answers the cache lacks and record them (costs money).",
        ),
    ] = False,
    save: Annotated[
        bool,
        typer.Option(
            "--save", help="Record the results for the current prompt version instead of checking."
        ),
    ] = False,
    runs: Annotated[
        int | None,
        typer.Option(
            help=f"With --live --save: live runs to record (default {RECORD_RUNS}); the first "
            "is committed for replay, all give the mean and spread.",
            min=1,
        ),
    ] = None,
    budget: Budget = None,
    keep: Annotated[
        Path | None,
        typer.Option(help="Build the chat in this new folder and keep it, to look at the cards."),
    ] = None,
    shared_anchor: Annotated[
        bool, typer.Option(help="Use the two-question case and its separate recording.")
    ] = False,
) -> None:
    """Run the eval (from the committed answers by default) and check it against the record.

    Cards and dedup are recorded per their own prompt version, in their own
    results files.
    """
    if runs is not None and not (live and save):
        raise fail("--runs is for recording, with --live --save")
    count = (runs or RECORD_RUNS) if live and save else 1
    if shared_anchor:
        evals_dir /= "shared-anchor"
    if not live and not (evals_dir / CACHE_FILE).is_file():
        if shared_anchor:
            raise fail(
                f"{evals_dir / CACHE_FILE} is missing; record it with "
                "`sarafan eval run --shared-anchor --live --save`"
            )
        raise fail(
            f"{evals_dir / CACHE_FILE} is missing; run from the repository root or pass --dir"
        )
    _check_curated_cases()
    done = _eval_runs(
        evals_dir, count, live=live, budget=budget, keep=keep, shared_anchor=shared_anchor
    )
    stages = [
        ("cards", CARDS_PROMPT_VERSION, evals_dir / RESULTS_FILE, done[0].quality.metrics()),
        (
            "dedup",
            DEDUP_PROMPT_VERSION,
            evals_dir / DEDUP_RESULTS_FILE,
            done[0].dedup_quality.metrics(),
        ),
    ]
    recorded = {}
    for stage, version, path, _ in stages:
        results = load_results(path)
        if str(version) in results:
            recorded[stage] = metrics_of(results, version)
    _echo_eval(done, recorded.get("cards", {}), live=live)
    _echo_dedup_eval(done, recorded.get("dedup", {}))
    if save:
        records = {"cards": result_record(done), "dedup": dedup_record(done)}
        for stage, version, path, _ in stages:
            save_results(path, version, records[stage])
            typer.echo(f"saved the results of {stage} prompt v{version} to {path}")
        return
    failed = 0
    for stage, version, path, metrics in stages:
        if stage not in recorded:
            raise fail(
                f"no recorded results for {stage} prompt v{version} in {path}; "
                "record them with `sarafan eval run --live --save`"
            )
        worse = regressions(recorded[stage], metrics)
        for name, old_value, new_value in worse:
            now = f"{new_value:.4f}" if new_value is not None else "none (a share of nothing)"
            typer.echo(f"worse: {stage} {name} {old_value:.4f} -> {now}", err=True)
        failed += len(worse)
    if failed:
        raise fail(f"{failed} metrics are worse than recorded")
    typer.echo("no metric is worse than recorded")


def _check_curated_cases() -> None:
    try:
        cases = run_curated_cases()
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    typer.echo("Curated offline responses")
    for case in cases:
        detail = f"source matches {case.found}/{case.facts}"
        if case.faithful is not None:
            detail += f", answer text matches {case.faithful}/{case.facts}"
        else:
            detail += f", extra cards {case.extra_cards}"
        if case.min_found is not None and case.min_found < case.facts:
            detail += f" (compatibility baseline {case.min_found}/{case.facts})"
        if not case.passed:
            detail += " [FAIL]"
        typer.echo(f"  {case.name}: {detail}")
    if any(not case.passed for case in cases):
        raise fail("curated offline responses did not meet expectations")


def _eval_runs(  # noqa: PLR0913 - options of one eval or recording
    evals_dir: Path,
    count: int,
    *,
    live: bool,
    budget: float | None,
    keep: Path | None,
    shared_anchor: bool,
) -> list[EvalRun]:
    with contextlib.ExitStack() as stack:
        if keep is None:
            workdir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        elif keep.exists() and any(keep.iterdir()):
            raise fail(f"{keep} is not empty")
        else:
            workdir = keep
        cache, progress = evals_dir / CACHE_FILE, ProgressLine("eval: windows")
        try:
            if count > 1:
                return record_runs(
                    workdir,
                    cache,
                    runs=count,
                    budget=budget,
                    progress=progress,
                    shared_anchor=shared_anchor,
                )
            return [
                run_public_eval(
                    workdir,
                    cache,
                    live=live,
                    budget=budget,
                    progress=progress,
                    shared_anchor=shared_anchor,
                )
            ]
        except KeyboardInterrupt as exc:
            raise interrupted("answers") from exc
        except SarafanError as exc:
            fixture = " --shared-anchor" if shared_anchor else ""
            hint = (
                f"; run `sarafan eval run{fixture} --live` to record answers"
                if "replay" in str(exc)
                else ""
            )
            raise fail(f"{exc}{hint}") from exc


def _echo_eval(done: list[EvalRun], before: dict[str, float], *, live: bool) -> None:
    run = done[0]
    quality, metrics = run.quality, run.quality.metrics()
    typer.echo(
        f"public eval: prompt v{CARDS_PROMPT_VERSION}, {run.model}, {quality.facts} facts, "
        f"{quality.units} windows, {quality.cards} merged cards"
    )
    if live:
        requests = sum(r.requests for r in done)
        cost = sum(r.cost for r in done)
        typer.echo(f"sent: {requests} requests in {len(done)} runs, cost ${cost:.4f}")
    _echo_metrics(before, metrics)
    cases = ", ".join(f"{c} {f}/{t}" for c, (f, t) in quality.found_by_case.items())
    typer.echo(f"found by case: {cases}")
    noise = ", ".join(f"{r} {n}" for r, n in quality.noise_by_role.items()) or "none"
    typer.echo(f"noise by role: {noise}")
    _echo_spread([r.quality.metrics() for r in done])


def _echo_dedup_eval(done: list[EvalRun], before: dict[str, float]) -> None:
    quality = done[0].dedup_quality
    typer.echo(
        f"dedup: prompt v{DEDUP_PROMPT_VERSION}, cards {quality.cards_before} -> "
        f"{quality.cards_after}, {quality.merged} merged cards from {quality.replaced}; "
        f"planted repeat pairs merged {quality.repeats_merged}/{quality.repeat_pairs}, "
        f"near misses merged {quality.near_merged}/{quality.near_pairs}"
    )
    _echo_metrics(before, quality.metrics())
    _echo_spread([r.dedup_quality.metrics() for r in done])


def _echo_metrics(before: dict[str, float], metrics: dict[str, float]) -> None:
    typer.echo(f"{'metric':<28}{'recorded':>10}{'now':>10}  better")
    for name in list(before | metrics):
        old = f"{before[name]:.4f}" if name in before else "-"
        new = f"{metrics[name]:.4f}" if name in metrics else "-"
        typer.echo(f"{name:<28}{old:>10}{new:>10}  {better_direction(name)}")


def _echo_spread(runs: list[dict[str, float]]) -> None:
    if len(runs) > 1:
        summary = mean_and_spread(runs)
        typer.echo(f"over {len(runs)} runs:")
        for name, value in summary.mean.items():
            typer.echo(f"{name:<28}mean {value:.4f}  spread {summary.spread[name]:.4f}")
        for name, present in summary.incomplete.items():
            typer.echo(f"{name:<28}incomplete: in {present} of {len(runs)} runs, no mean")


@app.command("diff")
def eval_diff(
    old: Annotated[int, typer.Argument(help="Prompt version to compare from.")],
    new: Annotated[int, typer.Argument(help="Prompt version to compare to.")],
    evals_dir: EvalsDir = Path("evals"),
    dedup: DedupResults = False,
) -> None:
    """Compare the mean metrics of two prompt versions, against the spread of their runs."""
    results = load_results(evals_dir / (DEDUP_RESULTS_FILE if dedup else RESULTS_FILE))
    try:
        before, after = metrics_of(results, old, "mean"), metrics_of(results, new, "mean")
        spread = metrics_of(results, old, "spread")
        for name, value in metrics_of(results, new, "spread").items():
            spread[name] = max(spread.get(name, 0.0), value)
        incomplete = {
            name: version for version in (old, new) for name in incomplete_of(results, version)
        }
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    typer.echo(
        f"{'metric':<28}{'v' + str(old):>10}{'v' + str(new):>10}{'change':>10}{'spread':>10}"
    )
    worse = {name for name, _, _ in regressions(before, after)}
    for name in list(before | after | dict.fromkeys(incomplete, 0.0)):
        a, b = before.get(name), after.get(name)
        change = b - a if a is not None and b is not None else None
        width = spread.get(name, 0.0)
        if name in incomplete:
            mark = f"  incomplete in v{incomplete[name]}"
        elif change is not None and change and abs(change) <= width:
            mark = "  within spread"
        elif name in worse:
            mark = "  worse"
        else:
            mark = ""
        left = f"{a:.4f}" if a is not None else "-"
        right = f"{b:.4f}" if b is not None else "-"
        shown = f"{change:+.4f}" if change is not None else ""
        typer.echo(f"{name:<28}{left:>10}{right:>10}{shown:>10}{width:>10.4f}{mark}")
    typer.echo("spread: the larger range (max - min) of either version's runs")


@app.command("table")
def eval_table(evals_dir: EvalsDir = Path("evals"), dedup: DedupResults = False) -> None:
    """Print the mean (and spread) of every prompt version as a Markdown table."""
    path = evals_dir / (DEDUP_RESULTS_FILE if dedup else RESULTS_FILE)
    results = load_results(path)
    if not results:
        raise fail(f"no recorded results in {path}")
    versions = sorted(results, key=int)
    means = {v: metrics_of(results, int(v), "mean") for v in versions}
    spreads = {v: metrics_of(results, int(v), "spread") for v in versions}
    incomplete = {v: incomplete_of(results, int(v)) for v in versions}
    names = list(means[versions[-1]] | incomplete[versions[-1]])
    typer.echo("| Metric (better) | " + " | ".join(f"v{v}" for v in versions) + " |")
    typer.echo("|---|" + "---:|" * len(versions))
    for name in names:
        cells = [
            f"{means[v][name]:.3f} ({spreads[v].get(name, 0.0):.3f})"
            if name in means[v]
            else "incomplete"
            if name in incomplete[v]
            else "-"
            for v in versions
        ]
        typer.echo(f"| {name} ({better_direction(name)}) | " + " | ".join(cells) + " |")


private_app = typer.Typer(
    help="The owner's questions on a real chat, asked of open-notebook search and marked "
    "by hand (real chat text, written to .sarafan/).",
    no_args_is_help=True,
)


app.add_typer(private_app, name="private")


@private_app.command("run")
def private_run(
    export: ExportPath,
    questions: Annotated[
        Path | None,
        typer.Option(help=f"Questions file (default: {QUESTIONS_FILE} next to the export)."),
    ] = None,
    url: Annotated[
        str,
        typer.Option(envvar="OPEN_NOTEBOOK_URL", help="open-notebook address."),
    ] = DEFAULT_URL,
) -> None:
    """Ask every question of the chat's notebook and write the top results for marking.

    Marks made before are kept for results that come back; only new results
    need marking. The password, if open-notebook has one, comes from
    OPEN_NOTEBOOK_PASSWORD.
    """
    workspace = open_cli_workspace(export)
    password = os.environ.get("OPEN_NOTEBOOK_PASSWORD") or None
    try:
        asked = load_questions(questions or workspace.root / QUESTIONS_FILE)
        with OpenNotebookClient(url, password=password) as client:
            run = run_private_eval(
                client, workspace.config.publish.notebook, asked, workspace.state_dir
            )
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    path = workspace.state_dir / PRIVATE_RESULTS_FILE
    typer.echo(
        f"wrote {run.results} results of {len(asked)} questions from notebook "
        f"{run.notebook!r} to {path}; {run.reused} marked before"
    )
    _echo_private_totals(run.totals)


@private_app.command("totals")
def private_totals(export: ExportPath) -> None:
    """Store the marks of the results file and count the questions found."""
    workspace = open_cli_workspace(export)
    try:
        marked, marks = read_results(workspace.state_dir / PRIVATE_RESULTS_FILE)
        keep_marks(workspace.state_dir / MARKS_FILE, marks)
    except SarafanError as exc:
        raise fail(str(exc)) from exc
    _echo_private_totals(totals(marked))


def _echo_private_totals(result: Totals) -> None:
    found = ", ".join(f"top {top} {result.found[top]}" for top in TOPS)
    typer.echo(
        f"{result.questions} questions: found within {found}; not found {result.not_found}; "
        f"waiting for marks {result.unmarked}"
    )
