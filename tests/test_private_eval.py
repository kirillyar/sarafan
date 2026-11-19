"""The private eval against the fake open-notebook. All questions and texts are invented."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.errors import SarafanError
from sarafan.opennotebook import OpenNotebookClient, SearchHit
from sarafan.private_eval import (
    MARKS_FILE,
    RESULTS_FILE,
    Marked,
    Question,
    load_questions,
    mark_key,
    read_results,
    search,
    totals,
)
from sarafan.workspace import init_workspace
from tests.conftest import ExportFactory
from tests.opennotebook_fake import URL, FakeOpenNotebook, serve

runner = CliRunner()

DOCUMENT = """# Example Car Club — Engine

## Which oil goes into the engine?
Oil 5W-30, about four litres with the filter.

## How often to change the oil?
Every ten thousand kilometres; one participant does it every eight.

## Why does the engine rattle when cold?
A worn timing chain tensioner; two confirmed.

## Which spark plugs fit?
Iridium plugs from the dealer.

## Is the engine oil filter cheap?
The filter costs little at any parts shop.

## Can I use oil from the supermarket?
Any oil meeting the specification works.
"""
QUESTIONS = """
[[questions]]
question = "which oil for the engine"
expected = "5W-30"

[[questions]]
question = "timing chain rattle"
expected = "the chain tensioner"
"""


@pytest.fixture
def fake() -> FakeOpenNotebook:
    fake = FakeOpenNotebook()
    notebook = fake.add_notebook("Example Car Club")
    fake.add_source(notebook, "Example Car Club — Engine", DOCUMENT)
    other = fake.add_notebook("Someone else's notebook")
    fake.add_source(other, "Elsewhere", "## which oil for the engine\nnot this one")
    return fake


@pytest.fixture
def export(make_export: ExportFactory) -> Path:
    path = make_export()
    init_workspace(path)
    (path.parent / "eval_questions.toml").write_text(QUESTIONS, encoding="utf-8")
    return path


def _run(export: Path, *options: str) -> str:
    result = runner.invoke(app, ["eval", "private", "run", str(export), "--url", URL, *options])
    assert result.exit_code == 0, result.output
    return result.output


def _totals(export: Path) -> str:
    result = runner.invoke(app, ["eval", "private", "totals", str(export)])
    assert result.exit_code == 0, result.output
    return result.output


def _mark(path: Path, *values: str) -> None:
    """Fill the empty marks of the results file in order."""
    text = path.read_text("utf-8")
    for value in values:
        text = text.replace("mark found: \n", f"mark found: {value}\n", 1)
    path.write_text(text, encoding="utf-8")


def test_results_are_ranked_by_cut_off(fake: FakeOpenNotebook) -> None:
    with serve(fake), OpenNotebookClient(URL) as client:
        notebook = next(i for i, n in fake.notebooks.items() if n == "Example Car Club")
        results = search(client, notebook, "which oil for the engine")
    assert [r.top for r in results] == [1, 3, 3, 5, 5]
    assert results[0].text.startswith("## Which oil goes into the engine?")
    assert all(r.title == "Example Car Club — Engine" for r in results)  # not the other notebook


def test_run_writes_results_and_totals_count_marks(fake: FakeOpenNotebook, export: Path) -> None:
    with serve(fake):
        output = _run(export)
    path = export.parent / ".sarafan" / RESULTS_FILE
    assert "10 results of 2 questions" in output
    assert "found within top 1 0, top 3 0, top 5 0; not found 0; waiting for marks 2" in output
    text = path.read_text("utf-8")
    assert text.count("\n=== question ") == 2
    assert "expected: 5W-30\n" in text
    assert "\n    Oil 5W-30, about four litres with the filter.\n" in text  # chunks indented

    _mark(path, "y")  # question 1: the top result answers it
    _mark(path, *["n"] * 4)
    _mark(path, "n", "n", "y")  # question 2: found within top 3
    output = _totals(export)
    assert "2 questions: found within top 1 1, top 3 2, top 5 2; not found 0" in output
    stored = json.loads((export.parent / ".sarafan" / MARKS_FILE).read_text("utf-8"))
    assert sorted(stored["marks"].values()).count(True) == 2


def test_marks_are_reused_while_results_stay(fake: FakeOpenNotebook, export: Path) -> None:
    path = export.parent / ".sarafan" / RESULTS_FILE
    with serve(fake):
        _run(export)
        _mark(path, *["n"] * 10)  # marked in the file only, never counted
        output = _run(export)
    assert "10 marked before" in output
    assert "not found 2; waiting for marks 0" in output

    # One card changes: only its result loses the mark, in both questions it came back for.
    source = next(s for s in fake.sources.values() if s.title.endswith("Engine"))
    source.content = source.content.replace("four litres", "four and a half litres")
    with serve(fake):
        output = _run(export)
    assert "8 marked before" in output
    assert "not found 0; waiting for marks 2" in output


def test_an_erased_mark_is_forgotten(fake: FakeOpenNotebook, export: Path) -> None:
    path = export.parent / ".sarafan" / RESULTS_FILE
    with serve(fake):
        _run(export)
    _mark(path, "y")
    _totals(export)
    path.write_text(path.read_text("utf-8").replace("mark found: y", "mark found: "), "utf-8")
    _totals(export)
    with serve(fake):
        assert "0 marked before" in _run(export)


def test_found_within_waits_for_marks_that_decide() -> None:
    assert Marked([(1, False), (3, None), (3, True)]).found_within() == 3
    assert Marked([(1, None), (3, True)]).found_within() == 0
    assert Marked([(1, True), (3, None)]).found_within() == 1
    assert Marked([(1, False), (5, False)]).found_within() is None
    assert Marked([]).found_within() is None  # no results: not found
    counted = totals([Marked([(1, True)]), Marked([(5, True)]), Marked([]), Marked([(1, None)])])
    assert (counted.found, counted.not_found, counted.unmarked) == ({1: 1, 3: 1, 5: 2}, 1, 1)


def test_question_without_results_is_not_found(make_export: ExportFactory) -> None:
    fake = FakeOpenNotebook()
    fake.add_notebook("Example Car Club")  # published nothing yet
    export = make_export()
    init_workspace(export)
    questions = export.parent / "mine.toml"
    questions.write_text('[[questions]]\nquestion = "oil"\nexpected = "5W-30"\n', "utf-8")
    with serve(fake):
        output = _run(export, "--questions", str(questions))
    assert "not found 1" in output
    assert "--- no results" in (export.parent / ".sarafan" / RESULTS_FILE).read_text("utf-8")


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        (lambda f: f.notebooks.clear(), "no notebook named 'Example Car Club'"),
        (lambda f: f.add_notebook("Example Car Club"), "2 open-notebook notebooks are named"),
        (lambda f: setattr(f, "embedding_model", None), "no default embedding model"),
    ],
)
def test_run_stops_without_one_searchable_notebook(
    fake: FakeOpenNotebook, export: Path, setup: object, message: str
) -> None:
    setup(fake)  # type: ignore[operator]
    with serve(fake):
        result = runner.invoke(app, ["eval", "private", "run", str(export), "--url", URL])
    assert result.exit_code == 1
    assert message in result.output


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "does not exist"),
        ("questions = [", "eval_questions.toml"),
        ("[[questions]]\nquestion = 'oil'\n", "expected"),
        ("questions = []", "at least 1"),
    ],
)
def test_bad_questions_file(tmp_path: Path, text: str | None, message: str) -> None:
    path = tmp_path / "eval_questions.toml"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(SarafanError, match=message):
        load_questions(path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("=== question 1\nmark found: y\n", "a mark without its result"),
        ("--- top 1 [abc]\nmark found: y\n", "a result without its question"),
        ("=== question 1\n--- top 1 [abc]\n--- top 3 [def]\n", "a result without its question"),
        ("=== question 1\n--- top 1 [abc]\n", "the last result has no"),
        ("=== question 1\n--- top 1 [abc]\nmark found: maybe\n", "write y or n, not 'maybe'"),
    ],
)
def test_damaged_results_file(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / RESULTS_FILE
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SarafanError, match=message):
        read_results(path)


def test_totals_need_a_results_file(export: Path) -> None:
    result = runner.invoke(app, ["eval", "private", "totals", str(export)])
    assert result.exit_code == 1
    assert "sarafan eval private run" in result.output


def test_damaged_marks_file(fake: FakeOpenNotebook, export: Path) -> None:
    (export.parent / ".sarafan").mkdir()
    (export.parent / ".sarafan" / MARKS_FILE).write_text("{}", encoding="utf-8")
    with serve(fake):
        result = runner.invoke(app, ["eval", "private", "run", str(export), "--url", URL])
    assert result.exit_code == 1
    assert "is damaged" in result.output


def test_mark_key_depends_on_question_expected_and_text() -> None:
    question = Question(question="oil?", expected="5W-30")
    keys = {
        mark_key(question, "text"),
        mark_key(Question(question="oil?", expected="0W-20"), "text"),
        mark_key(Question(question="oil", expected="5W-30"), "text"),
        mark_key(question, "other text"),
    }
    assert len(keys) == 4


class WithInsight(OpenNotebookClient):
    """open-notebook with an insight nearer than any chunk: it comes first."""

    def vector_search(self, query: str, notebook_id: str, limit: int) -> list[SearchHit]:
        insight = SearchHit("source:a", "summary - Club — Engine", "An insight", chunk=False)
        return [insight, *super().vector_search(query, notebook_id, limit)]


def test_insights_take_no_place_among_the_top_results(fake: FakeOpenNotebook) -> None:
    with serve(fake), WithInsight(URL) as client:
        notebook = next(i for i, n in fake.notebooks.items() if n == "Example Car Club")
        results = search(client, notebook, "which oil for the engine")
    assert [r.top for r in results] == [1, 3, 3, 5, 5]
    assert results[0].text.startswith("## Which oil goes into the engine?")


def test_a_title_with_a_line_break_stays_on_its_result_line(
    fake: FakeOpenNotebook, export: Path
) -> None:
    for source in fake.sources.values():
        source.title = "Example Car Club\n=== Engine"
    with serve(fake):
        _run(export)
    path = export.parent / ".sarafan" / RESULTS_FILE
    assert "] Example Car Club === Engine\n" in path.read_text("utf-8")
    questions, _ = read_results(path)
    assert len(questions) == 2
