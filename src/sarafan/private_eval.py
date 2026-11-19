"""The private eval: the owner's questions on a real chat, asked of open-notebook search.

The owner writes questions with short expected answers in a TOML file next to
the export (`eval_questions.toml`). Each question goes through open-notebook
vector search restricted to the chat's notebook; the top results are written
to a text file in `.sarafan/` (real chat text, local only), where the owner
marks every result `y` (it gives the expected answer) or `n`. Marks are kept
per question, expected answer and result text, so a result that comes back
on a later run keeps its mark and only new results need marking. No LLM
judges the results.

    [[questions]]
    question = "Which oil goes into the engine?"
    expected = "5W-30, about 4 litres"
"""

import hashlib
import json
import re
import tomllib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sarafan.errors import SarafanError
from sarafan.opennotebook import OpenNotebookClient
from sarafan.publish import find_notebook, preflight

QUESTIONS_FILE = "eval_questions.toml"
RESULTS_FILE = "eval_private.txt"
MARKS_FILE = "eval_private_marks.json"
# The cut-offs reported. Each is one search: open-notebook takes the nearest
# chunks before grouping them by source, so the chunks a search with limit k
# returns are exactly the top k, while their order inside a source is not
# guaranteed. A result's rank is therefore known as "within top k".
# Insights (made by transformations in open-notebook) are cut separately
# and left out.
TOPS = (1, 3, 5)
INDENT = "    "
_RESULT = re.compile(r"^--- top (\d+) \[([0-9a-f]+)\]")
_MARK = re.compile(r"^mark found:(.*)$")


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(min_length=1)
    expected: str = Field(min_length=1)


class QuestionsFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    questions: list[Question] = Field(min_length=1)


def load_questions(path: Path) -> list[Question]:
    if not path.exists():
        raise SarafanError(
            f"{path} does not exist; write the questions there as [[questions]] tables "
            "with `question` and `expected`"
        )
    try:
        data = tomllib.loads(path.read_text("utf-8"))
        return QuestionsFile.model_validate(data).questions
    except (tomllib.TOMLDecodeError, ValidationError) as exc:
        raise SarafanError(f"{path}: {exc}") from exc


@dataclass(frozen=True)
class Result:
    top: int  # the smallest cut-off the result is within
    title: str  # of its source
    text: str


def search(client: OpenNotebookClient, notebook_id: str, question: str) -> list[Result]:
    """The top results for a question, each with the smallest cut-off it is within."""
    seen: dict[str, Result] = {}
    for top in TOPS:
        for hit in client.vector_search(question, notebook_id, top):
            if hit.chunk:
                seen.setdefault(hit.text, Result(top, hit.title, hit.text))
    return list(seen.values())


def mark_key(question: Question, text: str) -> str:
    """What a mark is about: one result text for one question and expected answer."""
    joined = "\0".join([question.question, question.expected, text])
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def load_marks(path: Path) -> dict[str, bool]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text("utf-8"))
        return {str(key): bool(value) for key, value in data["marks"].items()}
    except (ValueError, KeyError, AttributeError) as exc:
        raise SarafanError(f"{path} is damaged: {exc}") from exc


def save_marks(path: Path, marks: dict[str, bool]) -> None:
    text = json.dumps({"marks": dict(sorted(marks.items()))}, indent=1) + "\n"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_results(
    path: Path,
    notebook: str,
    asked: list[tuple[Question, list[Result]]],
    marks: dict[str, bool],
) -> None:
    lines = [
        f"# Private eval: {len(asked)} questions, top {TOPS[-1]} results each from notebook "
        f"{notebook!r}. Real chat text: keep it local.",
        "# Write y or n after each `mark found:` line: does the result give the expected answer?",
        "# `top k` means the result is among the k nearest; marks you made before are filled in.",
        "# Then run `sarafan eval private totals`.",
    ]
    for number, (question, results) in enumerate(asked, start=1):
        lines += ["", f"=== question {number}", f"question: {_one_line(question.question)}"]
        lines.append(f"expected: {_one_line(question.expected)}")
        if not results:
            lines.append("--- no results")
        for result in results:
            key = mark_key(question, result.text)
            lines.append(f"--- top {result.top} [{key}] {_one_line(result.title)}")
            lines += [INDENT + line for line in result.text.splitlines()]
            mark = marks.get(key)
            lines.append("mark found: " + ("" if mark is None else "y" if mark else "n"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _one_line(text: str) -> str:
    return " ".join(text.split())


@dataclass
class Marked:
    """One question of a results file: (top, mark) of each result in file order."""

    results: list[tuple[int, bool | None]] = field(default_factory=list)

    def found_within(self) -> int | None:
        """The smallest cut-off with a result marked y; 0 while it depends on unmarked ones."""
        for top in TOPS:
            here = [mark for t, mark in self.results if t == top]
            if True in here:
                return top
            if None in here:
                return 0
        return None


def read_results(path: Path) -> tuple[list[Marked], dict[str, bool | None]]:
    """The questions of a results file and the mark of every result key in it."""
    if not path.exists():
        raise SarafanError(f"{path} does not exist; write it with `sarafan eval private run`")
    questions: list[Marked] = []
    marks: dict[str, bool | None] = {}
    current: tuple[int, str] | None = None  # top and key of the result waiting for its mark
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if line.startswith(INDENT):
            continue
        if line.startswith("=== "):
            questions.append(Marked())
        elif (result := _RESULT.match(line)) is not None:
            if not questions or current is not None:
                raise SarafanError(f"{path}:{number}: a result without its question or mark")
            current = (int(result.group(1)), result.group(2))
        elif (found := _MARK.match(line)) is not None:
            if current is None:
                raise SarafanError(f"{path}:{number}: a mark without its result")
            mark = _mark_value(found.group(1), f"{path}:{number}")
            questions[-1].results.append((current[0], mark))
            marks[current[1]] = mark
            current = None
    if current is not None:
        raise SarafanError(f"{path}: the last result has no `mark found:` line")
    return questions, marks


def _mark_value(text: str, where: str) -> bool | None:
    value = text.strip().lower()
    if value in {"y", "yes"}:
        return True
    if value in {"n", "no"}:
        return False
    if not value:
        return None
    raise SarafanError(f"{where}: write y or n, not {value!r}")


def keep_marks(marks_path: Path, marks: dict[str, bool | None]) -> None:
    """Store the marks of a results file; a mark erased there is forgotten."""
    stored = load_marks(marks_path)
    for key, mark in marks.items():
        if mark is None:
            stored.pop(key, None)
        else:
            stored[key] = mark
    save_marks(marks_path, stored)


@dataclass(frozen=True)
class Totals:
    questions: int
    found: dict[int, int]  # cut-off -> questions found within it (cumulative)
    not_found: int
    unmarked: int  # questions whose result depends on unmarked results


def totals(questions: Iterable[Marked]) -> Totals:
    within = Counter(q.found_within() for q in questions)
    found = {top: sum(within[t] for t in TOPS if t <= top) for top in TOPS}
    return Totals(within.total(), found, within[None], within[0])


@dataclass(frozen=True)
class PrivateRun:
    notebook: str
    totals: Totals
    results: int
    reused: int  # results whose mark was filled in from earlier runs


def run_private_eval(
    client: OpenNotebookClient,
    notebook: str,
    questions: list[Question],
    state_dir: Path,
) -> PrivateRun:
    """Ask every question, write the results file with known marks, count the marks."""
    results_path, marks_path = state_dir / RESULTS_FILE, state_dir / MARKS_FILE
    if results_path.exists():  # marks made since the last run are not lost
        keep_marks(marks_path, read_results(results_path)[1])
    preflight(client)
    found = find_notebook(client, notebook)
    if found is None:
        raise SarafanError(
            f"open-notebook has no notebook named {notebook!r}; run `sarafan publish` first"
        )
    asked = [(q, search(client, found.id, q.question)) for q in questions]
    marks = load_marks(marks_path)
    write_results(results_path, notebook, asked, marks)
    keys = [mark_key(q, r.text) for q, results in asked for r in results]
    marked, _ = read_results(results_path)
    return PrivateRun(notebook, totals(marked), len(keys), sum(k in marks for k in keys))
