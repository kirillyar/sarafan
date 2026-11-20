"""Manual review samples, drawn from the synthetic chat with a fake model."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.evals import run_public_eval
from sarafan.llm.types import Completion, Request, Usage
from sarafan.prefilter import run_prefilter
from sarafan.review import MARKS, ReviewKind, read_review
from sarafan.synth import write
from sarafan.windows import WindowParams, run_windows
from sarafan.workspace import init_workspace, open_workspace
from tests.test_cards import CardProvider

runner = CliRunner()


class SomeEmpty(CardProvider):
    """The fake model, but about a third of the windows give no card."""

    def complete(self, request: Request) -> Completion:
        completion = super().complete(request)
        if request.schema_name != "cards" or sum(map(ord, request.turns[0].text)) % 3:
            return completion
        text = json.dumps({"cards": [], "reason": "small talk only"})
        return Completion(text=text, usage=Usage(input=1000, output=10))


@pytest.fixture(scope="module")
def chat(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The eval chat with cards from the fake model; review commands only read it."""
    root = tmp_path_factory.mktemp("review")
    run_public_eval(root / "chat", root / "cache.jsonl", live=True, provider=SomeEmpty())
    return root / "chat" / "result.json"


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # The review fingerprints requests with the configured provider; the
    # cards came from the fake one.
    monkeypatch.setattr("sarafan.llm.factory.offline_provider", lambda _settings: SomeEmpty())


def _write(chat: Path, kind: str, *options: str) -> Path:
    result = runner.invoke(app, ["review", "write", str(chat), kind, "--force", *options])
    assert result.exit_code == 0, result.output
    return chat.parent / ".sarafan" / f"review_{kind}.txt"


@pytest.mark.parametrize("kind", list(ReviewKind))
def test_write_a_sample(chat: Path, kind: ReviewKind) -> None:
    path = _write(chat, kind, "--size", "3")
    text = path.read_text("utf-8")
    assert text.count("\n=== ") == 3
    for name in MARKS[kind]:
        assert text.count(f"\nmark {name}: \n") == 3
    again = _write(chat, kind, "--size", "3")
    assert again.read_text("utf-8") == text  # the same seed, the same sample
    totals = read_review(path, kind)
    assert totals.items == 3
    assert all(counts == {"unmarked": 3} for counts in totals.marks.values())


def test_samples_follow_their_kind(chat: Path) -> None:
    cards = _write(chat, "cards").read_text("utf-8")
    assert "--- messages" in cards
    losses = _write(chat, "losses").read_text("utf-8")
    assert "--- no cards: small talk only" in losses
    merges = _write(chat, "merges", "--size", "2").read_text("utf-8")
    assert merges.count("kept, from ") == 2
    assert "dropped, from " in merges


def test_an_existing_sample_is_kept(chat: Path) -> None:
    _write(chat, "cards", "--size", "2")
    result = runner.invoke(app, ["review", "write", str(chat), "cards"])
    assert result.exit_code == 1
    assert "--force" in result.output


def test_totals_count_the_marks(chat: Path) -> None:
    path = _write(chat, "cards", "--size", "3")
    text = path.read_text("utf-8")
    for value in ("y", " No ", "yes"):
        text = text.replace("mark faithful: \n", f"mark faithful: {value}\n", 1)
    text = text.replace("mark noise: \n", "mark noise: n\n", 1)
    path.write_text(text, "utf-8")
    result = runner.invoke(app, ["review", "totals", str(chat), "cards"])
    assert result.exit_code == 0, result.output
    assert "3 items" in result.output
    assert "faithful: yes 2, no 1, unmarked 0, 67% yes of marked" in result.output
    assert "noise: yes 0, no 1, unmarked 2, 0% yes of marked" in result.output


@pytest.mark.parametrize(
    ("line", "error"),
    [("mark faithful: maybe", "write y or n, not 'maybe'"), ("mark lost: y", "unknown mark")],
)
def test_totals_reject_bad_marks(chat: Path, line: str, error: str) -> None:
    path = _write(chat, "cards", "--size", "1")
    path.write_text(path.read_text("utf-8") + line + "\n", "utf-8")
    result = runner.invoke(app, ["review", "totals", str(chat), "cards"])
    assert result.exit_code == 1
    assert error in result.output


def test_totals_need_a_sample(tmp_path: Path, chat: Path) -> None:
    path = chat.parent / ".sarafan" / "review_merges.txt"
    path.unlink(missing_ok=True)
    result = runner.invoke(app, ["review", "totals", str(chat), "merges"])
    assert result.exit_code == 1
    assert "sarafan review write" in result.output


def test_nothing_to_sample(tmp_path: Path) -> None:
    export, _ = write(1, tmp_path)
    init_workspace(export)
    workspace = open_workspace(export)
    run_prefilter(workspace)
    result = runner.invoke(app, ["review", "write", str(export), "cards"])
    assert result.exit_code == 1
    assert "run `sarafan windows` first" in result.output
    with workspace.open_store() as store:
        run_windows(store, WindowParams.from_config(workspace.config))
    result = runner.invoke(app, ["review", "write", str(export), "cards"])
    assert result.exit_code == 1
    assert "run `sarafan cards` first" in result.output
