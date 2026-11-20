"""`sarafan topics` with a fake provider on the synthetic chat."""

import datetime as dt
import json
import time
import tomllib
import zlib
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.config import TopicSpec, load_config, write_config
from sarafan.llm.client import LLMClient
from sarafan.llm.types import Completion, LLMError, Prices, Request, Usage
from sarafan.models import StoredMessage, Window
from sarafan.prefilter import run_prefilter
from sarafan.synth import write
from sarafan.topics import (
    PROPOSAL_FILE_NAME,
    WINDOW_CHARS,
    MergeAnswer,
    TopicMerge,
    TopicProposal,
    _apply,
    merge_request,
    portion_request,
    propose_topics,
    render_window,
    select_sample,
    write_proposal,
)
from sarafan.windows import WindowParams, run_windows
from sarafan.workspace import Workspace, init_workspace, open_workspace

START = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
PRICES = Prices(input=1.0, output=10.0, cache_read=0.1, cache_write=1.25)


def _message(message_id: int, text: str = "a question with several words") -> StoredMessage:
    return StoredMessage(
        message_id=message_id,
        date=START + dt.timedelta(hours=message_id),
        from_id=f"user{message_id}",
        author=f"user_{message_id}",
        text=text,
    )


def _window(*ids: int) -> Window:
    return Window(
        stream="main",
        message_ids=list(ids),
        context_ids=[],
        tokens=10,
        content_hash=f"h{ids[0]}",
    )


def test_sample_is_spread_over_time() -> None:
    windows = [_window(i) for i in range(1, 101)]
    sample = select_sample(list(reversed(windows)), 10)
    assert [w.first_id for w in sample] == [1, 11, 21, 31, 41, 51, 61, 71, 81, 91]
    assert len(select_sample(windows, 1000)) == 100


def test_render_window_uses_pseudonyms_skips_tiny_and_shortens() -> None:
    messages = {
        1: _message(1, "a question with several words"),
        2: _message(2, "ok thanks"),  # a few words: left out
        3: _message(3, "x " * 3000),
    }
    text = render_window(_window(1, 2, 3), messages)
    assert text.startswith("user_1: a question with several words\nuser_3: x x")
    assert "ok thanks" not in text
    assert text.endswith(" [...]")
    assert len(text) <= WINDOW_CHARS + 6


def test_prompts_carry_context() -> None:
    existing = [TopicSpec(title="Engine", description="Oil and filters")]
    fresh = portion_request(["user_1: hi"], "Example Roadster owners", ["Flood", "Engine"], [])
    assert "The chat is about: Example Roadster owners" in fresh.instructions
    assert "forum with these sections" in fresh.instructions
    assert "There is no topic list yet." in fresh.instructions
    assert "Excerpt 1:\nuser_1: hi" in fresh.turns[0].text
    update = portion_request(["user_1: hi"], "", [], existing)
    assert "- Engine: Oil and filters" in update.instructions
    assert "Propose only topics that are missing" in update.instructions
    assert "The chat is about" not in update.instructions
    merge = merge_request(
        [TopicProposal(title="Tyres", description="Sizes")],
        description="",
        forum_titles=[],
        existing=existing,
        min_topics=15,
        max_topics=25,
    )
    assert "Never rename a current topic" in merge.instructions
    assert "15 to 25 topics" in merge.instructions
    assert json.loads(merge.turns[0].text.removeprefix("Proposed topics:\n"))[0]["title"] == "Tyres"
    assert "in the language of the messages" in fresh.instructions
    assert "in the language of the proposals" in merge.instructions


def test_prompts_name_the_language_when_it_is_set() -> None:
    portion = portion_request(["user_1: hi"], "", [], [], "Russian")
    assert "Write titles and descriptions in Russian. Do not propose" in portion.instructions
    merge = merge_request(
        [TopicProposal(title="Tyres", description="Sizes")],
        description="",
        forum_titles=[],
        existing=[],
        min_topics=15,
        max_topics=25,
        language="Russian",
    )
    assert "Write titles and descriptions in Russian. Do not include" in merge.instructions


def test_apply_keeps_titles_merges_and_filters() -> None:
    existing = [
        TopicSpec(title="Engine", description="e"),
        TopicSpec(title="Oil", description="o"),
        TopicSpec(title="Tyres", description="t"),
    ]
    answer = MergeAnswer(
        additions=[
            TopicProposal(title="Brakes", description="b"),
            TopicProposal(title="brakes ", description="duplicate"),
            TopicProposal(title="Other", description="reserved"),
            TopicProposal(title="Misc", description="reserved, also the misc title"),
            TopicProposal(title="Tyres", description="already there"),
        ],
        merges=[
            TopicMerge(
                merged_titles=["Engine", "oil"],
                into=TopicProposal(title="Engine and oil", description="eo"),
            ),
            TopicMerge(  # a rename disguised as a merge: ignored
                merged_titles=["Tyres"], into=TopicProposal(title="Wheels", description="w")
            ),
            TopicMerge(  # unknown titles: ignored
                merged_titles=["Ghost", "Phantom"], into=TopicProposal(title="X", description="x")
            ),
        ],
    )
    result = _apply(answer, existing, "Misc", sample=10, portions=1)
    assert [(t.title, t.description) for t in result.topics] == [
        ("Engine and oil", "eo"),
        ("Tyres", "t"),
        ("Brakes", "b"),
    ]
    assert result.added == ["Brakes"]
    assert result.merged == [(["Engine", "Oil"], "Engine and oil")]


def test_merges_are_ignored_without_a_current_list() -> None:
    answer = MergeAnswer(
        additions=[TopicProposal(title="Engine", description="e")],
        merges=[
            TopicMerge(merged_titles=["A", "B"], into=TopicProposal(title="C", description=""))
        ],
    )
    assert [t.title for t in _apply(answer, [], "Misc", 1, 1).topics] == ["Engine"]


# The stage on the synthetic chat


class TopicProvider:
    """Answers portion requests with a few proposals and merges them by title."""

    model = "fake-model"

    def __init__(self) -> None:
        self.requests: list[Request] = []

    def options(self) -> dict[str, object]:
        return {}

    def complete(self, request: Request) -> Completion:
        self.requests.append(request)
        if request.schema_name == "topic_proposals":
            n = len(self.requests)
            topics = [
                {"title": "Engine", "description": "Oil, filters"},
                {"title": f"Topic {n}", "description": "Something"},
                {"title": "Other", "description": "must be dropped"},
            ]
            text = json.dumps({"topics": topics})
        else:
            proposals = json.loads(request.turns[0].text.removeprefix("Proposed topics:\n"))
            titles = sorted({p["title"] for p in proposals})
            additions = [{"title": t, "description": "merged"} for t in titles]
            text = json.dumps({"additions": additions, "merges": []})
        return Completion(text=text, usage=Usage(input=1000, output=100))

    def count_input_tokens(self, request: Request) -> int:
        return 5000


@pytest.fixture
def synthetic(tmp_path: Path) -> Workspace:
    export_path, _ = write(42, tmp_path)
    initialized = init_workspace(export_path)
    write_config(
        export_path.parent / "sarafan.toml",
        initialized.config.model_copy(update={"window_size": 10, "window_step": 5}),
    )
    workspace = open_workspace(export_path)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        run_windows(store, WindowParams.from_config(workspace.config))
    return workspace


def _run(workspace: Workspace, provider: TopicProvider, **options: Any) -> Any:
    with workspace.open_store() as store:
        client = LLMClient(
            provider,
            PRICES,
            store.llm,
            store.llm,
            stage="topics",
            concurrency=options.pop("concurrency", 1),
            budget=options.pop("budget", None),
        )
        result = propose_topics(
            store,
            client,
            description="Example Roadster owners",
            existing=options.pop("existing", []),
            misc_title="Misc",
            **options,
        )
    return result, client


def test_propose_topics_in_portions_then_merge(
    synthetic: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.topics.PORTION_WINDOWS", 10)
    provider = TopicProvider()
    result, client = _run(synthetic, provider, sample_size=25)
    assert (result.sample, result.portions) == (25, 3)
    names = [r.schema_name for r in provider.requests]
    assert names == ["topic_proposals"] * 3 + ["topic_list"]
    # "Other" never reaches the merge request or the result.
    assert "Other" not in provider.requests[-1].turns[0].text
    assert [t.title for t in result.topics] == ["Engine", "Topic 1", "Topic 2", "Topic 3"]
    assert client.summary.requests == 4

    again = TopicProvider()
    _, cached = _run(synthetic, again, sample_size=25)
    assert again.requests == []  # every answer comes from the cache
    assert cached.summary.cache_hits == 4


class ConcurrentTopicProvider(TopicProvider):
    """Proposals named after the portion, answered after a delay that differs per portion."""

    def __init__(self, invalid_portion: int | None = None) -> None:
        super().__init__()
        self.invalid_portion = invalid_portion
        self.counted: list[Request] = []  # requests priced in a dry run

    def count_input_tokens(self, request: Request) -> int:
        self.counted.append(request)
        return 5000

    def complete(self, request: Request) -> Completion:
        if request.schema_name != "topic_proposals":
            return super().complete(request)
        self.requests.append(request)
        text = request.turns[0].text
        portion = zlib.crc32(text.encode()) % 1000
        time.sleep(portion % 7 / 200)
        if portion == self.invalid_portion:
            return Completion(text="{}", usage=Usage(input=1000, output=100))
        topics = [{"title": f"Topic {portion}", "description": "Something"}]
        return Completion(text=json.dumps({"topics": topics}), usage=Usage(input=1000, output=100))


def test_concurrent_portions_give_the_same_list(synthetic: Workspace, tmp_path: Path) -> None:
    export_path, _ = write(42, tmp_path / "again")
    init_workspace(export_path)
    other = open_workspace(export_path)
    run_prefilter(other)
    with other.open_store() as store:
        run_windows(store, WindowParams(size=10, step=5))
    one, many = ConcurrentTopicProvider(), ConcurrentTopicProvider()
    progress: list[int] = []
    first, _ = _run(synthetic, one, sample_size=40, concurrency=1)
    second, _ = _run(
        other,
        many,
        sample_size=40,
        concurrency=4,
        progress=lambda done, total, cost: progress.append(done),
    )
    assert first.topics == second.topics
    assert one.requests[-1] == many.requests[-1]  # the same merge request
    assert progress == list(range(1, second.portions + 1))


def test_a_failed_portion_fails_the_run(synthetic: Workspace) -> None:
    probe = ConcurrentTopicProvider()
    _run(synthetic, probe, sample_size=30, dry_run=True)  # sees the requests, sends nothing
    first_portion = zlib.crc32(probe.counted[0].turns[0].text.encode()) % 1000
    provider = ConcurrentTopicProvider(invalid_portion=first_portion)
    with pytest.raises(LLMError, match="no valid answer"):
        _run(synthetic, provider, sample_size=30, concurrency=3)
    # The other portions were answered and cached: a rerun sends only the failed one.
    again = ConcurrentTopicProvider()
    _run(synthetic, again, sample_size=30, concurrency=3)
    assert [r.schema_name for r in again.requests] == ["topic_proposals", "topic_list"]


def test_topics_command_says_how_to_resume(
    synthetic: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: TopicProvider())
    result = CliRunner().invoke(app, ["topics", str(synthetic.export), "--budget", "0"])
    assert result.exit_code == 1
    assert "finished portions are kept, run the same command again" in result.output


def test_topics_command_on_ctrl_c(synthetic: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    class Interrupted(TopicProvider):
        def complete(self, request: Request) -> Completion:
            raise KeyboardInterrupt

    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: Interrupted())
    result = CliRunner().invoke(app, ["topics", str(synthetic.export)])
    assert result.exit_code == 130
    assert "interrupted; finished portions are kept" in result.output


def test_existing_topics_change_the_requests(synthetic: Workspace) -> None:
    _run(synthetic, TopicProvider(), sample_size=30)
    provider = TopicProvider()
    existing = [TopicSpec(title="Engine", description="Oil")]
    result, _ = _run(synthetic, provider, sample_size=30, existing=existing)
    assert len(provider.requests) == 4  # 3 portions + merge, none from the earlier answers
    assert result.topics[0] == existing[0]  # the current title and description stay


def test_dry_run_sends_nothing(synthetic: Workspace) -> None:
    provider = TopicProvider()
    result, client = _run(synthetic, provider, sample_size=25, dry_run=True)
    assert provider.requests == []
    assert result.estimated_cost == pytest.approx(client.summary.estimated_cost)
    assert result.estimated_cost > 0


def test_needs_windows(make_export: Any) -> None:
    export = make_export()
    init_workspace(export)
    workspace = open_workspace(export)
    run_prefilter(workspace)
    with pytest.raises(Exception, match="run `sarafan windows` first"):
        _run(workspace, TopicProvider())


def test_topics_command(synthetic: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sarafan.llm.factory.make_provider", lambda settings: TopicProvider())
    runner = CliRunner()
    export = str(synthetic.export)
    before = (synthetic.root / "sarafan.toml").read_text("utf-8")

    dry = runner.invoke(app, ["topics", export, "--sample", "25", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "estimated cost: $" in dry.output
    assert not (synthetic.root / PROPOSAL_FILE_NAME).exists()

    result = runner.invoke(app, ["topics", export, "--sample", "25"])
    assert result.exit_code == 0, result.output
    assert "sample: 25 windows in 3 portions" in result.output
    assert " + Engine: merged" in result.output
    proposal = synthetic.root / PROPOSAL_FILE_NAME
    assert "Copy what you accept" in proposal.read_text("utf-8")
    # The proposal file uses sarafan.toml syntax for the topics list.
    assert '{title = "Engine", description = "merged"}' in proposal.read_text("utf-8")
    assert (synthetic.root / "sarafan.toml").read_text("utf-8") == before
    assert load_config(synthetic.root / "sarafan.toml").topics == []


def test_topics_command_errors(synthetic: Workspace, tmp_path: Path) -> None:
    runner = CliRunner()
    export = str(synthetic.export)
    sizes = runner.invoke(app, ["topics", export, "--min-topics", "9", "--max-topics", "3"])
    assert sizes.exit_code == 1
    assert "--min-topics must not exceed --max-topics" in sizes.output
    replay = runner.invoke(app, ["topics", export, "--replay", str(tmp_path / "empty.jsonl")])
    assert replay.exit_code == 1
    assert "replay mode" in replay.output


def test_proposal_file_lists_merges(tmp_path: Path) -> None:
    existing = [TopicSpec(title="Engine"), TopicSpec(title="Oil")]
    answer = MergeAnswer(
        additions=[TopicProposal(title="Brakes", description="b")],
        merges=[
            TopicMerge(
                merged_titles=["Engine", "Oil"], into=TopicProposal(title="Engine", description="")
            )
        ],
    )
    path = tmp_path / PROPOSAL_FILE_NAME
    write_proposal(path, _apply(answer, existing, "Misc", 1, 1))
    text = path.read_text("utf-8")
    assert "# Merge: Engine, Oil -> Engine" in text
    assert "# New: Brakes" in text
    assert load_config_topics(path) == ["Engine", "Brakes"]


def load_config_topics(path: Path) -> list[str]:
    return [t["title"] for t in tomllib.loads(path.read_text("utf-8"))["topics"]]


def test_merges_that_would_drop_current_topics_are_skipped() -> None:
    existing = [TopicSpec(title=t) for t in ("A", "B", "C", "D")]
    answer = MergeAnswer(
        additions=[],
        merges=[
            TopicMerge(merged_titles=["A", "B"], into=TopicProposal(title="Other", description="")),
            TopicMerge(merged_titles=["A", "C"], into=TopicProposal(title=" ", description="")),
            TopicMerge(merged_titles=["B", "C"], into=TopicProposal(title="BC", description="")),
            TopicMerge(merged_titles=["C", "D"], into=TopicProposal(title="CD", description="")),
        ],
    )
    result = _apply(answer, existing, "Misc", 1, 1)
    # Reserved and empty targets are skipped; C is merged once, into BC.
    assert [t.title for t in result.topics] == ["A", "BC", "D"]
    assert result.merged == [(["B", "C"], "BC")]
