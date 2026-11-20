import datetime as dt
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.config import load_config, write_config
from sarafan.models import StoredMessage, TopicStatus
from sarafan.prefilter import run_prefilter
from sarafan.synth import GroundTruth, write
from sarafan.synth.evaluate import window_together_share
from sarafan.windows import (
    MAIN_STREAM,
    MAX_CONTEXT,
    WindowParams,
    WindowsResult,
    _index,
    _starts,
    build_windows,
    context_for,
    evaluate_windows,
    run_windows,
)
from sarafan.workspace import Workspace, init_workspace, open_workspace
from tests.conftest import ExportFactory, raw_message

START = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)


def msg(
    message_id: int,
    *,
    reply: int | None = None,
    topic: tuple[TopicStatus, int | None] = ("none", None),
    dropped: str | None = None,
    text: str = "text",
) -> StoredMessage:
    return StoredMessage(
        message_id=message_id,
        date=START + dt.timedelta(minutes=message_id),
        from_id=f"user{message_id % 7}",
        author=f"user_{message_id % 7}",
        reply_to_message_id=reply,
        text=text,
        drop_reason=dropped,
        topic_status=topic[0],
        topic_id=topic[1],
    )


def ids(params: WindowParams, messages: list[StoredMessage]) -> list[list[int]]:
    return [w.message_ids for w in build_windows(messages, params)]


@pytest.mark.parametrize(
    ("count", "starts"),
    [(1, [0]), (60, [0]), (61, [0, 40]), (100, [0, 40]), (101, [0, 40, 80]), (0, [0])],
)
def test_fixed_start_positions(count: int, starts: list[int]) -> None:
    assert _starts(count, WindowParams()) == starts


def test_windows_overlap_and_cover_the_stream() -> None:
    messages = [msg(i) for i in range(1, 11)]
    assert ids(WindowParams(size=4, step=3), messages) == [
        [1, 2, 3, 4],
        [4, 5, 6, 7],
        [7, 8, 9, 10],
    ]


def test_streams_and_dropped_messages() -> None:
    engine: tuple[TopicStatus, int | None] = ("topic", 100)
    messages = [
        msg(1),
        msg(2, topic=engine),
        msg(3, topic=("unknown", None)),
        msg(4, dropped="sticker"),
        msg(5, topic=engine),
    ]
    windows = build_windows(messages, WindowParams())
    assert [(w.stream, w.message_ids) for w in windows] == [
        (MAIN_STREAM, [1, 3]),  # no topic and unknown topic share one stream
        ("topic:100", [2, 5]),
    ]


def ctx(run: list[int], messages: list[StoredMessage]) -> list[int]:
    index = _index(messages)
    return context_for([index.by_id[i] for i in run], index)


def test_context_follows_replies_up_the_chain() -> None:
    messages = [
        msg(1),
        msg(2, reply=1),
        msg(3, reply=2, dropped="sticker"),
        msg(10, reply=3),  # through the dropped sticker to 2, then to 1
        msg(11, reply=10),  # inside the window: no context
        msg(12, reply=999),  # target not stored
    ]
    assert ctx([10, 11, 12], messages) == [1, 2]
    # Two steps at most.
    chain = [msg(1), msg(2, reply=1), msg(3, reply=2), msg(10, reply=3)]
    assert ctx([10], chain) == [2, 3]


def test_context_includes_late_replies_to_window_messages() -> None:
    messages = [
        msg(1),
        msg(2),
        msg(500, reply=1),  # a late answer, outside the window
        msg(600, reply=2, dropped="sticker"),  # dropped: not attached
        msg(700, reply=500),  # a reply to the answer, not to a window message
    ]
    assert ctx([1, 2], messages) == [500]


def test_context_is_capped_nearest_first() -> None:
    messages = [msg(i) for i in range(1, 41)]
    messages += [msg(100 + i, reply=i) for i in range(1, 41)]
    context = ctx([100 + i for i in range(1, 41)], messages)
    assert len(context) == MAX_CONTEXT
    assert context == list(range(41 - MAX_CONTEXT, 41))  # the latest targets are nearest
    result = evaluate_windows(messages, WindowParams(size=40, step=40))
    # Both windows hit the cap: the targets see 40 replies, the replies 40 targets.
    assert result.context_cut == 2 * (40 - MAX_CONTEXT)
    assert result.windows_capped == 2


def test_window_over_the_token_limit_is_halved() -> None:
    messages = [msg(i, text="word " * 500) for i in range(1, 9)]  # about 1,000 tokens each
    params = WindowParams(size=8, step=8, max_tokens=2500)
    assert ids(params, messages) == [[1, 2], [3, 4], [5, 6], [7, 8]]
    assert all(w.tokens <= 2500 for w in build_windows(messages, params))


def test_content_hash_follows_texts_links_and_context() -> None:
    base = [msg(1), msg(2), msg(3, reply=1)]
    params = WindowParams(size=2, step=1)

    def hashes(messages: list[StoredMessage]) -> list[str]:
        return [w.content_hash for w in build_windows(messages, params)]

    assert hashes(base) == hashes([msg(1), msg(2), msg(3, reply=1)])
    assert hashes(base)[1] != hashes([msg(1), msg(2), msg(3, reply=2)])[1]
    assert hashes(base)[1] != hashes([msg(1, text="other"), msg(2), msg(3, reply=1)])[1]


def test_hash_covers_input_text_authors_and_replies_even_with_the_same_message_ids() -> None:
    messages = [msg(1), msg(2, reply=1), msg(3, reply=1)]
    params = WindowParams(size=2, step=2)
    original = build_windows(messages, params)[0]
    assert original.message_ids == [1, 2]
    assert original.context_ids == [3]
    for index, reply in ((1, None), (2, 2)):
        for change in ({"reply_to_message_id": reply}, {"text": "changed"}, {"author": "user_99"}):
            updated = messages.copy()
            updated[index] = updated[index].model_copy(update=change)
            window = build_windows(updated, params)[0]
            assert window.message_ids == original.message_ids
            assert window.context_ids == original.context_ids
            assert window.content_hash != original.content_hash


def test_newer_export_changes_only_the_last_window(make_export: ExportFactory) -> None:
    export = make_export(messages=[raw_message(i) for i in range(1, 91)])
    init_workspace(export)
    workspace = open_workspace(export)
    run_prefilter(workspace)
    params = WindowParams()  # windows start at positions 0, 40, 80, ...
    with workspace.open_store() as store:
        assert run_windows(store, params) == WindowsResult(2, 2, 0, 0, 0)
        assert run_windows(store, params) == WindowsResult(2, 0, 0, 2, 0)
        before = {w.window_id: w for w in store.load_windows()}
    assert before["41-90"].message_ids == list(range(41, 91))  # the last window is partial
    make_export(messages=[raw_message(i) for i in range(1, 131)])
    run_prefilter(workspace)
    with workspace.open_store() as store:
        # The partial last window 41-90 is replaced by 41-100; 81-130 is new.
        assert run_windows(store, params) == WindowsResult(3, 2, 0, 1, 1)
        after = {w.window_id: w for w in store.load_windows()}
    assert after["1-60"] == before["1-60"]
    assert "41-90" not in after  # the partial last window grew
    assert after["41-100"].message_ids == list(range(41, 101))
    assert after["81-130"].message_ids == list(range(81, 131))


def test_evaluate_windows() -> None:
    messages = [msg(i) for i in range(1, 21)]
    messages += [msg(20 + i, reply=i) for i in range(1, 21)]  # replies 20 messages later
    result = evaluate_windows(messages, WindowParams(size=10, step=10))
    assert (result.replies, result.covered) == (20, 20)  # all through context
    assert result.hidden == 2
    assert result.hidden_share == 0.0  # the targets are never inside the reply's window
    assert result.windows == 4
    assert result.overlap == pytest.approx(1.0)
    assert (result.context_cut, result.windows_capped) == (0, 0)
    close = [msg(1), msg(2, reply=1)] * 1
    assert evaluate_windows(close, WindowParams()).covered_share == 1.0


def test_synthetic_questions_and_answers_share_windows(tmp_path: Path) -> None:
    export_path, truth_path = write(42, tmp_path)
    truth = GroundTruth.model_validate_json(truth_path.read_text("utf-8"))
    init_workspace(export_path)
    workspace = open_workspace(export_path)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        windows = build_windows(store.load_messages(), WindowParams())
    assert window_together_share(truth, windows) == 1.0  # a small chat fits few windows
    small = build_windows(_messages(workspace), WindowParams(size=10, step=5))
    print(f"small windows: Q+A together {window_together_share(truth, small):.0%}")
    assert window_together_share(truth, small) >= 0.8


def _messages(workspace: Workspace) -> list[StoredMessage]:
    with workspace.open_store() as store:
        return store.load_messages()


def test_windows_command_and_stats(make_export: ExportFactory) -> None:
    runner = CliRunner()
    export = make_export(messages=[raw_message(i) for i in range(1, 101)])
    assert runner.invoke(app, ["init", str(export)]).exit_code == 0
    before = runner.invoke(app, ["windows", str(export)])
    assert before.exit_code == 1
    assert "run `sarafan prefilter` first" in before.output
    assert runner.invoke(app, ["prefilter", str(export)]).exit_code == 0
    result = runner.invoke(app, ["windows", str(export)])
    assert result.output.strip() == "windows: 2 (new 2, changed 0, unchanged 0, removed 0)"
    evaluation = runner.invoke(app, ["windows", str(export), "--evaluate"])
    assert evaluation.output.splitlines()[0] == "evaluation (nothing stored)"
    assert "  overlap factor: 1.20" in evaluation.output
    assert "  context messages cut by the cap: 0 in 0 windows" in evaluation.output
    stats = runner.invoke(app, ["stats", str(export)]).output.splitlines()
    assert any(line.startswith("  windows: 2 in 1 streams") for line in stats)


def test_window_settings(make_export: ExportFactory) -> None:
    export = make_export()
    init_workspace(export)
    path = export.parent / "sarafan.toml"
    config = load_config(path)
    assert WindowParams.from_config(config) == WindowParams(60, 40, 12_000)
    with pytest.raises(ValueError, match="window_step must not exceed window_size"):
        config.model_validate(config.model_dump() | {"window_size": 10, "window_step": 20})
    write_config(path, config.model_copy(update={"window_size": 30, "window_step": 20}))
    assert WindowParams.from_config(load_config(path)).size == 30


def test_halving_never_yields_two_windows_with_one_id(make_export: ExportFactory) -> None:
    # Halves of one window can start where the next window starts (review repro).
    long_head = [msg(i, text="x" * 800) for i in range(1, 31)]
    params = WindowParams(size=60, step=30, max_tokens=6000)
    for messages in (
        long_head + [msg(i, text="short text") for i in range(31, 121)],
        [msg(i, text="x" * 400) for i in range(1, 121)],
    ):
        windows = build_windows(messages, params)
        assert len({w.window_id for w in windows}) == len(windows)
        assert len({tuple(w.message_ids) for w in windows}) == len(windows)
        covered = sorted({i for w in windows for i in w.message_ids})
        assert covered == list(range(1, 121))
    export = make_export(messages=[raw_message(i, text="x" * 400) for i in range(1, 121)])
    init_workspace(export)
    workspace = open_workspace(export)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        result = run_windows(store, params)
        stored = store.load_windows()
        assert result.total == len(stored)
        assert run_windows(store, params).unchanged == result.total
