import dataclasses
import datetime as dt
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.episodes import (
    SAMPLE_FILE_NAME,
    AssemblyParams,
    AssemblyResult,
    assemble,
    content_hash,
    episode_stats,
    evaluate,
    run_episodes,
    write_sample,
)
from sarafan.models import Card, Episode, StoredMessage, TopicStatus
from sarafan.prefilter import run_prefilter
from sarafan.synth import GroundTruth, write
from sarafan.synth.evaluate import episode_quality
from sarafan.workspace import Workspace, init_workspace, open_workspace
from tests.conftest import ExportFactory, raw_message

START = dt.datetime(2024, 3, 1, 10, tzinfo=dt.UTC)
WINDOW = dt.timedelta(minutes=30)


def msg(
    message_id: int,
    minute: float,
    author: str = "a",
    *,
    reply: int | None = None,
    topic: tuple[TopicStatus, int | None] = ("none", None),
    dropped: str | None = None,
    text: str = "text",
) -> StoredMessage:
    return StoredMessage(
        message_id=message_id,
        date=START + dt.timedelta(minutes=minute),
        from_id=f"user{author}",
        author=f"user_{author}",
        reply_to_message_id=reply,
        text=text,
        link=f"https://t.me/c/1/{message_id}",
        drop_reason=dropped,
        topic_status=topic[0],
        topic_id=topic[1],
    )


def groups(messages: list[StoredMessage], max_messages: int = 40) -> list[list[int]]:
    return [e.message_ids for e in assemble(messages, AssemblyParams(WINDOW, max_messages))]


# Rules


def test_linked_reply_joins_however_late() -> None:
    messages = [msg(1, 0, "a"), msg(2, 5, "b"), msg(3, 600, "c", reply=1)]
    assert groups(messages) == [[1, 2, 3]]


def test_dropped_messages_carry_the_chain_only() -> None:
    messages = [
        msg(1, 0, "a"),
        msg(2, 100, "b", reply=1, dropped="sticker"),
        msg(3, 200, "c", reply=2),  # reply to the sticker
        msg(4, 300, "d", dropped="sticker"),  # no link: belongs nowhere
        msg(5, 301, "e", reply=4),  # its target has no episode
    ]
    assert groups(messages) == [[1, 3], [5]]


def test_same_author_wins_over_more_recent_episode() -> None:
    messages = [
        msg(1, 0, "a"),
        msg(2, 1, "b", reply=None),  # joins 1 by rule 3
        msg(3, 100, "c"),  # new episode, the first one went quiet
        msg(4, 101, "d", reply=None),  # joins 3
        msg(5, 102, "a", reply=1),  # late linked reply revives episode 1
        msg(6, 103, "d"),  # author d wrote in episode 3: rule 2 beats recency
        msg(7, 104, "e"),  # nobody known: most recently active is episode 3
    ]
    assert groups(messages) == [[1, 2, 5], [3, 4, 6, 7]]


def test_late_reply_reactivates_episode_for_unlinked_messages() -> None:
    messages = [msg(1, 0, "a"), msg(2, 300, "b", reply=1), msg(3, 310, "c")]
    assert groups(messages) == [[1, 2, 3]]


def test_new_episode_after_the_window() -> None:
    messages = [msg(1, 0, "a"), msg(2, 30, "a"), msg(3, 61, "a")]
    assert groups(messages) == [[1, 2], [3]]


def test_topics_are_hard_boundaries() -> None:
    engine: tuple[TopicStatus, int | None] = ("topic", 100)
    tyres: tuple[TopicStatus, int | None] = ("topic", 200)
    messages = [
        msg(1, 0, "a", topic=engine),
        msg(2, 1, "a", topic=tyres),  # same author, other topic
        msg(3, 2, "b", topic=engine),
        msg(4, 3, "c"),  # no topic
        msg(5, 4, "a", topic=tyres),
        msg(6, 5, "d"),
    ]
    episodes = assemble(messages, AssemblyParams(WINDOW, 40))
    assert [(e.message_ids, e.topic_status, e.topic_id) for e in episodes] == [
        ([1, 3], "topic", 100),
        ([2, 5], "topic", 200),
        ([4, 6], "none", None),
    ]


def test_unknown_topic_follows_reply_chain_only() -> None:
    unknown: tuple[TopicStatus, int | None] = ("unknown", None)
    messages = [
        msg(1, 0, "a", reply=900, topic=unknown),  # broken chain: own episode
        msg(2, 1, "a", reply=901, topic=unknown),  # same author, still its own
        msg(3, 2, "b", reply=1, topic=unknown),  # real reply joins 1
        msg(4, 3, "c"),  # no topic: never joins unknown episodes
    ]
    assert groups(messages) == [[1, 3], [2], [4]]


def test_reply_to_missing_message_falls_back_to_time() -> None:
    messages = [msg(1, 0, "a"), msg(2, 5, "b", reply=900)]
    assert groups(messages) == [[1, 2]]


def test_late_reply_stays_with_its_target_when_cut() -> None:
    # 45 messages a minute apart, then a reply to message 10 two days later.
    messages = [msg(i, i, f"p{i % 5}") for i in range(1, 46)]
    messages.append(msg(100, 3000, "late", reply=10))
    parts = groups(messages)
    assert all(len(part) <= 40 for part in parts)
    assert any({10, 100} <= set(part) for part in parts)
    # The cut goes at a pause no link crosses, near the middle of what is left.
    assert parts == [list(range(1, 10)), [*range(10, 46), 100]]


def test_uncrossed_pause_beats_a_larger_crossed_one() -> None:
    messages = [
        msg(1, 0, "a"),
        msg(2, 1, "b"),
        msg(3, 50, "c", reply=1),  # 49-minute pause, crossed by the link 3 -> 1
        msg(4, 51, "d"),  # a 1-minute pause no link crosses
        msg(5, 52, "e", reply=4),
    ]
    assert groups(messages, max_messages=4) == [[1, 2, 3], [4, 5]]


def test_link_through_a_dropped_message_is_not_cut() -> None:
    messages = [
        msg(1, 0, "a"),
        msg(2, 1, "b"),
        msg(3, 2, "c"),
        msg(4, 600, "d", reply=3, dropped="sticker"),
        msg(5, 601, "e", reply=4),  # answers 3 through the sticker
    ]
    # Without following the sticker, the 10-hour pause would separate 5.
    assert groups(messages, max_messages=3) == [[1, 2], [3, 5]]


def test_oversized_episode_is_cut_at_largest_pause() -> None:
    messages = [
        msg(1, 0, "a"),
        msg(2, 10, "b", reply=1),
        msg(3, 20, "c", reply=1),
        msg(4, 300, "d", reply=1),  # the largest pause is before this one
        msg(5, 301, "e", reply=1),
        msg(6, 302, "f", reply=1),
        msg(7, 303, "g", reply=1),
    ]
    # [4..7] still has 4 messages; its pauses are equal, so it is halved.
    assert groups(messages, max_messages=3) == [[1, 2, 3], [4, 5], [6, 7]]


def test_equal_pauses_cut_near_the_middle() -> None:
    messages = [msg(i, i * 10, reply=1 if i > 1 else None) for i in range(1, 6)]
    assert groups(messages, max_messages=4) == [[1, 2], [3, 4, 5]]


def test_flood_with_equal_timestamps_does_not_recurse() -> None:
    messages = [msg(i, 0, reply=1 if i > 1 else None) for i in range(1, 5001)]
    sizes = [len(ids) for ids in groups(messages, max_messages=40)]
    assert sum(sizes) == 5000
    assert max(sizes) <= 40
    assert min(sizes) > 20  # halving, not shaving single messages off


def test_episode_fields() -> None:
    messages = [msg(1, 0, "a"), msg(2, 5, "b"), msg(3, 7, "a", dropped="gif")]
    (episode,) = assemble(messages, AssemblyParams(WINDOW, 40))
    assert episode.episode_id == 1
    assert episode.participants == 2
    assert (episode.date_from, episode.date_to) == (START, START + dt.timedelta(minutes=5))
    assert episode.content_hash == content_hash(messages[:2])


def test_content_hash_follows_content() -> None:
    base = [msg(1, 0, "a"), msg(2, 5, "b")]
    assert content_hash(base) == content_hash([msg(1, 0, "a"), msg(2, 5, "b")])
    assert content_hash(base) != content_hash([msg(1, 0, "a"), msg(2, 5, "b", text="other")])
    assert content_hash(base) != content_hash([*base, msg(3, 6, "c")])
    assert content_hash(base) != content_hash([msg(1, 0, "a"), msg(2, 5, "b", reply=1)])


# Stage


def _workspace(make_export: ExportFactory, messages: list[dict[str, Any]]) -> Workspace:
    export = make_export(chat_id=1111111111, messages=messages)
    init_workspace(export)
    workspace = open_workspace(export)
    run_prefilter(workspace)
    return workspace


def _at(minute: int) -> dict[str, Any]:
    moment = START + dt.timedelta(minutes=minute)
    return {"date_unixtime": str(int(moment.timestamp()))}


CHAT = [
    raw_message(1, from_id="user1", **_at(0)),
    raw_message(2, from_id="user2", reply_to_message_id=1, **_at(2)),
    raw_message(3, from_id="user3", **_at(200)),
    raw_message(4, from_id="user4", **_at(400)),
]


def test_run_episodes_is_incremental(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, CHAT)
    assert run_episodes(workspace) == AssemblyResult(3, new=3, changed=0, unchanged=0, removed=0)
    assert run_episodes(workspace) == AssemblyResult(3, new=0, changed=0, unchanged=3, removed=0)
    with workspace.open_store() as store:
        before = {e.episode_id: e for e in store.load_episodes()}
        store.save_cards([_card(1), _card(3)])

    # A newer export: a late reply to message 3 and a new conversation.
    make_export(
        chat_id=1111111111,
        messages=[
            *CHAT,
            raw_message(5, from_id="user5", reply_to_message_id=3, **_at(900)),
            raw_message(6, from_id="user6", **_at(2000)),
        ],
    )
    run_prefilter(workspace)
    assert run_episodes(workspace) == AssemblyResult(4, new=1, changed=1, unchanged=2, removed=0)
    with workspace.open_store() as store:
        after = {e.episode_id: e for e in store.load_episodes()}
        cards = [c.episode_id for c in store.load_cards()]
    assert after[1] == before[1]
    assert after[3].message_ids == [3, 5]
    assert after[3].content_hash != before[3].content_hash
    assert cards == [1]  # the changed episode's card must be extracted again


def test_shrinking_limit_removes_and_adds_episodes(make_export: ExportFactory) -> None:
    messages = [
        raw_message(i, from_id=f"user{i}", reply_to_message_id=1 if i > 1 else None, **_at(i))
        for i in range(1, 5)
    ]
    workspace = _workspace(make_export, messages)
    run_episodes(workspace)
    config = workspace.config.model_copy(update={"episode_max_messages": 2})
    smaller = Workspace(export=workspace.export, config=config)
    # [1, 2, 3, 4] becomes [1, 2], [3, 4]: episode 1 changes, one is new.
    assert run_episodes(smaller) == AssemblyResult(2, new=1, changed=1, unchanged=0, removed=0)


def _card(episode_id: int) -> Card:
    return Card(
        chat_id=1111111111,
        episode_id=episode_id,
        kind="qa",
        question="q",
        answer="a",
        consensus="single",
        confirmations=0,
        objections=0,
        date_from=dt.date(2024, 3, 1),
        date_to=dt.date(2024, 3, 1),
        message_ids=[episode_id],
        source_links=["l"],
    )


def test_stats_and_sample(make_export: ExportFactory) -> None:
    workspace = _workspace(make_export, CHAT)
    run_episodes(workspace)
    with workspace.open_store() as store:
        stats = episode_stats(store)
    assert (stats.episodes, stats.messages) == (3, 4)
    assert stats.sizes == {"1": 2, "2": 1, "3-5": 0, "6-10": 0, "11-20": 0, "21+": 0}
    assert stats.single_share == pytest.approx(2 / 3)

    path = write_sample(workspace, 2)
    assert path == workspace.state_dir / SAMPLE_FILE_NAME
    headers = [line for line in path.read_text("utf-8").splitlines() if line.startswith("===")]
    assert len(headers) == 2
    assert all("participants" in h and "no topic" not in h for h in headers)
    assert len(write_sample(workspace, 50).read_text("utf-8").split("=== ")) == 4


def test_episodes_command(make_export: ExportFactory) -> None:
    runner = CliRunner()
    export = make_export(chat_id=1111111111, messages=CHAT)
    assert runner.invoke(app, ["init", str(export)]).exit_code == 0
    result = runner.invoke(app, ["episodes", str(export)])
    assert result.exit_code == 1
    assert "run `sarafan prefilter` first" in result.output

    assert runner.invoke(app, ["prefilter", str(export)]).exit_code == 0
    result = runner.invoke(app, ["episodes", str(export), "--sample", "5"])
    assert result.exit_code == 0, result.output
    assert "episodes: 3 (new 3, changed 0, unchanged 0, removed 0)" in result.output
    assert (export.parent / ".sarafan" / SAMPLE_FILE_NAME).exists()
    stats = runner.invoke(app, ["stats", str(export)]).output.splitlines()
    assert "  episodes: 3, messages in them: 4" in stats
    assert "  single-message share: 66.7%" in stats


# Quality on the synthetic chat (runs in CI with the rest of the tests).


@pytest.mark.parametrize(
    ("forum", "min_together", "max_mixed"),
    [(False, 0.75, 0.45), (True, 0.75, 0.15)],  # seed 42: 80%, 42% and 80%, 10%,
)
def test_quality_on_synthetic_chat(
    tmp_path: Path, forum: bool, min_together: float, max_mixed: float
) -> None:
    export_path, truth_path = write(42, tmp_path, forum=forum)
    truth = GroundTruth.model_validate_json(truth_path.read_text("utf-8"))
    init_workspace(export_path)
    workspace = open_workspace(export_path)
    run_prefilter(workspace)
    run_episodes(workspace)
    with workspace.open_store() as store:
        episodes: list[Episode] = store.load_episodes()
    quality = episode_quality(truth, episodes)
    print(  # visible with pytest -s; the thresholds guard against regressions
        f"forum={forum}: question and answer together {quality.together_share:.0%}, "
        f"mixed episodes {quality.mixed_share:.0%} of {quality.episodes}"
    )
    assert quality.together_share >= min_together
    assert quality.mixed_share <= max_mixed


# Bounds on joining without a link (task #13)


def _bounded(**changes: Any) -> AssemblyParams:
    return dataclasses.replace(AssemblyParams(WINDOW, 40), **changes)


def test_shorter_join_window_limits_rule_3_only() -> None:
    messages = [msg(1, 0, "a"), msg(2, 10, "b"), msg(3, 25, "a")]
    assert groups(messages) == [[1, 2, 3]]
    short = _bounded(join_window=dt.timedelta(minutes=5))
    # 2 is 10 minutes after 1: too late for rule 3; 3 is author a again within
    # the 30-minute window, so rule 2 still joins it to episode 1.
    assert [e.message_ids for e in assemble(messages, short)] == [[1, 3], [2]]


def test_episode_closes_after_n_messages() -> None:
    messages = [msg(1, 0, "a"), msg(2, 1, "b"), msg(3, 2, "a"), msg(4, 3, "c", reply=1)]
    closed = _bounded(close_after_messages=2)
    # 3 cannot join by author or recency, but the linked reply 4 still joins.
    assert [e.message_ids for e in assemble(messages, closed)] == [[1, 2, 4], [3]]


def test_episode_closes_after_a_duration() -> None:
    messages = [msg(1, 0, "a"), msg(2, 20, "a"), msg(3, 40, "a"), msg(4, 41, "b", reply=1)]
    closed = _bounded(close_after=dt.timedelta(minutes=10))  # 1 -> 2 already lasts 20
    assert [e.message_ids for e in assemble(messages, closed)] == [[1, 2, 4], [3]]


def test_default_settings(make_export: ExportFactory) -> None:
    export = make_export()
    init_workspace(export)
    params = AssemblyParams.from_config(open_workspace(export).config)
    # 30-minute window, size limit 40, episodes close after 20 messages.
    assert params == AssemblyParams(WINDOW, 40, close_after_messages=20)


def test_unset_join_window_equals_the_window(tmp_path: Path) -> None:
    export_path, _ = write(42, tmp_path)
    init_workspace(export_path)
    workspace = open_workspace(export_path)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        messages = store.load_messages()
    params = AssemblyParams.from_config(workspace.config)
    explicit = dataclasses.replace(params, join_window=WINDOW)
    assert assemble(messages, params) == assemble(messages, explicit)


# Hold-out evaluation


def test_evaluate_hides_a_seeded_share_of_replies() -> None:
    messages = [msg(1, 0, "q")]
    # 20 replies to message 1, a minute apart: hiding a link still lets rule 3
    # put the reply into the same episode.
    messages += [msg(i, i, f"r{i}", reply=1) for i in range(2, 22)]
    result = evaluate(messages, AssemblyParams(WINDOW, 40))
    assert (result.hidden, result.visible) == (2, 18)
    assert result.hidden_share == 1.0
    assert result.separated_share == 0.0
    assert result.largest_draft == 21
    assert result.summary.episodes == 1
    assert evaluate(messages, AssemblyParams(WINDOW, 40)) == result  # seeded


def test_evaluate_counts_lost_and_separated_replies() -> None:
    messages = [msg(1, 0, "q")]
    # Replies far apart in time: a hidden one cannot be placed by time.
    messages += [msg(i, i * 100, f"r{i}", reply=1) for i in range(2, 12)]
    result = evaluate(messages, AssemblyParams(WINDOW, 4), holdout=0.1)
    assert result.hidden == 1
    assert result.hidden_share == 0.0
    assert result.visible_separated > 0  # the size cut had to break links
    assert result.largest_draft == 10  # 11 messages minus the lost one


def test_evaluate_command_stores_nothing(make_export: ExportFactory) -> None:
    runner = CliRunner()
    export = make_export(chat_id=1111111111, messages=CHAT)
    assert runner.invoke(app, ["init", str(export)]).exit_code == 0
    assert runner.invoke(app, ["prefilter", str(export)]).exit_code == 0
    result = runner.invoke(app, ["episodes", str(export), "--evaluate"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "evaluation (nothing stored)"
    assert lines[1] == "  hidden replies in their target's episode: 0.0% (0 of 0)"
    assert "  largest episode before the size cut: 2 messages" in lines
    workspace = open_workspace(export)
    with workspace.open_store() as store:
        assert store.load_episodes() == []
    both = runner.invoke(app, ["episodes", str(export), "--evaluate", "--sample", "3"])
    assert both.exit_code == 1
    assert "cannot be combined" in both.output
