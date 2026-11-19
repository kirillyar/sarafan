"""The synthetic chat generator. Assertions are on structure and ground truth,
never on the (Russian) chat text itself."""

import datetime as dt
import json
import runpy
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from sarafan.export import read_chat_info
from sarafan.prefilter import BOT, MEDIA_WITHOUT_TEXT, STICKER, run_prefilter
from sarafan.synth import GroundTruth, generate, write
from sarafan.synth.generator import CHAT_ID, LOCAL_OFFSET, Templates, load_templates
from sarafan.workspace import init_workspace, open_workspace

KNOWLEDGE_ROLES = {"question", "answer", "report", "confirmation", "objection"}


@pytest.fixture(scope="module")
def demo() -> tuple[dict[str, Any], GroundTruth]:
    return generate(42)


def _by_id(export: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {m["id"]: m for m in export["messages"]}


def test_same_seed_same_bytes(tmp_path: Path) -> None:
    first = write(7, tmp_path / "a")
    second = write(7, tmp_path / "b")
    for one, two in zip(first, second, strict=True):
        assert one.read_bytes() == two.read_bytes()
    other = write(8, tmp_path / "c")
    assert other[0].read_bytes() != first[0].read_bytes()


def test_templates_are_consistent() -> None:
    templates = load_templates()
    ids = [f.id for f in templates.facts]
    assert len(ids) == len(set(ids))
    for fact in templates.facts:
        assert fact.answer
        assert bool(fact.question) == (fact.kind == "qa")
        assert bool(fact.objections) == (fact.consensus == "disputed")
        assert bool(fact.dispute) == (fact.consensus == "disputed")


def test_export_follows_the_format(demo: tuple[dict[str, Any], GroundTruth]) -> None:
    export, _ = demo
    assert (export["type"], export["id"]) == ("private_supergroup", CHAT_ID)
    ids = [m["id"] for m in export["messages"]]
    assert ids == sorted(set(ids))
    previous = None
    for message in export["messages"]:
        utc = dt.datetime.fromtimestamp(int(message["date_unixtime"]), tz=dt.UTC)
        local = dt.datetime.fromisoformat(message["date"]).replace(tzinfo=dt.UTC)
        assert local - utc == LOCAL_OFFSET
        assert previous is None or utc >= previous
        previous = utc
        entities = message["text_entities"]
        flat = message["text"]
        if isinstance(flat, list):
            flat = "".join(p if isinstance(p, str) else p["text"] for p in flat)
        assert flat == "".join(e["text"] for e in entities)
        if message["type"] == "message":
            assert message["from_id"].startswith("user")


def test_reader_accepts_the_export(tmp_path: Path) -> None:
    export_path, _ = write(42, tmp_path)
    assert read_chat_info(export_path).id == CHAT_ID


def test_ground_truth_points_at_the_right_messages(
    demo: tuple[dict[str, Any], GroundTruth],
) -> None:
    export, truth = demo
    messages = _by_id(export)
    roles = {m.message_id: m for m in truth.messages}
    assert set(roles) == set(messages)
    assert {f.fact_id for f in truth.facts} == {f.id for f in load_templates().facts}
    for fact in truth.facts:
        answer = fact.answer_message_id
        assert roles[answer].role == "answer"
        if fact.kind == "qa":
            assert fact.question_message_id is not None
            assert fact.question_message_id < answer
            assert roles[fact.question_message_id].role == "question"
        else:
            assert fact.question_message_id is None
        for reply in fact.confirmation_message_ids + fact.objection_message_ids:
            assert reply > answer
            assert roles[reply].fact_id == fact.fact_id
        if fact.consensus == "agreed":
            assert fact.confirmation_message_ids
            assert not fact.objection_message_ids
        elif fact.consensus == "disputed":
            assert fact.objection_message_ids
            assert fact.dispute
        else:
            assert not fact.confirmation_message_ids + fact.objection_message_ids


def test_reply_links_match_ground_truth(demo: tuple[dict[str, Any], GroundTruth]) -> None:
    export, truth = demo
    messages = _by_id(export)
    for role in truth.messages:
        assert ("reply_to_message_id" in messages[role.message_id]) == role.reply_linked


def test_noise_and_hard_cases_are_present(demo: tuple[dict[str, Any], GroundTruth]) -> None:
    export, truth = demo
    roles: Counter[str] = Counter(m.role for m in truth.messages)
    for role in ("greeting", "offtopic", "argument", "sticker", "photo", "bot", "service"):
        assert roles[role] > 0
    knowledge = sum(roles[r] for r in KNOWLEDGE_ROLES)
    assert knowledge < len(truth.messages) / 2  # facts are hidden among noise

    # Replies without a reply link.
    unlinked = [
        m for m in truth.messages if m.role in {"answer", "confirmation"} and not m.reply_linked
    ]
    assert unlinked
    # Interleaving: some fact's messages have foreign messages in between.
    by_fact: dict[str, list[int]] = {}
    for m in truth.messages:
        if m.fact_id:
            by_fact.setdefault(m.fact_id, []).append(m.message_id)
    assert any(ids[-1] - ids[0] + 1 > len(ids) for ids in by_fact.values())
    # Deleted accounts and mention entities occur.
    assert any(m.get("from", "") is None for m in export["messages"])
    entity_types = {e["type"] for m in export["messages"] for e in m["text_entities"]}
    assert {"plain", "link", "mention_name"} <= entity_types


def test_prefilter_keeps_knowledge_and_drops_noise(tmp_path: Path) -> None:
    export_path, truth_path = write(42, tmp_path)
    truth = GroundTruth.model_validate_json(truth_path.read_text("utf-8"))
    init_workspace(export_path)
    workspace = open_workspace(export_path)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        reasons = {m.message_id: m.drop_reason for m in store.load_messages()}
    expected = {"sticker": STICKER, "photo": MEDIA_WITHOUT_TEXT, "bot": BOT}
    for role in truth.messages:
        if role.role in KNOWLEDGE_ROLES:
            assert reasons[role.message_id] is None
        elif role.role in expected:
            assert reasons[role.message_id] == expected[role.role]
        elif role.role == "service":
            assert role.message_id not in reasons


def test_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "demo"
    monkeypatch.setattr(sys, "argv", ["synth", "--out", str(out)])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("sarafan.synth", run_name="__main__")
    assert exc_info.value.code == 0
    truth = json.loads((out / "ground_truth.json").read_text("utf-8"))
    assert truth["seed"] == 42
    assert (out / "result.json").exists()


def test_ground_truth_threads(demo: tuple[dict[str, Any], GroundTruth]) -> None:
    _, truth = demo
    roles = {m.message_id: m for m in truth.messages}
    threads: dict[int, set[str | None]] = {}
    for message in truth.messages:
        threads.setdefault(message.thread_id, set()).add(message.fact_id)
        if message.reply_to is not None:
            parent = roles[message.reply_to]
            assert parent.message_id < message.message_id
            assert parent.thread_id == message.thread_id
        else:
            assert not message.reply_linked
    # A thread holds one fact, or a fact and the second question of its asker;
    # every other fact has its own thread.
    second = {f.fact_id for f in truth.facts if f.case == "second_question"}
    assert all(len(facts - second) == 1 for facts in threads.values())
    fact_threads = [t for t, facts in threads.items() if facts != {None}]
    assert len(fact_threads) == len(truth.facts) - len(second)
    unlinked = [m for m in truth.messages if m.reply_to is not None and not m.reply_linked]
    assert any(m.role in {"offtopic", "argument"} for m in unlinked)


def test_no_display_name_survives_prefilter(tmp_path: Path) -> None:
    export_path, _ = write(42, tmp_path)
    export = json.loads(export_path.read_text("utf-8"))
    names = {m["from"] for m in export["messages"] if m.get("from")}
    init_workspace(export_path)
    workspace = open_workspace(export_path)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        stored = store.load_messages()
    assert stored
    for message in stored:
        assert not any(name in message.text or name == message.author for name in names)


def test_chat_threads_do_not_repeat(demo: tuple[dict[str, Any], GroundTruth]) -> None:
    export, truth = demo
    texts = {m["id"]: json.dumps(m["text"], ensure_ascii=False) for m in export["messages"]}
    chains: dict[int, list[str]] = {}
    for message in truth.messages:
        if message.role in {"offtopic", "argument"}:
            chains.setdefault(message.thread_id, []).append(texts[message.message_id])
    templates = load_templates()
    assert len(chains) == len(templates.offtopic) + len(templates.quiet) + len(templates.arguments)
    lines = [line for chain in chains.values() for line in chain]
    assert len(set(lines)) == len(lines)  # no line repeats anywhere


@pytest.mark.parametrize("forum_mode", [False, True])
def test_quiet_stretch_has_no_fact(forum_mode: bool) -> None:
    _, truth = generate(42, forum=forum_mode)
    quiet_lines = sum(len(chain) for chain in load_templates().quiet)
    longest = run = 0
    for message in truth.messages:
        run = run + 1 if message.fact_id is None else 0
        longest = max(longest, run)
    assert longest >= quiet_lines


@pytest.fixture(scope="module")
def forum() -> tuple[dict[str, Any], GroundTruth]:
    return generate(42, forum=True)


def test_default_output_has_no_forum_data(tmp_path: Path) -> None:
    export_path, truth_path = write(42, tmp_path)
    truth = json.loads(truth_path.read_text("utf-8"))
    assert "topics" not in truth
    assert all("topic_id" not in m for m in truth["messages"])
    export = json.loads(export_path.read_text("utf-8"))
    assert all(m.get("action") != "topic_created" for m in export["messages"])


def test_forum_export_structure(forum: tuple[dict[str, Any], GroundTruth]) -> None:
    export, truth = forum
    messages = _by_id(export)
    topic_ids = {t.topic_id for t in truth.topics}
    assert len(topic_ids) == len(load_templates().forum_topics)
    for topic in truth.topics:
        created = messages[topic.topic_id]
        assert (created["type"], created["action"]) == ("service", "topic_created")
        assert created["title"] == topic.title
    general = 0
    for role in truth.messages:
        message = messages[role.message_id]
        if message["type"] == "service":
            assert role.topic_id is None
            continue
        reply = message.get("reply_to_message_id")
        if role.reply_linked:
            assert reply == role.reply_to  # real replies keep their parent
        elif role.topic_id is not None:
            assert reply == role.topic_id  # a post carries the topic marker
        else:
            assert reply is None
            general += 1
        if role.reply_to is not None:
            assert truth.messages[role.reply_to - 1].topic_id == role.topic_id
    assert general > 0
    assert any(r.reply_linked and r.topic_id is not None for r in truth.messages)


def test_ingest_recovers_forum_topics(tmp_path: Path) -> None:
    export_path, truth_path = write(42, tmp_path, forum=True)
    truth = GroundTruth.model_validate_json(truth_path.read_text("utf-8"))
    init_workspace(export_path)
    workspace = open_workspace(export_path)
    run_prefilter(workspace)
    with workspace.open_store() as store:
        stored = {m.message_id: m for m in store.load_messages()}
        stored_topics = {t.topic_id: t.title for t in store.load_topics()}
    assert stored_topics == {t.topic_id: t.title for t in truth.topics}
    for role in truth.messages:
        if role.message_id not in stored:
            continue
        message = stored[role.message_id]
        expected = ("topic", role.topic_id) if role.topic_id else ("none", None)
        assert (message.topic_status, message.topic_id) == expected
        assert message.reply_to_message_id == (role.reply_to if role.reply_linked else None)


def test_forum_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "forum"
    monkeypatch.setattr(sys, "argv", ["synth", "--forum", "--out", str(out)])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("sarafan.synth", run_name="__main__")
    assert exc_info.value.code == 0
    assert json.loads((out / "ground_truth.json").read_text("utf-8"))["topics"]


def test_hard_cases(demo: tuple[dict[str, Any], GroundTruth]) -> None:
    export, truth = demo
    messages = _by_id(export)
    roles = {m.message_id: m for m in truth.messages}
    facts = {f.fact_id: f for f in truth.facts}
    templates = {f.id: f for f in load_templates().facts}
    assert 60 <= len(truth.facts) <= 80
    cases = Counter(f.case for f in truth.facts)
    assert all(cases[c] >= 3 for c in ("second_question", "refuted_later", "follow_up"))
    for fact in truth.facts:
        assert fact.key_message_ids <= set(fact.message_ids)
        assert {roles[i].fact_id for i in fact.message_ids} == {fact.fact_id}
        if fact.case == "second_question":
            base = facts[templates[fact.fact_id].follows]
            assert fact.question_message_id is not None
            assert base.question_message_id is not None
            first, then = roles[base.question_message_id], roles[fact.question_message_id]
            assert first.thread_id == then.thread_id
            assert then.message_id > base.answer_message_id
            asked_by = {messages[i]["from_id"] for i in (first.message_id, then.message_id)}
            assert len(asked_by) == 1  # the same person asks both
        if fact.case == "refuted_later":
            (late,) = fact.objection_message_ids
            assert late - fact.answer_message_id >= 40
            assert roles[late].reply_linked
            assert roles[late].reply_to == fact.answer_message_id
        if fact.case == "follow_up":
            assert fact.kind == "qa"
            report, question = fact.report_message_id, fact.question_message_id
            assert report is not None
            assert question is not None
            assert report < question < fact.answer_message_id
            assert roles[report].role == "report"
            assert roles[question].reply_to == report
            author = messages[fact.answer_message_id]["from_id"]
            assert messages[report]["from_id"] == author  # the reporter answers
        else:
            assert fact.report_message_id is None
    unanswered = [m for m in truth.messages if m.role == "unanswered"]
    assert len({m.thread_id for m in unanswered}) == len(load_templates().unanswered)
    assert all(m.fact_id is None for m in unanswered)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"follows": "no-such-fact"}, "follows must name an earlier plain qa fact"),
        ({"kind": "experience"}, "a qa fact needs questions"),
        ({"report": ["x"], "kind": "experience", "question": []}, "is a qa fact"),
        ({"late_objections": True, "objections": []}, "late_objections without objections"),
        ({"contradicts": True}, "contradicts without repeats"),
        ({"repeats": "engine-oil", "near": "engine-oil"}, "neither a near miss"),
        ({"repeats": "no-such-fact"}, "repeats must name an earlier fact"),
        ({"near": "thermostat"}, "near must name an earlier fact"),  # a later one
    ],
)
def test_template_shapes_are_checked(change: dict[str, Any], message: str) -> None:
    data = load_templates().model_dump()
    data["facts"][1] |= change
    with pytest.raises(ValueError, match=message):
        Templates.model_validate(data)


def test_templates_need_a_title_for_every_fact_topic() -> None:
    data = load_templates().model_dump()
    del data["forum_topics"][data["facts"][0]["topic"]]
    with pytest.raises(ValueError, match="forum_topics lacks"):
        Templates.model_validate(data)
    data = load_templates().model_dump()
    del data["forum_topics"]["offtopic"]
    with pytest.raises(ValueError, match="forum_topics lacks"):
        Templates.model_validate(data)


def test_repeats_and_near_misses_are_checked() -> None:
    data = load_templates().model_dump()
    data["facts"][2] |= {"near": "engine-oil"}  # winter tyres: another topic
    with pytest.raises(ValueError, match="same topic"):
        Templates.model_validate(data)
    data = load_templates().model_dump()
    experience = next(f for f in data["facts"] if f["id"] == "engine-noise")
    experience |= {"repeats": "engine-oil"}  # a report cannot repeat a question
    with pytest.raises(ValueError, match="same kind"):
        Templates.model_validate(data)
    data = load_templates().model_dump()
    again = next(f for f in data["facts"] if f["id"] == "coolant-again")
    data["facts"].append(again | {"id": "x", "repeats": "engine-oil-again"})
    with pytest.raises(ValueError, match="no repeat or follow-up"):
        Templates.model_validate(data)


def test_repeats_come_after_their_originals(demo: tuple[dict[str, Any], GroundTruth]) -> None:
    _, truth = demo
    facts = {f.fact_id: f for f in truth.facts}
    roles = {m.message_id: m for m in truth.messages}
    repeats = [f for f in truth.facts if f.repeat_of]
    assert len(repeats) >= 8
    assert sum(f.contradicts for f in repeats) >= 2
    assert sum(f.kind == "experience" for f in repeats) >= 2
    assert max(Counter(f.repeat_of for f in repeats).values()) >= 2  # asked three times
    for fact in repeats:
        original = facts[fact.repeat_of or ""]
        assert (fact.topic, fact.kind) == (original.topic, original.kind)
        assert min(fact.message_ids) > max(original.message_ids)
        assert roles[min(fact.message_ids)].thread_id != roles[original.message_ids[0]].thread_id
    near = [f for f in truth.facts if f.near_of]
    assert len(near) >= 5
    assert all(facts[f.near_of or ""].topic == f.topic for f in near)
