"""Card metrics against a ground truth, and the public eval on the synthetic chat."""

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import sarafan.cards as cards_module
from sarafan.cards import PROMPT_VERSION
from sarafan.cli import app
from sarafan.errors import SarafanError
from sarafan.evals import (
    CACHE_FILE,
    EVAL_SEED,
    EVAL_WINDOW_SIZE,
    RESULTS_FILE,
    eval_config,
    load_results,
    metrics_of,
    regressions,
    run_public_eval,
    save_results,
    vanished,
)
from sarafan.models import Card, StoredMessage
from sarafan.storage import CardCandidate
from sarafan.synth import write
from sarafan.synth.evaluate import card_quality, match_fact
from sarafan.synth.generator import GroundTruth, MessageRole, PlantedFact, load_templates
from sarafan.units import ReadUnit
from sarafan.workspace import init_workspace, open_workspace
from tests.test_cards import CardProvider

START = dt.datetime(2024, 3, 1, 10, tzinfo=dt.UTC)
# "Most owners use 5W-30 and change it often." in Russian, spelled with escapes.
RUSSIAN = "Большинство владельцев льют 5W-30 и часто меняют."


def _fact(fact_id: str, ids: list[int], **fields: Any) -> PlantedFact:
    data: dict[str, Any] = {
        "fact_id": fact_id,
        "topic": "engine",
        "kind": "qa",
        "consensus": "agreed",
        "question": "q",
        "answer": "a",
        "dispute": None,
        "question_message_id": ids[0],
        "answer_message_id": ids[1],
        "confirmation_message_ids": ids[2:],
        "objection_message_ids": [],
        "message_ids": ids,
    }
    return PlantedFact.model_validate(data | fields)


TRUTH = GroundTruth(
    seed=1,
    chat_id=1,
    facts=[
        _fact("oil", [1, 2, 3]),
        _fact(
            "pads",
            [9, 10],
            kind="experience",
            question=None,
            question_message_id=None,
            answer_message_id=10,
            confirmation_message_ids=[],
        ),
        _fact(
            "lamp",
            [21, 22],
            case="follow_up",
            topic="electrics",
            consensus="single",
            report_message_id=20,
            message_ids=[20, 21, 22],
        ),
    ],
    messages=[
        *(
            MessageRole.model_validate(
                {
                    "message_id": i,
                    "role": role,
                    "fact_id": fact,
                    "thread_id": 0,
                    "reply_linked": False,
                }
            )
            for i, role, fact in [
                (1, "question", "oil"),
                (2, "answer", "oil"),
                (3, "confirmation", "oil"),
                (9, "thanks", "pads"),
                (10, "answer", "pads"),
                (20, "report", "lamp"),
                (21, "question", "lamp"),
                (22, "answer", "lamp"),
            ]
        ),
        *(
            MessageRole.model_validate(
                {"message_id": i, "role": role, "thread_id": 1, "reply_linked": False}
            )
            for i, role in [(30, "offtopic"), (31, "offtopic"), (40, "greeting"), (41, "greeting")]
        ),
    ],
)
TITLES = {"engine": "Engine", "electrics": "Electrics"}


def _card(anchor: int, ids: list[int], **fields: Any) -> Card:
    data: dict[str, Any] = {
        "chat_id": 1,
        "anchor_id": anchor,
        "kind": "qa",
        "question": "Which oil?",
        "answer": "Most owners use 5W-30.",
        "consensus": "agreed",
        "confirmations": 1,
        "objections": 0,
        "date_from": dt.date(2024, 3, 1),
        "date_to": dt.date(2024, 3, 1),
        "message_ids": ids,
        "source_links": ["https://t.me/c/1/1"],
        "topic": "Engine",
    }
    return Card.model_validate(data | fields)


def _messages(ids: list[int]) -> dict[int, StoredMessage]:
    return {
        i: StoredMessage(
            message_id=i,
            date=START,
            from_id="user1",
            author="user_1",
            text="a message in English about engines and oil",
            link=f"https://t.me/c/1/{i}",
        )
        for i in ids
    }


def test_match_fact_prefers_the_fact_sharing_more_messages() -> None:
    assert match_fact(_card(1, [1, 2]), TRUTH.facts) == TRUTH.facts[0]
    assert match_fact(_card(3, [3]), TRUTH.facts) is None  # a confirmation alone is not enough
    assert match_fact(_card(20, [20]), TRUTH.facts) == TRUTH.facts[2]  # the report counts
    both = _card(2, [2, 3, 10])  # the oil fact shares two messages, pads one
    assert match_fact(both, TRUTH.facts) == TRUTH.facts[0]


def test_card_quality() -> None:
    units = [
        ReadUnit("windows", "1-12", (1, 2, 3, 9, 10), (), "h1"),
        ReadUnit("windows", "20-31", (20, 21, 22, 30, 31), (), "h2"),
        ReadUnit("windows", "40-41", (40, 41), (), "h3"),
    ]
    oil = CardCandidate("1-12", 0, _card(1, [1, 2]), 50)
    oil_again = CardCandidate("1-12", 1, _card(2, [2, 3], kind="experience"), 50)
    pads = CardCandidate("1-12", 2, _card(10, [10], kind="experience", answer=RUSSIAN), 50)
    lamp = CardCandidate("20-31", 0, _card(20, [20, 21, 22], consensus="agreed"), 50)
    chat = CardCandidate("20-31", 1, _card(30, [30, 31], topic="other"), 50)
    gone = CardCandidate("99-100", 0, _card(1, [1]), 50)  # a unit that no longer exists
    quality = card_quality(
        TRUTH,
        units,
        [oil, oil_again, pads, lamp, chat, gone],
        [oil, oil_again, pads, lamp, chat],
        messages=_messages([1, 2, 3, 9, 10, 20, 21, 22, 30, 31, 40, 41]),
        topic_titles=TITLES,
    )
    assert (quality.facts, quality.found, quality.cards, quality.noise) == (3, 3, 5, 1)
    assert quality.found_by_case == {"follow_up": (1, 1), "plain": (2, 2)}
    assert quality.noise_by_role == {"offtopic": 1}
    assert quality.consensus_match == 2  # the lamp card says agreed, the fact single
    assert quality.topic_match == 2  # the lamp card has the engine topic
    assert quality.extra_merged == 1  # the second oil card
    assert (quality.units, quality.empty_units) == (3, 1)
    assert (quality.units_without_facts, quality.empty_without_facts) == (1, 1)
    assert (quality.candidates, quality.duplicates_in_unit, quality.kind_pairs) == (5, 1, 1)
    assert quality.wrong_language == {"answer": 1}
    metrics = quality.metrics()
    assert metrics["recall"] == 1.0
    assert metrics["noise"] == 0.2
    assert metrics["merged_per_fact"] == pytest.approx(4 / 3, abs=1e-4)
    assert metrics["cards_per_unit"] == pytest.approx(5 / 3, abs=1e-4)
    assert metrics["empty_share_without_facts"] == 1.0
    assert metrics["empty_share_with_facts"] == 0.0  # the empty unit has no fact message
    assert metrics["question_only"] == 0.0
    assert metrics["wrong_language"] == 1.0


def test_a_card_on_the_question_alone_is_counted() -> None:
    units = [ReadUnit("windows", "1-3", (1, 2, 3), (), "h")]
    asked = CardCandidate("1-3", 0, _card(1, [1]), 50)
    quality = card_quality(
        TRUTH, units, [asked], [asked], messages=_messages([1, 2, 3]), topic_titles=TITLES
    )
    assert (quality.found, quality.question_only) == (1, 1)
    assert quality.metrics()["question_only"] == 1.0


def test_a_count_falling_to_zero_fails_the_check() -> None:
    nothing = card_quality(TRUTH, [], [], [], messages={}, topic_titles=TITLES)
    record: dict[str, object] = {"counts": {"cards": 5, "found": 0, "units_without_facts": 2}}
    assert vanished(record, nothing) == ["cards", "units_without_facts"]
    assert vanished({}, nothing) == []


def test_card_quality_of_nothing() -> None:
    quality = card_quality(TRUTH, [], [], [], messages={}, topic_titles=TITLES)
    assert quality.metrics()["recall"] == 0.0
    assert quality.metrics()["noise"] == 0.0


# The public eval with a fake model


def _provider() -> CardProvider:
    return CardProvider()


def test_public_eval_records_then_replays(tmp_path: Path) -> None:
    cache = tmp_path / "evals" / CACHE_FILE
    provider = _provider()
    live = run_public_eval(tmp_path / "live", cache, live=True, provider=provider)
    assert live.quality.facts == 65
    assert live.quality.units == len(provider.requests)  # one request per window
    assert live.quality.found > 0
    assert live.summary.requests == len(provider.requests)
    recorded = cache.read_text("utf-8").splitlines()
    assert len(recorded) == live.quality.units  # only the answers this run used

    silent = _provider()
    replay = run_public_eval(tmp_path / "replay", cache, provider=silent)
    assert silent.requests == []
    assert replay.quality == live.quality

    with pytest.raises(SarafanError, match="replay mode"):
        run_public_eval(tmp_path / "missing", tmp_path / "none.jsonl", provider=_provider())


def test_a_changed_turn_misses_the_replay_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / CACHE_FILE
    run_public_eval(tmp_path / "live", cache, live=True, provider=_provider())
    original = cards_module.unit_turn
    monkeypatch.setattr(cards_module, "unit_turn", lambda rendered: original(rendered) + " (v2)")
    with pytest.raises(SarafanError, match="replay mode"):
        run_public_eval(tmp_path / "replay", cache, provider=_provider())


def test_a_stopped_eval_keeps_the_paid_answers(tmp_path: Path) -> None:
    cache = tmp_path / CACHE_FILE
    with pytest.raises(SarafanError, match="stopped early"):
        run_public_eval(tmp_path / "w", cache, live=True, budget=0.0, provider=_provider())
    assert cache.read_text("utf-8") == ""


def test_eval_config_uses_the_generator_topics(tmp_path: Path) -> None:
    export, _ = write(EVAL_SEED, tmp_path)
    init_workspace(export)
    config = eval_config(open_workspace(export).config)
    titles = {t.title for t in config.topics}
    assert titles == {t for k, t in load_templates().forum_topics.items() if k != "offtopic"}
    assert (config.window_size, config.unit) == (EVAL_WINDOW_SIZE, "windows")


def test_results_per_prompt_version(tmp_path: Path) -> None:
    path = tmp_path / RESULTS_FILE
    assert load_results(path) == {}
    save_results(path, 3, {"model": "m", "metrics": {"recall": 0.5, "noise": 0.2}})
    save_results(path, 2, {"model": "m", "metrics": {"recall": 0.6, "noise": 0.1}})
    assert list(load_results(path)) == ["2", "3"]
    before, after = metrics_of(load_results(path), 2), metrics_of(load_results(path), 3)
    assert regressions(before, after) == [("recall", 0.6, 0.5), ("noise", 0.1, 0.2)]
    assert regressions(after, before) == []
    assert regressions({"recall": 0.5}, {"recall": 0.5, "new": 1.0}) == []
    with pytest.raises(SarafanError, match="no recorded eval results for prompt version 9"):
        metrics_of(load_results(path), 9)
    path.write_text('{"2": {"metrics": 1}}', "utf-8")
    with pytest.raises(SarafanError, match="have no metrics"):
        metrics_of(load_results(path), 2)
    path.write_text("[]", "utf-8")
    with pytest.raises(SarafanError, match="not a results file"):
        load_results(path)


def test_eval_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sarafan.evals.make_provider", lambda settings: _provider())
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    missing = runner.invoke(app, ["eval", "run"])
    assert missing.exit_code == 1
    assert "run `sarafan eval run --live` to record answers" in missing.output

    unrecorded = runner.invoke(app, ["eval", "run", "--live"])
    assert unrecorded.exit_code == 1, unrecorded.output
    assert "sent: " in unrecorded.output
    assert "no recorded results for prompt v" in unrecorded.output

    saved = runner.invoke(app, ["eval", "run", "--save", "--keep", "kept"])
    assert saved.exit_code == 0, saved.output
    assert (tmp_path / "kept" / "result.json").exists()
    assert "found by case: follow_up " in saved.output
    results = json.loads((tmp_path / "evals" / RESULTS_FILE).read_text("utf-8"))
    version = str(PROMPT_VERSION)
    assert results[version]["counts"]["facts"] == 65

    checked = runner.invoke(app, ["eval", "run"])
    assert checked.exit_code == 0, checked.output
    assert "no metric is worse than recorded" in checked.output

    results["1"] = results[version] | {
        "metrics": results[version]["metrics"] | {"recall": 0.0, "old_only": 1.0}
    }
    results[version]["metrics"]["recall"] = 1.0  # a record the replay cannot reach
    (tmp_path / "evals" / RESULTS_FILE).write_text(json.dumps(results), "utf-8")
    failed = runner.invoke(app, ["eval", "run"])
    assert failed.exit_code == 1
    assert "worse: recall 1.0000 -> " in failed.output
    with monkeypatch.context() as patched:
        patched.setattr("sarafan.cli.vanished", lambda record, quality: ["cards"])
        assert "worse: cards fell to 0" in runner.invoke(app, ["eval", "run"]).output

    diff = runner.invoke(app, ["eval", "diff", "1", version])
    assert diff.exit_code == 0, diff.output
    assert "recall" in diff.output
    assert "+1.0000" in diff.output
    assert "old_only" in diff.output
    assert runner.invoke(app, ["eval", "diff", "1", "9"]).exit_code == 1

    table = runner.invoke(app, ["eval", "table"]).output
    assert f"| Metric (better) | v1 | v{version} |" in table
    assert "| recall (higher) | 0.000 | 1.000 |" in table

    (tmp_path / "kept2").mkdir()
    (tmp_path / "kept2" / "x").write_text("x")
    assert "is not empty" in runner.invoke(app, ["eval", "run", "--keep", "kept2"]).output
    assert runner.invoke(app, ["eval", "table", "--dir", "nowhere"]).exit_code == 1
