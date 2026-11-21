"""Card metrics against a ground truth, and the public eval on the synthetic chat."""

import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import sarafan.cards as cards_module
from sarafan.cards import PROMPT_VERSION
from sarafan.cli import app
from sarafan.dedup import PROMPT_VERSION as DEDUP_PROMPT_VERSION
from sarafan.errors import SarafanError
from sarafan.evals import (
    CACHE_FILE,
    DEDUP_RESULTS_FILE,
    EVAL_SEED,
    EVAL_WINDOW_SIZE,
    RESULTS_FILE,
    eval_config,
    load_results,
    mean_and_spread,
    metrics_of,
    regressions,
    result_record,
    run_public_eval,
    save_results,
)
from sarafan.llm.types import Completion, Request
from sarafan.models import Card, StoredMessage
from sarafan.storage import CardCandidate
from sarafan.synth import replay_cases, write
from sarafan.synth.evaluate import card_quality, dedup_quality, match_fact
from sarafan.synth.generator import GroundTruth, MessageRole, PlantedFact, load_templates
from sarafan.units import ReadUnit
from sarafan.workspace import init_workspace, open_workspace
from tests.test_cards import CardProvider

START = dt.datetime(2024, 3, 1, 10, tzinfo=dt.UTC)
# "Most owners use 5W-30 and change it often." in Russian, spelled with escapes.
# "Most owners pour 5W-30 and change it often."
RUSSIAN = (
    "\u0411\u043e\u043b\u044c\u0448\u0438\u043d\u0441\u0442\u0432\u043e "
    "\u0432\u043b\u0430\u0434\u0435\u043b\u044c\u0446\u0435\u0432 "
    "\u043b\u044c\u044e\u0442 5W-30 \u0438 \u0447\u0430\u0441\u0442\u043e "
    "\u043c\u0435\u043d\u044f\u044e\u0442."
)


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
        )
        for i in ids
    }


def test_match_fact_prefers_the_fact_sharing_more_messages() -> None:
    assert match_fact(_card(1, [1, 2]), TRUTH.facts) == TRUTH.facts[0]
    assert match_fact(_card(3, [3]), TRUTH.facts) is None  # a confirmation alone is not enough
    assert match_fact(_card(20, [20]), TRUTH.facts) == TRUTH.facts[2]  # the report counts
    assert match_fact(_card(1, [1]), TRUTH.facts) is None  # the question alone is not enough
    assert match_fact(_card(21, [21]), TRUTH.facts) is None
    both = _card(2, [2, 3, 10])  # the oil fact shares two messages, pads one
    assert match_fact(both, TRUTH.facts) == TRUTH.facts[0]


def test_card_quality() -> None:
    units = [
        ReadUnit("1-12", (1, 2, 3, 9, 10), (), "h1"),
        ReadUnit("20-31", (20, 21, 22, 30, 31), (), "h2"),
        ReadUnit("40-41", (40, 41), (), "h3"),
    ]
    oil = CardCandidate("1-12", 0, _card(1, [1, 2]))
    oil_again = CardCandidate("1-12", 1, _card(2, [2, 3], kind="experience"))
    pads = CardCandidate("1-12", 2, _card(10, [10], kind="experience", answer=RUSSIAN))
    lamp = CardCandidate("20-31", 0, _card(20, [20, 21, 22], consensus="agreed"))
    chat = CardCandidate("20-31", 1, _card(30, [30, 31], topic="other"))
    gone = CardCandidate("99-100", 0, _card(1, [1]))  # a unit that no longer exists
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
    assert metrics["empty_share_with_facts"] == 0.0  # the empty unit has no fact message
    assert metrics["carded_share_without_facts"] == 0.0
    assert metrics["wrong_language"] == 1.0


REPEATS = GroundTruth(
    seed=1,
    chat_id=1,
    facts=[
        _fact("oil", [1, 2]),
        _fact("oil-again", [50, 51], repeat_of="oil", contradicts=True),
        _fact("oil-third", [60, 61], repeat_of="oil"),
        _fact("oil-brand", [70, 71], near_of="oil"),
        _fact("pads", [9, 10]),
        _fact("lamp", [90, 91]),  # no card: in no pair
        _fact("lamp-again", [95, 96], repeat_of="lamp"),
    ],
    messages=[],
)


def _merged(anchors: list[int], ids: list[int], **fields: Any) -> Card:
    return _card(anchors[0], ids, merged_from=anchors, **fields)


def test_dedup_quality() -> None:
    before = [
        _card(1, [1, 2]),
        _card(50, [50, 51]),
        _card(60, [60, 61]),
        _card(70, [70, 71]),
        _card(9, [9, 10]),
        _card(80, [80]),  # noise
        _card(95, [95, 96]),
    ]
    oil = _merged([1, 50], [1, 2, 50, 51], consensus="disputed", dispute="Newer answers differ.")
    mixed = _merged([60, 70], [60, 61, 70, 71])  # a repeat with a near miss of its original
    noisy = _merged([9, 80], [9, 10, 80], answer=RUSSIAN)
    quality = dedup_quality(
        REPEATS,
        before,
        [(oil, 120), (mixed, 90), (noisy, 500)],
        cards_after=4,
        messages=_messages([1, 2, 9, 10]),
        token_limit=400,
    )
    assert (quality.cards_before, quality.cards_after) == (7, 4)
    assert (quality.merged, quality.replaced) == (3, 6)
    assert (quality.repeat_pairs, quality.repeats_merged) == (3, 1)
    assert (quality.wrong_merges, quality.noise_merged) == (1, 1)
    assert (quality.near_pairs, quality.near_merged) == (1, 0)  # oil and its near miss: apart
    assert (quality.contradicting, quality.contradicting_disputed) == (1, 1)
    assert (quality.over_limit, quality.wrong_language) == (1, 1)
    assert quality.metrics() == {
        "repeats_merged": 0.3333,
        "wrong_merges": 1.0,
        "near_merged": 0.0,
        "contradictions_disputed": 1.0,
        "over_limit": 1.0,
        "wrong_language": 1.0,
    }
    nothing = dedup_quality(
        REPEATS, before, [], cards_after=7, messages={}, token_limit=400
    ).metrics()
    assert "contradictions_disputed" not in nothing  # a share of nothing
    assert nothing["repeats_merged"] == 0.0


def test_a_card_on_the_question_alone_is_noise() -> None:
    units = [ReadUnit("1-3", (1, 2, 3), (), "h")]
    asked = CardCandidate("1-3", 0, _card(1, [1]))
    quality = card_quality(
        TRUTH, units, [asked], [asked], messages=_messages([1, 2, 3]), topic_titles=TITLES
    )
    assert (quality.found, quality.noise, quality.noise_by_role) == (0, 1, {"question": 1})


def test_a_window_without_a_facts_answer_counts_as_without_facts() -> None:
    # Question, confirmation and thanks of facts, but no answer or report.
    units = [
        ReadUnit("1-9", (1, 3, 9), (), "h1"),
        ReadUnit("21-22", (21, 22), (), "h2"),
    ]
    quality = card_quality(
        TRUTH, units, [], [], messages=_messages([1, 3, 9, 21, 22]), topic_titles=TITLES
    )
    assert (quality.units_without_facts, quality.empty_without_facts) == (1, 1)
    metrics = quality.metrics()
    assert metrics["empty_share_with_facts"] == 1.0  # the window with the lamp answer
    assert metrics["carded_share_without_facts"] == 0.0


def test_card_quality_of_nothing() -> None:
    quality = card_quality(TRUTH, [], [], [], messages={}, topic_titles=TITLES)
    # Shares of nothing are left out, not read as perfect.
    assert quality.metrics() == {"recall": 0.0, "kind_pairs": 0.0, "wrong_language": 0.0}
    recorded = {"recall": 0.9, "noise": 0.1}
    assert regressions(recorded, quality.metrics()) == [
        ("recall", 0.9, 0.0),
        ("noise", 0.1, None),
    ]


# The public eval with a fake model


def _provider() -> CardProvider:
    return CardProvider()


class TwoQuestionProvider(CardProvider):
    def __init__(self) -> None:
        super().__init__()
        first, second = load_templates().shared_anchor_facts
        self.questions = (first.question[0], second.question[0])

    def complete(self, request: Request) -> Completion:
        completion = super().complete(request)
        if request.schema_name != "cards":
            return completion
        answer = json.loads(completion.text)
        for card in list(answer["cards"]):
            first, second = self.questions
            if card["question"] == f"{first} {second}":
                card["question"] = first
                answer["cards"].append(
                    card | {"question": second, "messages": [card["anchor"], card["anchor"] + 2]}
                )
        return Completion(json.dumps(answer), completion.usage)


def test_shared_anchor_eval_is_recorded_and_replayed_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sarafan.evals.make_provider", lambda _: TwoQuestionProvider())
    monkeypatch.setattr("sarafan.evals.offline_provider", lambda _: TwoQuestionProvider())
    runner = CliRunner()
    flags = ["eval", "run", "--dir", str(tmp_path), "--shared-anchor"]
    recorded = runner.invoke(app, [*flags, "--live", "--save", "--runs", "2"])
    assert recorded.exit_code == 0, recorded.output
    results = load_results(tmp_path / "shared-anchor" / RESULTS_FILE)
    assert metrics_of(results, PROMPT_VERSION)["shared_anchor_recall"] == 1.0
    assert not (tmp_path / RESULTS_FILE).exists()
    replay = runner.invoke(app, flags)
    assert replay.exit_code == 0, replay.output
    assert "no metric is worse than recorded" in replay.output


def test_public_eval_records_then_replays(tmp_path: Path) -> None:
    cache = tmp_path / "evals" / CACHE_FILE
    provider = _provider()
    live = run_public_eval(tmp_path / "live", cache, live=True, provider=provider)
    assert live.quality.facts == 80
    assert live.quality.units == len(provider.requests)  # one request per window
    assert live.quality.found > 0
    assert live.summary.requests == len(provider.requests)
    assert live.dedup_summary.requests == len(provider.dedup_requests) > 0
    assert live.dedup_quality.cards_before == live.quality.cards
    recorded = cache.read_text("utf-8").splitlines()
    # Only the answers this run used: a window each, and the dedup requests.
    assert len(recorded) == live.quality.units + len(provider.dedup_requests)

    silent = _provider()
    replay = run_public_eval(tmp_path / "replay", cache, provider=silent)
    assert silent.requests == silent.dedup_requests == []
    assert replay.quality == live.quality
    assert replay.dedup_quality == live.dedup_quality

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
    assert config.window_size == EVAL_WINDOW_SIZE


def test_eval_reports_missing_cache_and_corrupt_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    missing = runner.invoke(app, ["eval", "run"])
    assert missing.exit_code == 1
    assert "from the repository root or pass --dir" in missing.output
    path = tmp_path / RESULTS_FILE
    path.write_text("{broken", encoding="utf-8")
    corrupt = runner.invoke(app, ["eval", "table", "--dir", str(tmp_path)])
    assert corrupt.exit_code == 1
    assert f"cannot read eval results {path}" in corrupt.output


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
    assert metrics_of(load_results(path), 2, "mean") == before  # one run: its own mean
    assert metrics_of(load_results(path), 2, "spread") == {"recall": 0.0, "noise": 0.0}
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
    monkeypatch.setattr("sarafan.evals.offline_provider", lambda settings: _provider())
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    missing = runner.invoke(app, ["eval", "run"])
    assert missing.exit_code == 1
    assert "from the repository root or pass --dir" in missing.output

    unrecorded = runner.invoke(app, ["eval", "run", "--live"])
    assert unrecorded.exit_code == 1, unrecorded.output
    assert "sent: " in unrecorded.output
    assert "no recorded results for cards prompt v" in unrecorded.output

    saved = runner.invoke(app, ["eval", "run", "--save", "--keep", "kept"])
    assert saved.exit_code == 0, saved.output
    assert (tmp_path / "kept" / "result.json").exists()
    assert "found by case: follow_up " in saved.output
    results = json.loads((tmp_path / "evals" / RESULTS_FILE).read_text("utf-8"))
    version = str(PROMPT_VERSION)
    assert results[version]["counts"]["facts"] == 80

    checked = runner.invoke(app, ["eval", "run"])
    assert checked.exit_code == 0, checked.output
    assert "no metric is worse than recorded" in checked.output

    assert results[version]["runs"] == 1
    assert results[version]["mean"] == results[version]["metrics"]
    results["1"] = {
        "metrics": {"recall": 0.5, "noise": 0.10, "old_only": 1.0},
        "mean": {"recall": 0.5, "noise": 0.10, "old_only": 1.0},
        "spread": {"recall": 0.02, "noise": 0.05, "old_only": 0.0},
    }
    results[version]["mean"] = {"recall": 0.9, "noise": 0.12}
    results[version]["spread"] = {"recall": 0.01, "noise": 0.01}
    results[version]["incomplete"] = {"old_only": 2}
    results[version]["metrics"]["recall"] = 1.0  # a record the replay cannot reach
    (tmp_path / "evals" / RESULTS_FILE).write_text(json.dumps(results), "utf-8")
    failed = runner.invoke(app, ["eval", "run"])
    assert failed.exit_code == 1
    assert "worse: cards recall 1.0000 -> " in failed.output

    diff = runner.invoke(app, ["eval", "diff", "1", version])
    assert diff.exit_code == 0, diff.output
    lines = {line.split()[0]: line for line in diff.output.splitlines()}
    assert "+0.4000" in lines["recall"]
    assert "within" not in lines["recall"]
    assert lines["noise"].endswith("within spread")  # +0.02, runs of v1 spread 0.05
    assert lines["old_only"].endswith(f"incomplete in v{version}")
    assert runner.invoke(app, ["eval", "diff", "1", "9"]).exit_code == 1

    table = runner.invoke(app, ["eval", "table"]).output
    assert f"| Metric (better) | v1 | v{version} |" in table
    assert "| recall (higher) | 0.500 (0.020) | 0.900 (0.010) |" in table
    assert "| old_only (lower) | 1.000 (0.000) | incomplete |" in table

    (tmp_path / "kept2").mkdir()
    (tmp_path / "kept2" / "x").write_text("x")
    assert "is not empty" in runner.invoke(app, ["eval", "run", "--keep", "kept2"]).output
    assert runner.invoke(app, ["eval", "table", "--dir", "nowhere"]).exit_code == 1


def test_eval_commands_record_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sarafan.evals.make_provider", lambda settings: _provider())
    monkeypatch.setattr("sarafan.evals.offline_provider", lambda settings: _provider())
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    saved = runner.invoke(app, ["eval", "run", "--live", "--save"])
    assert saved.exit_code == 0, saved.output
    assert f"dedup: prompt v{DEDUP_PROMPT_VERSION}, cards " in saved.output
    version = str(DEDUP_PROMPT_VERSION)
    dedup = json.loads((tmp_path / "evals" / DEDUP_RESULTS_FILE).read_text("utf-8"))
    assert set(dedup[version]["metrics"]) >= {"wrong_merges", "over_limit"}
    assert dedup[version]["counts"]["cards_before"] > 0
    table = runner.invoke(app, ["eval", "table", "--dedup"]).output
    assert f"| Metric (better) | v{version} |" in table
    assert "| wrong_merges (lower) | 0.000 (0.000) |" in table
    same = runner.invoke(app, ["eval", "diff", "--dedup", version, version])
    assert same.exit_code == 0, same.output
    assert runner.invoke(app, ["eval", "run"]).exit_code == 0

    dedup[version]["metrics"]["wrong_merges"] = -1.0  # a record the replay cannot reach
    (tmp_path / "evals" / DEDUP_RESULTS_FILE).write_text(json.dumps(dedup), "utf-8")
    worse = runner.invoke(app, ["eval", "run"])
    assert worse.exit_code == 1
    assert "worse: dedup wrong_merges -1.0000 -> 0.0000" in worse.output

    (tmp_path / "evals" / DEDUP_RESULTS_FILE).unlink()
    unrecorded = runner.invoke(app, ["eval", "run"])
    assert "no recorded results for dedup prompt v" in unrecorded.output


def test_recording_takes_several_live_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _provider()
    monkeypatch.setattr("sarafan.evals.make_provider", lambda settings: provider)
    monkeypatch.setattr("sarafan.evals.offline_provider", lambda settings: provider)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert "--runs is for recording" in runner.invoke(app, ["eval", "run", "--runs", "2"]).output

    recorded = runner.invoke(app, ["eval", "run", "--live", "--save", "--runs", "2"])
    assert recorded.exit_code == 0, recorded.output
    assert "in 2 runs" in recorded.output
    assert "over 2 runs:" in recorded.output
    results = json.loads((tmp_path / "evals" / RESULTS_FILE).read_text("utf-8"))
    record = results[str(PROMPT_VERSION)]
    assert record["runs"] == 2
    assert record["mean"] == record["metrics"]  # the fake model answers the same every time
    assert set(record["spread"].values()) == {0.0}
    windows = record["counts"]["units"]
    assert len(provider.requests) == 2 * windows  # the second run asked afresh
    cache = (tmp_path / "evals" / CACHE_FILE).read_text("utf-8").splitlines()
    # Only the first run is committed for replay.
    assert len(cache) == windows + len(provider.dedup_requests) // 2

    checked = runner.invoke(app, ["eval", "run"])
    assert checked.exit_code == 0, checked.output
    assert len(provider.requests) == 2 * windows


def test_mean_and_spread_over_runs(tmp_path: Path) -> None:
    cache = tmp_path / CACHE_FILE
    run = run_public_eval(tmp_path / "w", cache, live=True, provider=_provider())
    worse = dataclasses.replace(run, quality=dataclasses.replace(run.quality, found=0))
    summary = mean_and_spread([run.quality.metrics(), worse.quality.metrics()])
    recall = run.quality.metrics()["recall"]
    assert summary.mean["recall"] == pytest.approx(recall / 2, abs=1e-4)
    assert summary.spread["recall"] == pytest.approx(recall, abs=1e-4)
    # A share of nothing in one run: no mean over the other run alone.
    assert "consensus_match" not in summary.mean
    assert "consensus_match" not in summary.spread
    assert summary.incomplete == {"consensus_match": 1, "topic_match": 1, "merged_per_fact": 1}
    record = result_record([run, worse])
    assert record["incomplete"] == summary.incomplete
    assert "incomplete" not in result_record([run, run])


def test_curated_cases_report_source_recall_separately_from_answer_text() -> None:
    evals_dir = Path(__file__).resolve().parents[1] / "evals"
    result = CliRunner().invoke(app, ["eval", "run", "--dir", str(evals_dir)])
    assert result.exit_code == 0, result.output
    assert "faithful answer: source matches 1/1, answer text matches 1/1" in result.output
    assert "faithful paraphrase: source matches 1/1, answer text matches 1/1" in result.output
    assert "changed number: source matches 1/1, answer text matches 0/1" in result.output
    assert "changed unit: source matches 1/1, answer text matches 0/1" in result.output
    assert "dropped negation: source matches 1/1, answer text matches 0/1" in result.output
    assert "two questions at one anchor, before merge: source matches 2/2" in result.output
    assert any(
        f"two questions at one anchor, after merge: source matches {found}/2, extra cards 0"
        in result.output
        for found in (1, 2)
    )
    assert (
        "one question paraphrased, before merge: source matches 1/1, extra cards 1" in result.output
    )
    assert (
        "one question paraphrased, after merge: source matches 1/1, extra cards 0" in result.output
    )


@pytest.mark.parametrize("keep_paraphrases", [False, True])
def test_curated_replay_can_measure_recovery_and_extra_cards(
    monkeypatch: pytest.MonkeyPatch, keep_paraphrases: bool
) -> None:
    original = cards_module.merge_candidates

    def restore_distinct_sources(
        candidates: list[CardCandidate], order: dict[str, tuple[int, int]]
    ) -> list[CardCandidate]:
        # Simulate alternatives without changing the production merge. In this
        # fixture the sealant card cites message 5, which the torque cards omit.
        if keep_paraphrases or any(5 in c.card.message_ids for c in candidates):
            return candidates
        return original(candidates, order)

    monkeypatch.setattr(replay_cases, "merge_candidates", restore_distinct_sources)
    evals_dir = Path(__file__).resolve().parents[1] / "evals"
    result = CliRunner().invoke(app, ["eval", "run", "--dir", str(evals_dir)])
    assert result.exit_code == int(keep_paraphrases), result.output
    assert "two questions at one anchor, after merge: source matches 2/2" in result.output
    if keep_paraphrases:
        assert (
            "one question paraphrased, after merge: source matches 1/1, extra cards 1 [FAIL]"
            in result.output
        )


def test_curated_replay_rejects_counting_the_source_as_answer_fidelity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(replay_cases, "_torque_limit", lambda _: 80)
    evals_dir = Path(__file__).resolve().parents[1] / "evals"
    result = CliRunner().invoke(app, ["eval", "run", "--dir", str(evals_dir)])
    assert result.exit_code == 1, result.output
    assert "changed number: source matches 1/1, answer text matches 1/1 [FAIL]" in result.output
    assert "changed unit: source matches 1/1, answer text matches 1/1 [FAIL]" in result.output
    assert "dropped negation: source matches 1/1, answer text matches 1/1 [FAIL]" in result.output
