"""LLM layer: client behaviour with a fake provider, adapters with fake SDK clients."""

import dataclasses
import datetime as dt
import json
import re
import signal
import sqlite3
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self, cast

import anthropic
import httpx2
import openai
import pytest
from pydantic import BaseModel, ConfigDict, ValidationInfo, model_validator
from pydantic_core import PydanticCustomError
from typer.testing import CliRunner

from sarafan.cli import app
from sarafan.commands.common import finishing
from sarafan.config import DEFAULT_LLM_PRICES, LLMSettings, load_config, write_config
from sarafan.llm.check import INSTRUCTIONS
from sarafan.llm.client import (
    BudgetExceeded,
    CacheMiss,
    FileCache,
    LLMClient,
    TruncatedError,
)
from sarafan.llm.factory import make_client, make_provider, offline_provider
from sarafan.llm.providers import AnthropicProvider, OpenAIProvider, Provider, ProviderError
from sarafan.llm.types import (
    CacheKey,
    CallRecord,
    Completion,
    LLMError,
    Prices,
    RefusalError,
    Request,
    Turn,
    Usage,
)
from sarafan.storage import MIGRATIONS, Store
from sarafan.workspace import init_workspace, open_workspace
from tests.conftest import ExportFactory

PRICES = Prices(input=1.0, output=10.0, cache_read=0.1, cache_write=1.25)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    votes: int


def _request(max_output_tokens: int = 100) -> Request:
    return Request(
        instructions="Extract the question.",
        turns=(Turn("user", "Which oil fits?"),),
        schema=Answer.model_json_schema(),
        schema_name="answer",
        max_output_tokens=max_output_tokens,
    )


class FakeProvider:
    model = "fake-model"

    def options(self) -> dict[str, object]:
        return {"provider": "fake"}

    def __init__(self, *answers: str | Completion) -> None:
        self.answers = list(answers)
        self.requests: list[Request] = []

    def complete(self, request: Request) -> Completion:
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Completion):
            return answer
        return Completion(text=answer, usage=Usage(input=1000, output=100))

    def count_input_tokens(self, request: Request) -> int:
        return 2000


class Recorder:
    def __init__(self) -> None:
        self.calls: list[CallRecord] = []

    def record(self, call: CallRecord) -> None:
        self.calls.append(call)


class MemoryCache:
    def __init__(self) -> None:
        self.entries: dict[CacheKey, str] = {}

    def get(self, key: CacheKey) -> str | None:
        return self.entries.get(key)

    def put(self, key: CacheKey, response: str) -> None:
        self.entries[key] = response


VALID = '{"question": "Which oil fits?", "votes": 3}'


def test_a_call_log_failure_does_not_lose_the_paid_answer() -> None:
    class BrokenRecorder:
        def record(self, call: CallRecord) -> None:
            raise OSError("call log unavailable")

    cache = MemoryCache()
    client = LLMClient(FakeProvider(VALID), PRICES, cache, BrokenRecorder(), stage="cards")
    request = _request()
    key = client.key("window", "cards-v2")
    with pytest.raises(OSError, match="call log unavailable"):
        client.ask(request, Answer, key)
    assert Answer.model_validate_json(cache.entries[client.full_key(request, key)]).votes == 3


def _client(provider: Provider, **options: Any) -> tuple[LLMClient, MemoryCache, Recorder]:
    cache, recorder = MemoryCache(), Recorder()
    client = LLMClient(provider, PRICES, cache, recorder, stage="cards", **options)
    return client, cache, recorder


# Client


def test_answer_is_validated_cached_and_costed() -> None:
    provider = FakeProvider(VALID)
    client, cache, recorder = _client(provider)
    key = client.key("episode-hash", "v1")
    assert key == CacheKey("episode-hash", "v1", "fake-model")
    assert client.ask(_request(), Answer, key) == Answer(question="Which oil fits?", votes=3)
    # 1000 input at $1/M plus 100 output at $10/M.
    assert [(c.outcome, c.cost, c.stage) for c in recorder.calls] == [("ok", 0.002, "cards")]
    assert client.ask(_request(), Answer, key).votes == 3  # from the cache
    assert len(provider.requests) == 1
    assert (client.summary.requests, client.summary.cache_hits) == (1, 1)
    assert client.summary.cost == pytest.approx(0.002)
    assert client.full_key(_request(), key) in cache.entries


def test_invalid_answer_is_retried_with_the_error() -> None:
    provider = FakeProvider('{"question": "x"}', VALID)
    client, _, recorder = _client(provider)
    assert client.ask(_request(), Answer, client.key("h", "v1")).votes == 3
    retry = provider.requests[1]
    assert [t.role for t in retry.turns] == ["user", "assistant", "user"]
    assert retry.turns[1].text == '{"question": "x"}'
    assert "votes: Field required" in retry.turns[2].text
    assert [c.outcome for c in recorder.calls] == ["invalid", "ok"]
    assert [c.error_kind for c in recorder.calls] == ["missing", ""]
    assert client.summary.invalid == 1
    assert client.summary.invalid_kinds == {"missing": 1}


class Checked(BaseModel):
    """An answer whose check depends on the request (its validation context)."""

    question: str
    votes: int

    @model_validator(mode="after")
    def _within_limit(self, info: ValidationInfo) -> Self:
        limit = (info.context or {}).get("max_votes")
        if isinstance(limit, int) and self.votes > limit:
            raise PydanticCustomError("too_many_votes", "votes above {limit}", {"limit": limit})
        return self


def test_the_request_context_reaches_the_validators() -> None:
    provider = FakeProvider(VALID, '{"question": "Which oil fits?", "votes": 1}')
    client, _, recorder = _client(provider)
    request = dataclasses.replace(_request(), context={"max_votes": 2})
    assert client.ask(request, Checked, client.key("h", "v1")).votes == 1
    assert [c.error_kind for c in recorder.calls] == ["too_many_votes", ""]
    assert "votes above 2" in provider.requests[1].turns[2].text
    # Without a context the check does not apply (e.g. a cached answer).
    assert Checked.model_validate_json(VALID).votes == 3


def test_gives_up_after_three_attempts() -> None:
    truncated = Completion(text='{"question": "Which', usage=Usage(output=100), truncated=True)
    provider = FakeProvider("not json", "", truncated)
    client, cache, recorder = _client(provider)
    with pytest.raises(LLMError, match=r"no valid answer .* after 3 attempts"):
        client.ask(_request(), Answer, client.key("h", "v1"))
    assert [c.outcome for c in recorder.calls] == ["invalid", "invalid", "truncated"]
    assert provider.requests[2].turns[3].text == "(empty)"
    assert cache.entries == {}


def test_refusal_is_recorded_and_not_retried() -> None:
    refusal = Completion(text="", usage=Usage(input=1000, output=5), refused=True)
    provider = FakeProvider(refusal, VALID)
    client, cache, recorder = _client(provider)
    with pytest.raises(RefusalError, match="fake-model declined"):
        client.ask(_request(), Answer, client.key("h", "v1"))
    assert len(provider.requests) == 1  # no validation retry
    assert [(c.outcome, c.usage.output) for c in recorder.calls] == [("refused", 5)]
    assert cache.entries == {}


def test_budget_stops_the_run_and_keeps_finished_work() -> None:
    provider = FakeProvider(VALID, VALID, VALID)
    request = _request()
    # Each call costs $0.002; its worst case (every UTF-8 byte a token, the
    # whole output limit) is a little above $0.0026.
    worst = (
        len(request.instructions.encode())
        + len(request.turns[0].text.encode())
        + len(json.dumps(request.schema))
        + 1000
    ) * 1.25 / 1e6 + 100 * 10 / 1e6
    client, cache, _ = _client(provider, budget=0.005)
    assert client.worst_cost(request) == pytest.approx(worst)
    client.ask(request, Answer, client.key("first", "v1"))
    client.ask(request, Answer, client.key("second", "v1"))  # 0.002 + worst still fits
    with pytest.raises(BudgetExceeded, match=r"budget of \$0.01 reached: spent \$0.0040"):
        client.ask(request, Answer, client.key("third", "v1"))
    assert len(cache.entries) == 2
    assert len(provider.requests) == 2
    assert client.summary.cost == pytest.approx(0.004)


# Many requests at once


class ThreadedProvider:
    """Answers by the request's text: "slow", "fail" (a rate limit), "invalid" or valid.

    Keeps the most requests it ever had in flight at once.
    """

    model = "fake-model"

    def __init__(self, barrier: threading.Barrier | None = None) -> None:
        self.barrier = barrier
        self.lock = threading.Lock()
        self.in_flight = 0
        self.most_in_flight = 0
        self.started: list[str] = []
        self.release = threading.Event()  # lets "blocked" requests finish

    def options(self) -> dict[str, object]:
        return {}

    def complete(self, request: Request) -> Completion:
        text = request.turns[0].text
        with self.lock:
            self.started.append(text)
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            if self.barrier is not None:
                self.barrier.wait(timeout=5)  # breaks unless all of them are in flight
            if text.startswith("slow"):
                time.sleep(0.2)
            if text.startswith("fail"):
                raise ProviderError("rate limit still hit after 6 retries; try again later")
            if text.startswith("boom"):
                raise RuntimeError("a bug")
            if text.startswith("ctrl-c"):
                # These two tests are marked real_sigint_timing. The sleeps
                # leave time for the main thread to observe separate signals.
                signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
                time.sleep(0.05)
                if text.startswith("ctrl-c twice"):
                    signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
                    time.sleep(0.05)
            if text.startswith("blocked"):
                self.release.wait(timeout=5)
            answer = "{}" if text.startswith("invalid") else VALID
            return Completion(text=answer, usage=Usage(input=1000, output=100))
        finally:
            with self.lock:
                self.in_flight -= 1

    def count_input_tokens(self, request: Request) -> int:
        return 2000


def _jobs(*texts: str) -> list[tuple[Request, CacheKey]]:
    return [
        (dataclasses.replace(_request(), turns=(Turn("user", text),)), CacheKey(text, "v1", "m"))
        for text in texts
    ]


def _drain(results: Iterator[tuple[int, Answer | LLMError]], seen: list[int]) -> None:
    """Collect the indexes of valid answers until the iterator ends or raises."""
    for index, result in results:
        assert isinstance(result, Answer)
        seen.append(index)


def test_ask_all_overlaps_requests() -> None:
    provider = ThreadedProvider(threading.Barrier(4))
    client, cache, recorder = _client(provider, concurrency=4)
    results = dict(client.ask_all(_jobs("a", "b", "c", "d"), Answer))
    assert sorted(results) == [0, 1, 2, 3]
    assert all(isinstance(r, Answer) for r in results.values())
    assert provider.most_in_flight == 4
    assert len(cache.entries) == len(recorder.calls) == 4
    assert client.summary.cost == pytest.approx(4 * 0.002)


def test_ask_all_keeps_to_the_concurrency() -> None:
    provider = ThreadedProvider()
    client, _, _ = _client(provider, concurrency=2)
    assert len(list(client.ask_all(_jobs(*[f"slow {i}" for i in range(5)]), Answer))) == 5
    assert provider.most_in_flight == 2


def test_ask_all_yields_item_errors_and_cache_hits() -> None:
    provider = ThreadedProvider()
    client, cache, _ = _client(provider, concurrency=3)
    jobs = _jobs("known", "invalid", "new")
    request, key = jobs[0]
    cache.entries[client.full_key(request, key)] = VALID
    results = dict(client.ask_all(jobs, Answer))
    assert isinstance(results[0], Answer)
    assert isinstance(results[1], LLMError)
    assert "no valid answer" in str(results[1])
    assert isinstance(results[2], Answer)
    assert client.summary.cache_hits == 1
    assert client.summary.invalid == 3
    assert "known" not in provider.started


def test_ask_all_stops_on_a_rate_limit_and_finishes_what_is_in_flight() -> None:
    provider = ThreadedProvider()
    client, cache, _ = _client(provider, concurrency=2)
    seen: list[int] = []
    with pytest.raises(ProviderError, match="rate limit"):
        _drain(client.ask_all(_jobs("fail", "slow", "c", "d"), Answer), seen)
    assert seen == [1]  # the slow request in flight finished and was handed over
    assert sorted(provider.started) == ["fail", "slow"]  # nothing new after the stop
    assert len(cache.entries) == 1


def test_ask_all_never_exceeds_the_budget() -> None:
    provider = ThreadedProvider()
    request = _jobs("slow")[0][0]
    worst = LLMClient(provider, PRICES, MemoryCache(), Recorder(), stage="t").worst_cost(request)
    # Room for the worst case of three calls at once: the rest must wait, and
    # what is spent leaves room for fewer and fewer.
    budget = 3.5 * worst
    client, cache, _ = _client(provider, budget=budget, concurrency=8)
    done: list[int] = []
    with pytest.raises(BudgetExceeded, match="finished answers are kept"):
        _drain(client.ask_all(_jobs(*[f"slow {i}" for i in range(20)]), Answer), done)
    assert provider.most_in_flight == 3
    assert len(done) == len(provider.started) == len(cache.entries)
    assert client.summary.cost <= budget


def test_budget_accounts_for_completion_before_admitting_next_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FakeProvider(VALID, VALID)
    request = _request()
    client, _, recorder = _client(provider)
    client.budget = client.worst_cost(request)
    settlement_unlocked = threading.Event()
    resume_first_request = threading.Event()
    lock = client._lock

    class PauseAfterSettlement:
        worker_unlocks = 0

        def __enter__(self) -> None:
            lock.acquire()

        def __exit__(self, *exc: object) -> None:
            lock.release()
            if threading.current_thread() is not threading.main_thread():
                self.worker_unlocks += 1
                if self.worker_unlocks == 2:
                    # Admit the contender between releasing the reservation and
                    # the former, separate lock acquisition to record spending.
                    settlement_unlocked.set()
                    assert resume_first_request.wait(timeout=5)

    monkeypatch.setattr(client, "_lock", PauseAfterSettlement())
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(client.ask, request, Answer, client.key("first", "v1"))
        try:
            assert settlement_unlocked.wait(timeout=5)
            with pytest.raises(BudgetExceeded):
                client.ask(request, Answer, client.key("second", "v1"))
        finally:
            resume_first_request.set()
        assert first.result() == Answer.model_validate_json(VALID)
    assert provider.requests == [request]
    assert client.summary.cost == pytest.approx(0.002)
    assert len(recorder.calls) == 1


@pytest.fixture
def ctrl_c() -> Iterator[None]:
    """Ctrl-C raises KeyboardInterrupt here, also where the run inherited it ignored.

    A shell starts background jobs with SIGINT ignored, and Python then
    installs no handler: the signal the fake sends would do nothing.
    """
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.mark.usefixtures("ctrl_c")
@pytest.mark.real_sigint_timing
def test_ctrl_c_while_waiting_keeps_the_requests_in_flight() -> None:
    provider = ThreadedProvider()
    client, cache, _ = _client(provider, concurrency=3)
    told: list[int] = []
    client.on_interrupt = told.append
    seen: list[int] = []
    with pytest.raises(KeyboardInterrupt):
        _drain(client.ask_all(_jobs("ctrl-c", "slow 1", "slow 2", "never"), Answer), seen)
    assert told == [3]  # all three were still in flight
    assert sorted(seen) == [0, 1, 2]  # handed over, so the caller stores them
    assert sorted(provider.started) == ["ctrl-c", "slow 1", "slow 2"]
    assert len(cache.entries) == 3


def test_ctrl_c_in_the_caller_still_caches_the_requests_in_flight() -> None:
    provider = ThreadedProvider()
    client, cache, _ = _client(provider, concurrency=3)
    jobs = _jobs("fast", "slow 1", "slow 2")

    def store_first_then_interrupt() -> None:
        for _ in client.ask_all(jobs, Answer):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store_first_then_interrupt()
    assert len(cache.entries) == 3  # the slow ones finished into the cache
    rerun = dict(client.ask_all(jobs, Answer))
    assert sorted(rerun) == [0, 1, 2]
    assert len(provider.started) == 3  # nothing paid twice


@pytest.mark.usefixtures("ctrl_c")
@pytest.mark.real_sigint_timing
def test_a_second_ctrl_c_quits_without_waiting() -> None:
    provider = ThreadedProvider()
    client, cache, _ = _client(provider, concurrency=2)
    seen: list[int] = []
    try:
        with pytest.raises(KeyboardInterrupt):
            _drain(client.ask_all(_jobs("blocked", "ctrl-c twice"), Answer), seen)
        assert not provider.release.is_set()  # the blocked request is still running
        assert 0 not in seen
        assert all("blocked" not in key.content_hash for key in cache.entries)
    finally:
        provider.release.set()


class InterruptedCache(MemoryCache):
    """A Ctrl-C lands while the first answer is being written."""

    def __init__(self) -> None:
        super().__init__()
        self.fired = False

    def put(self, key: CacheKey, response: str) -> None:
        if not self.fired:
            self.fired = True
            signal.raise_signal(signal.SIGINT)
        super().put(key, response)


def test_ctrl_c_while_an_answer_is_stored_keeps_it() -> None:
    provider, cache, recorder = ThreadedProvider(), InterruptedCache(), Recorder()
    client = LLMClient(provider, PRICES, cache, recorder, stage="cards", concurrency=3)
    jobs = _jobs("fast", "slow 1", "slow 2")
    seen: list[int] = []
    with pytest.raises(KeyboardInterrupt):
        _drain(client.ask_all(jobs, Answer), seen)
    assert sorted(seen) == [0, 1, 2]
    assert len(recorder.calls) == len(cache.entries) == 3
    dict(client.ask_all(jobs, Answer))
    assert len(provider.started) == 3  # nothing sent again


class BrokenRecorder(Recorder):
    def record(self, call: CallRecord) -> None:
        if "boom" in call.key.content_hash:
            raise sqlite3.OperationalError("disk I/O error")
        super().record(call)


def test_lost_answers_are_logged_when_the_caller_is_gone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = ThreadedProvider()
    client = LLMClient(
        provider, PRICES, MemoryCache(), BrokenRecorder(), stage="cards", concurrency=3
    )

    def store_first_then_interrupt() -> None:
        for _ in client.ask_all(_jobs("fast", "slow boom", "invalid slow"), Answer):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store_first_then_interrupt()
    assert "lost the answer of a request in flight" in caplog.text


def test_ask_all_sends_one_request_per_key() -> None:
    provider = ThreadedProvider()
    client, _, _ = _client(provider, concurrency=4)
    results = list(client.ask_all(_jobs("slow", "other", "slow"), Answer))
    assert sorted(index for index, _ in results) == [0, 1, 2]
    assert sorted(provider.started) == ["other", "slow"]


def test_an_unexpected_error_keeps_the_requests_in_flight() -> None:
    provider = ThreadedProvider()
    client, cache, _ = _client(provider, concurrency=3)
    seen: list[int] = []
    with pytest.raises(RuntimeError, match="a bug"):
        _drain(client.ask_all(_jobs("boom", "slow 1", "slow 2", "never"), Answer), seen)
    assert sorted(seen) == [1, 2]
    assert len(cache.entries) == 2
    assert "never" not in provider.started


def test_worst_cost_counts_bytes() -> None:
    client, _, _ = _client(FakeProvider())
    plain = dataclasses.replace(_request(), turns=(Turn("user", "ab"),))
    emoji = dataclasses.replace(_request(), turns=(Turn("user", "\U0001f697\U0001f697"),))
    # Two four-byte characters count as eight tokens, two letters as two.
    assert client.worst_cost(emoji) - client.worst_cost(plain) == pytest.approx(6 * 1.25 / 1e6)


class CountingProvider(ThreadedProvider):
    def count_input_tokens(self, request: Request) -> int:
        assert self.barrier is not None
        self.barrier.wait(timeout=5)  # breaks unless all counts run at once
        return 2000


def test_dry_run_counts_tokens_concurrently() -> None:
    client, cache, _ = _client(CountingProvider(threading.Barrier(3)), concurrency=3)
    jobs = _jobs("known", "a", "b", "c")
    cache.entries[client.full_key(*jobs[0])] = VALID
    # Three uncached requests: 2000 input tokens at $1/M plus 100 output at $10/M each.
    assert client.estimate_all(jobs) == pytest.approx(3 * 0.003)
    assert client.summary.cache_hits == 1
    assert client.summary.estimated_cost == pytest.approx(0.009)


def test_ask_all_in_replay_mode_stops_at_a_miss() -> None:
    provider = ThreadedProvider()
    client, cache, _ = _client(provider, mode="replay", concurrency=2)
    jobs = _jobs("known", "unknown", "later")
    cache.entries[client.full_key(*jobs[0])] = VALID
    seen: list[int] = []
    with pytest.raises(CacheMiss):
        _drain(client.ask_all(jobs, Answer), seen)
    assert seen == [0]
    assert provider.started == []


def test_replay_reads_only_from_the_cache() -> None:
    provider = FakeProvider()
    client, cache, _ = _client(provider, mode="replay")
    cache.entries[client.full_key(_request(), client.key("known", "v1"))] = VALID
    assert client.ask(_request(), Answer, client.key("known", "v1")).votes == 3
    with pytest.raises(CacheMiss, match="replay mode"):
        client.ask(_request(), Answer, client.key("unknown", "v1"))
    assert provider.requests == []


def test_dry_run_estimate() -> None:
    client, cache, recorder = _client(FakeProvider())
    cache.entries[client.full_key(_request(), client.key("known", "v1"))] = VALID
    assert client.estimate(_request(), client.key("known", "v1")) == 0.0
    # 2000 counted input tokens at $1/M plus the 100-token output limit at $10/M.
    assert client.estimate(_request(), client.key("new", "v1")) == pytest.approx(0.003)
    assert client.summary.estimated_cost == pytest.approx(0.003)
    assert recorder.calls == []


def test_usage_cost() -> None:
    usage = Usage(input=1_000_000, output=1_000_000, cache_read=1_000_000, cache_write=1_000_000)
    assert usage.cost(PRICES) == pytest.approx(12.35)
    assert Usage(1, 2, 3, 4) + Usage(1, 1, 1, 1) == Usage(2, 3, 4, 5)


# Caches


def test_file_cache_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "synthetic.jsonl"
    cache = FileCache(path)
    cache.put(CacheKey("b", "v1", "m"), '{"text": "Grüße"}')
    cache.put(CacheKey("a", "v1", "m"), "{}")
    cache.save()
    lines = path.read_text("utf-8").splitlines()
    assert ['"a"' in lines[0], '"b"' in lines[1]] == [True, True]  # sorted by key
    assert "Grüße" in lines[1]  # readable, not escaped
    assert FileCache(path).get(CacheKey("b", "v1", "m")) == '{"text": "Grüße"}'
    assert FileCache(tmp_path / "absent.jsonl").get(CacheKey("a", "v1", "m")) is None


def test_file_cache_save_only_used_keeps_reads_and_writes(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    original = FileCache(path)
    read, unused, added = [CacheKey(key, "cards-v2", "model") for key in ("read", "unused", "new")]
    original.put(read, "{}")
    original.put(unused, "{}")
    original.save()
    active = FileCache(path)
    assert active.get(read) == "{}"
    active.put(added, "{}")
    active.save(only_used=True)
    saved = FileCache(path)
    assert saved.get(read) == "{}"
    assert saved.get(added) == "{}"
    assert saved.get(unused) is None


def test_store_cache_and_cost_log(tmp_path: Path) -> None:
    with Store.open(tmp_path / "state.sqlite", 1) as store:
        key = CacheKey("h", "v1", "m")
        assert store.llm.get(key) is None
        store.llm.put(key, VALID)
        assert store.llm.get(key) == VALID
        assert store.llm.cached_answers() == 1
        now = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
        for outcome in ("invalid", "ok"):
            store.llm.record(CallRecord("cards", key, Usage(10, 5, 2, 1), 0.5, outcome, now))
        (totals,) = store.llm.llm_totals()
    assert (totals.stage, totals.model, totals.requests, totals.failed) == ("cards", "m", 2, 1)
    assert totals.usage == Usage(20, 10, 4, 2)
    assert totals.cost == pytest.approx(1.0)


# Anthropic adapter


class FakeAnthropicMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response

    def count_tokens(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(input_tokens=1234)


def _anthropic(
    stop_reason: str = "end_turn", *, cache_write: int | None = None
) -> tuple[AnthropicProvider, FakeAnthropicMessages]:
    response = SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=VALID),
        ],
        usage=SimpleNamespace(
            input_tokens=50,
            output_tokens=20,
            cache_read_input_tokens=900,
            cache_creation_input_tokens=cache_write,
        ),
    )
    messages = FakeAnthropicMessages(response)
    fake = cast(anthropic.Anthropic, SimpleNamespace(messages=messages))
    return AnthropicProvider("claude-haiku-5-5", effort="low", client=fake), messages


def test_anthropic_request_and_usage() -> None:
    provider, messages = _anthropic()
    request = Request(
        instructions="Shared instructions",
        turns=(Turn("user", "q"), Turn("assistant", "bad"), Turn("user", "fix")),
        schema={"type": "object"},
        schema_name="answer",
        max_output_tokens=777,
    )
    completion = provider.complete(request)
    assert completion == Completion(text=VALID, usage=Usage(50, 20, 900, 0))
    call = messages.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["max_tokens"] == 777
    assert call["system"] == [
        {"type": "text", "text": "Shared instructions", "cache_control": {"type": "ephemeral"}}
    ]
    assert [m["role"] for m in call["messages"]] == ["user", "assistant", "user"]
    assert call["output_config"] == {
        "format": {"type": "json_schema", "schema": {"type": "object"}},
        "effort": "low",
    }
    assert provider.count_input_tokens(request) == 1234
    # The schema adds prompt tokens, so the count sends it too.
    assert messages.calls[1]["output_config"] == call["output_config"]


def test_anthropic_refusal_and_truncation() -> None:
    refused = _anthropic("refusal")[0].complete(_request())
    # The text block is ignored on a refusal; the billed tokens are kept.
    assert refused == Completion(text="", usage=Usage(50, 20, 900, 0), refused=True)
    assert _anthropic("max_tokens")[0].complete(_request()).truncated


def test_anthropic_accounts_for_cache_write_tokens() -> None:
    provider, _ = _anthropic(cache_write=120)
    assert provider.complete(_request()).usage == Usage(50, 20, 900, 120)


# OpenAI adapter


class FakeCompletions:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


def _openai(
    finish: str = "stop", refusal: str | None = None, usage: Any = "default"
) -> tuple[OpenAIProvider, FakeCompletions]:
    if usage == "default":
        usage = SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=30,
            prompt_tokens_details=SimpleNamespace(cached_tokens=800),
        )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish, message=SimpleNamespace(content=VALID, refusal=refusal)
            )
        ],
        usage=usage,
    )
    completions = FakeCompletions(response)
    fake = cast(openai.OpenAI, SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    return OpenAIProvider("gpt-test", client=fake), completions


def test_openai_request_and_usage() -> None:
    provider, completions = _openai()
    completion = provider.complete(_request(max_output_tokens=55))
    assert completion == Completion(text=VALID, usage=Usage(input=200, output=30, cache_read=800))
    call = completions.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "Extract the question."}
    assert call["max_completion_tokens"] == 55
    assert call["response_format"]["json_schema"]["name"] == "answer"
    # A local estimate: about 2.5 characters per token, schema included.
    schema_chars = len(json.dumps(Answer.model_json_schema()))
    assert provider.count_input_tokens(_request()) == round((21 + 15 + schema_chars) / 2.5)


def test_openai_refusal_truncation_and_missing_usage() -> None:
    refused = _openai(refusal="no")[0].complete(_request())
    assert refused.refused
    assert refused.text == ""
    assert refused.usage is not None
    assert refused.usage.output == 30
    completion = _openai(finish="length", usage=None)[0].complete(_request())
    assert completion.truncated
    assert completion.usage is None


def test_missing_openai_usage_consumes_the_budget_and_keeps_the_answer() -> None:
    provider, completions = _openai(usage=None)
    request = _request()
    client, _, recorder = _client(provider)
    worst = client.worst_cost(request)
    client.budget = worst
    key = client.key("first", "v1")

    answer = client.ask(request, Answer, key)
    assert answer == Answer.model_validate_json(VALID)
    assert client.ask(request, Answer, key) == answer
    with pytest.raises(BudgetExceeded):
        client.ask(request, Answer, client.key("second", "v1"))

    assert len(completions.calls) == 1
    assert client.summary.requests == client.summary.cache_hits == 1
    assert client.summary.cost == pytest.approx(worst)
    assert client.summary.usage == Usage()
    [call] = recorder.calls
    assert call.cost_estimated
    assert call.cost == pytest.approx(worst)


def test_explicit_zero_openai_usage_is_not_estimated(caplog: pytest.LogCaptureFixture) -> None:
    zero_usage = SimpleNamespace(prompt_tokens=0, completion_tokens=0, prompt_tokens_details=None)
    provider, completions = _openai(usage=zero_usage)
    request = _request()
    client, _, recorder = _client(provider)
    client.budget = client.worst_cost(request)

    for name in ("first", "second"):
        client.ask(request, Answer, client.key(name, "v1"))

    assert len(completions.calls) == 2
    assert client.summary.cost == 0
    assert [(call.usage, call.cost, call.cost_estimated) for call in recorder.calls] == [
        (Usage(), 0, False),
        (Usage(), 0, False),
    ]
    assert "omitted token usage" not in caplog.text


def test_missing_usage_is_estimated_for_each_retry_and_refusal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = FakeProvider(
        Completion(text="invalid JSON", usage=None),
        Completion(text="", usage=None, truncated=True),
        Completion(text="", usage=None, refused=True),
    )
    request = _request()
    client, cache, recorder = _client(provider)

    with pytest.raises(RefusalError):
        client.ask(request, Answer, client.key("refusal", "v1"))

    first, correction, enlarged = provider.requests
    assert correction.turns != first.turns
    assert enlarged.max_output_tokens == 2 * correction.max_output_tokens
    estimates = [client.worst_cost(attempt) for attempt in (first, correction, enlarged)]
    assert [call.outcome for call in recorder.calls] == ["invalid", "truncated", "refused"]
    assert all(call.cost_estimated for call in recorder.calls)
    assert [call.cost for call in recorder.calls] == pytest.approx(estimates)
    assert client.summary.cost == pytest.approx(sum(estimates))
    assert cache.entries == {}
    assert caplog.text.count("omitted token usage") == 1


# Settings and factory


def test_llm_settings_defaults_and_round_trip(make_export: ExportFactory) -> None:
    export = make_export()
    init_workspace(export)
    config = open_workspace(export).config
    assert config.llm == LLMSettings()
    assert (config.llm.provider, config.llm.model) == ("anthropic", "claude-haiku-5-5")
    assert config.llm.prices == DEFAULT_LLM_PRICES
    path = export.parent / "sarafan.toml"
    custom = LLMSettings(
        provider="openai",
        model="local-model",
        base_url="http://localhost:8080/v1",
        effort="medium",
        concurrency=1,
        prices=Prices(input=0, output=0, cache_read=0, cache_write=0),
    )
    write_config(path, config.model_copy(update={"llm": custom}))
    assert load_config(path).llm == custom
    assert "concurrency = 1" in path.read_text("utf-8")
    with pytest.raises(ValueError, match="concurrency"):
        LLMSettings(concurrency=0)


def test_base_url_only_for_openai() -> None:
    with pytest.raises(ValueError, match="base_url is only for"):
        LLMSettings(base_url="http://localhost:8080/v1")


def test_offline_provider_needs_no_key_and_keys_like_the_real_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for settings in (
        LLMSettings(effort="high"),
        LLMSettings(provider="openai", model="gpt-test", base_url="http://x/v1"),
    ):
        offline = offline_provider(settings)
        assert offline.model == settings.model
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        assert offline.options() == make_provider(settings).options()
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        monkeypatch.delenv("OPENAI_API_KEY")


def test_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    default = make_provider(LLMSettings())
    assert isinstance(default, AnthropicProvider)
    assert default.effort == "low"  # explicit: the model's own default is medium
    openai_settings = LLMSettings(provider="openai", model="gpt-test", base_url="http://x/v1")
    assert isinstance(make_provider(openai_settings), OpenAIProvider)
    replay = tmp_path / "replay.jsonl"
    recorder_client = LLMClient(
        FakeProvider(VALID), PRICES, FileCache(replay), Recorder(), stage="cards"
    )
    recorder_client.ask(_request(), Answer, recorder_client.key("h", "v1"))
    cast(FileCache, recorder_client.cache).save()  # recording the replay file
    with Store.open(tmp_path / "state.sqlite", 1) as store:
        client = make_client(
            store,
            LLMSettings(),
            stage="cards",
            mode="replay",
            replay_file=replay,
            provider=FakeProvider(),
        )
        assert client.ask(_request(), Answer, client.key("h", "v1")).votes == 3
        live = make_client(store, LLMSettings(), stage="cards", provider=FakeProvider(VALID))
        assert live.concurrency == 8
        live.ask(_request(), Answer, live.key("h2", "v1"))
        assert store.llm.get(live.full_key(_request(), live.key("h2", "v1"))) is not None


def test_stats_show_llm_totals(make_export: ExportFactory) -> None:
    export = make_export()
    init_workspace(export)
    workspace = open_workspace(export)
    with workspace.open_store() as store:
        client = make_client(
            store, workspace.config.llm, stage="cards", provider=FakeProvider(VALID)
        )
        client.ask(_request(), Answer, client.key("h", "v1"))
    lines = CliRunner().invoke(app, ["stats", str(export)]).output.splitlines()
    at = lines.index("llm")
    cost = f"${Usage(input=1000, output=100).cost(DEFAULT_LLM_PRICES):.4f}"
    assert lines[at + 1 :] == [
        "  cached answers: 1",
        "  cards (fake-model): 1 requests (0 failed), tokens in 1000, out 100, "
        f"cache read 0, cache write 0, {cost}",
        f"  total cost: {cost}",
    ]
    with workspace.open_store() as store:
        client = make_client(
            store,
            workspace.config.llm,
            stage="cards",
            provider=FakeProvider("{}", '{"question": "x"}', VALID),
        )
        client.ask(_request(), Answer, client.key("h2", "v1"))
    lines = CliRunner().invoke(app, ["stats", str(export)]).output.splitlines()
    assert lines[-1] == "  invalid answers (cards): missing 2"


# llm-check (a live command; here with a fake provider)


class CheckProvider:
    model = "fake-model"

    def options(self) -> dict[str, object]:
        return {}

    def __init__(self, answer: str, cache_read: int = 600, refuse: bool = False) -> None:
        self.answer, self.cache_read, self.refuse, self.calls = answer, cache_read, refuse, 0

    def complete(self, request: Request) -> Completion:
        self.calls += 1
        first = self.calls == 1
        usage = Usage(
            input=40,
            output=12,
            cache_read=0 if first else self.cache_read,
            cache_write=650 if first else 0,
        )
        return Completion(text=self.answer, usage=usage, refused=self.refuse)

    def count_input_tokens(self, request: Request) -> int:
        return 0


def _run_check(
    monkeypatch: pytest.MonkeyPatch, provider: Any, args: list[str] | None = None
) -> Any:
    monkeypatch.setattr("sarafan.llm.check.make_provider", lambda settings: provider)
    return CliRunner().invoke(app, ["llm-check", *(args or [])])


def test_llm_check_reports_both_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run_check(monkeypatch, CheckProvider('{"ok": true, "word": "sarafan"}'))
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "model: claude-haiku-5-5 (anthropic, effort low)"
    assert lines[1].startswith("call 1: valid, tokens in 40, out 12, cache read 0, cache write 650")
    assert lines[2].startswith("call 2: valid, tokens in 40, out 12, cache read 600, cache write 0")
    assert lines[3] == "prompt caching: works"


def test_llm_check_reports_unknown_cost_and_cache_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = Completion(text='{"ok": true, "word": "sarafan"}', usage=None)
    result = _run_check(monkeypatch, FakeProvider(answer, answer))

    assert result.exit_code == 0, result.output
    assert "call 1: valid, token usage and cost unknown" in result.output
    assert "call 2: valid, token usage and cost unknown" in result.output
    assert "prompt caching: unknown" in result.output


def test_llm_check_flags_problems(monkeypatch: pytest.MonkeyPatch) -> None:
    no_cache = _run_check(
        monkeypatch, CheckProvider('{"ok": true, "word": "sarafan"}', cache_read=0)
    )
    assert no_cache.exit_code == 0
    assert "prompt caching: no cache read on the repeated call" in no_cache.output
    invalid = _run_check(monkeypatch, CheckProvider('{"ok": true}'))
    assert invalid.exit_code == 1
    assert "call 1: invalid" in invalid.output
    refused = _run_check(monkeypatch, CheckProvider("", refuse=True))
    assert refused.exit_code == 1
    assert "call 1: refused" in refused.output


def test_llm_check_reports_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken(CheckProvider):
        def complete(self, request: Request) -> Completion:
            raise anthropic.APIConnectionError(request=None)  # type: ignore[arg-type]

    result = _run_check(monkeypatch, Broken(""))
    assert result.exit_code == 1
    assert "error: APIConnectionError" in result.output


def test_llm_check_uses_the_chat_settings(
    monkeypatch: pytest.MonkeyPatch, make_export: ExportFactory
) -> None:
    export = make_export()
    init_workspace(export)
    path = export.parent / "sarafan.toml"
    config = load_config(path)
    write_config(path, config.model_copy(update={"llm": LLMSettings(effort="medium")}))
    provider = CheckProvider('{"ok": true, "word": "sarafan"}')
    result = _run_check(monkeypatch, provider, [str(export)])
    assert "effort medium" in result.output.splitlines()[0]


def test_check_prefix_is_long_enough_to_cache() -> None:
    # At roughly 4 characters per English token, well above 512 tokens.
    assert len(INSTRUCTIONS) > 4 * 512 * 1.5


# Cache key, truncation, provider errors, long prompts (task #11 follow-ups)


def test_cache_key_covers_the_request() -> None:
    provider = FakeProvider(VALID, VALID, VALID, VALID)
    client, _, _ = _client(provider)
    key = client.key("episode", "v1")
    client.ask(_request(), Answer, key)
    client.ask(_request(), Answer, key)  # same request: from the cache
    assert len(provider.requests) == 1
    # A changed topic list in the instructions, or a changed schema, is a new request.
    client.ask(dataclasses.replace(_request(), instructions="Topics: A, B"), Answer, key)
    client.ask(dataclasses.replace(_request(), schema={"type": "object"}), Answer, key)
    assert len(provider.requests) == 3
    # Different provider options (e.g. effort) do not share answers either.
    other = FakeProvider(VALID)
    other.options = lambda: {"provider": "fake", "effort": "high"}  # type: ignore[method-assign]
    assert client.full_key(_request(), key) != LLMClient(
        other, PRICES, MemoryCache(), Recorder(), stage="cards"
    ).full_key(_request(), key)


def _cut_off(text: str = '{"question": "Wh') -> Completion:
    return Completion(text=text, usage=Usage(input=10, output=100), truncated=True)


def test_truncated_answer_is_retried_once_with_twice_the_limit() -> None:
    provider = FakeProvider(_cut_off(), VALID)
    client, _, recorder = _client(provider)
    assert client.ask(_request(max_output_tokens=100), Answer, client.key("h", "v1")).votes == 3
    retry = provider.requests[1]
    assert retry.max_output_tokens == 200
    assert retry.turns == _request().turns  # the cut-off text is not sent back
    assert [c.outcome for c in recorder.calls] == ["truncated", "ok"]


def test_truncated_twice_fails_the_item() -> None:
    provider = FakeProvider(_cut_off(), _cut_off())
    client, cache, recorder = _client(provider)
    with pytest.raises(TruncatedError, match="cut off at 200 tokens"):
        client.ask(_request(max_output_tokens=100), Answer, client.key("h", "v1"))
    assert [c.outcome for c in recorder.calls] == ["truncated", "truncated"]
    assert cache.entries == {}


def _status_error(cls: Any, status: int) -> Any:
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.test/v1"))
    return cls("server says no", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (_status_error(anthropic.AuthenticationError, 401), "rejected the key: check ANTHROPIC"),
        (_status_error(anthropic.PermissionDeniedError, 403), "denied access: server says no"),
        (_status_error(anthropic.RateLimitError, 429), "rate limit still hit after 6 retries"),
        (_status_error(anthropic.InternalServerError, 500), "Anthropic error 500"),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")), "cannot reach"),
        (anthropic.AnthropicError("no credentials"), "is ANTHROPIC_API_KEY set?"),
    ],
)
def test_anthropic_errors_become_user_errors(error: Exception, message: str) -> None:
    class Failing:
        def create(self, **kwargs: Any) -> Any:
            raise error

        count_tokens = create

    fake = cast(anthropic.Anthropic, SimpleNamespace(messages=Failing()))
    provider = AnthropicProvider("claude-haiku-5-5", effort="low", client=fake)
    with pytest.raises(ProviderError, match=re.escape(message)):
        provider.complete(_request())
    with pytest.raises(ProviderError):
        provider.count_input_tokens(_request())


def test_openai_errors_become_user_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="is OPENAI_API_KEY set"):
        OpenAIProvider("gpt-test")

    class Failing:
        def create(self, **kwargs: Any) -> Any:
            raise _status_error(openai.RateLimitError, 429)

    fake = cast(openai.OpenAI, SimpleNamespace(chat=SimpleNamespace(completions=Failing())))
    with pytest.raises(ProviderError, match="OpenAI rate limit"):
        OpenAIProvider("gpt-test", client=fake).complete(_request())


def test_long_prompts_are_flagged(caplog: pytest.LogCaptureFixture) -> None:
    big = Completion(text=VALID, usage=Usage(input=1_000, cache_read=99_500))
    provider = FakeProvider(big)
    provider.count_input_tokens = lambda request: 150_000  # type: ignore[method-assign]
    client, _, _ = _client(provider)
    client.estimate(_request(), client.key("dry", "v1"))
    client.ask(_request(), Answer, client.key("h", "v1"))
    assert client.summary.long_prompts == 2
    assert "above the 100000-token price tier" in caplog.text
    assert "under-counted" in caplog.text


def test_migration_to_v10_keeps_calls(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("".join(MIGRATIONS[:9]) + "PRAGMA user_version = 9;")
    conn.execute(
        "INSERT INTO llm_calls VALUES"
        " (1, 0, 'cards', 'h', 'v1', 'm', 'r', 10, 5, 2, 1, 0.5, 'invalid')"
    )
    conn.commit()
    conn.close()
    with Store.open(path, 1) as store:
        now = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
        key = CacheKey("h", "v1", "m", "r")
        store.llm.record(
            CallRecord("cards", key, Usage(1, 1), 0.1, "invalid", now, "card_language")
        )
        assert store.llm.invalid_kinds() == {"cards": {"card_language": 1, "unknown": 1}}
        (totals,) = store.llm.llm_totals()
    assert (totals.requests, totals.failed) == (2, 2)


def test_migration_to_v7_keeps_rows_and_allows_refusals(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("".join(MIGRATIONS[:6]) + "PRAGMA user_version = 6;")
    conn.execute("INSERT INTO llm_cache VALUES (1, 'h', 'v1', 'm', '{}', 0)")
    conn.execute(
        "INSERT INTO llm_calls VALUES (1, 0, 'cards', 'h', 'v1', 'm', 10, 5, 2, 1, 0.5, 'ok')"
    )
    with pytest.raises(sqlite3.IntegrityError):  # the v6 CHECK rejects refusals
        conn.execute(
            "INSERT INTO llm_calls VALUES (1, 0, 'cards', 'h', 'v1', 'm', 0, 0, 0, 0, 0, 'refused')"
        )
    conn.commit()
    conn.close()
    with Store.open(path, 1) as store:
        assert store.llm.get(CacheKey("h", "v1", "m")) == "{}"  # kept, empty request hash
        assert store.llm.get(CacheKey("h", "v1", "m", "any-real-hash")) is None
        now = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
        store.llm.record(
            CallRecord("cards", CacheKey("h", "v1", "m", "r"), Usage(1, 1), 0.1, "refused", now)
        )
        (totals,) = store.llm.llm_totals()
    assert (totals.requests, totals.failed) == (2, 1)
    assert totals.cost == pytest.approx(0.6)


def test_cli_says_it_is_finishing(capsys: pytest.CaptureFixture[str]) -> None:
    finishing(3)
    assert "finishing 3 requests in flight; Ctrl-C again to quit" in capsys.readouterr().err
