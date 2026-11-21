"""The one entry point for model calls: cache, validation, cost and budget.

Every answer is validated against a pydantic model on our side; an invalid
answer is retried up to twice with the validation error in the prompt.
Validated answers are cached by content hash, prompt version, model and
request hash. A repeat can reuse them and an interrupt keeps finished work.
"""

import datetime as dt
import hashlib
import json
import logging
import queue
import signal
import threading
from collections import Counter, deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol, Self

from pydantic import BaseModel, ValidationError

from sarafan.errors import SarafanError
from sarafan.llm.providers import Provider, ProviderError
from sarafan.llm.types import (
    CacheKey,
    CallRecord,
    Completion,
    LLMError,
    Outcome,
    Prices,
    RefusalError,
    Request,
    Turn,
    Usage,
)

MAX_ATTEMPTS = 3  # the first answer plus two retries
# Tokens the provider adds around a structured-output request, for the
# worst-case cost that the budget is checked against.
PROMPT_OVERHEAD_TOKENS = 1000

# Prompts above this size are priced higher by some models (Claude Haiku 5.5),
# which the configured prices do not model; reaching it signals a bug.
LONG_PROMPT_TOKENS = 100_000

logger = logging.getLogger(__name__)

Mode = Literal["live", "replay"]
# A stage's progress: (requests done, requests to send, cost so far in USD).
type Progress = Callable[[int, int, float], None]


class ResponseCache(Protocol):
    def get(self, key: CacheKey) -> str | None: ...

    def put(self, key: CacheKey, response: str) -> None: ...


class CallRecorder(Protocol):
    def record(self, call: CallRecord) -> None: ...


class BudgetExceeded(SarafanError):
    """The run's budget is spent; finished answers are already cached."""


class TruncatedError(LLMError):
    """The answer did not fit even into twice the output token limit."""


class CacheMiss(SarafanError):
    """Replay mode found no cached answer."""


@dataclass
class _Resolution[T: BaseModel]:
    """What one request came to, before it is accounted on the caller's thread."""

    key: CacheKey
    calls: list[tuple[Usage | None, float, Outcome, str]] = field(default_factory=list)
    answer: T | None = None
    error: SarafanError | None = None


class _Workers:
    """Daemon threads, all started up front, that run submitted calls.

    Unlike ThreadPoolExecutor, submitting never starts a thread (a long,
    interruptible step after the job is queued) and the interpreter does not
    join these threads at exit, so a second Ctrl-C ends the run at once.
    The first Ctrl-C lets already paid-for calls finish and cache their answers
    without starting new calls.
    """

    def __init__(self, count: int) -> None:
        self.jobs: queue.SimpleQueue[tuple[Future[Any], Callable[[], Any]] | None] = (
            queue.SimpleQueue()
        )
        self.threads = [
            threading.Thread(target=self._work, name=f"llm-{n}", daemon=True) for n in range(count)
        ]
        for thread in self.threads:
            thread.start()

    def submit[R](self, call: Callable[[], R]) -> Future[R]:
        future: Future[R] = Future()
        self.jobs.put((future, call))
        return future

    def close(self) -> None:
        for _ in self.threads:
            self.jobs.put(None)

    def _work(self) -> None:
        while (job := self.jobs.get()) is not None:
            future, call = job
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(call())
                except BaseException as exc:  # handed to the caller
                    future.set_exception(exc)


class _HeldInterrupt:
    """Holds a Ctrl-C back until a step that must not be cut has run.

    Used around steps whose interruption would lose a paid answer: queueing
    a request together with its bookkeeping, and taking a finished one out of
    the bookkeeping together with caching it. `held` says whether a Ctrl-C
    came meanwhile. Signal handlers can only be set on the main thread;
    elsewhere nothing is held.
    """

    def __init__(self) -> None:
        self.held = False
        self._installed = False
        self._previous: Any = None

    def __enter__(self) -> Self:
        if threading.current_thread() is threading.main_thread():
            self._previous = signal.signal(signal.SIGINT, self._hold)
            self._installed = True
        return self

    def _hold(self, signum: int, frame: object) -> None:
        self.held = True

    def __exit__(self, *exc: object) -> None:
        if self._installed:
            previous = self._previous if self._previous is not None else signal.default_int_handler
            signal.signal(signal.SIGINT, previous)


class _Batch[T: BaseModel]:
    """The bookkeeping of one LLMClient.ask_all call; used on the caller's thread."""

    def __init__(
        self, client: LLMClient, jobs: Sequence[tuple[Request, CacheKey]], answer: type[T]
    ) -> None:
        self.client = client
        self.answer = answer
        self.pending = deque(enumerate(jobs))
        self.running: dict[Future[_Resolution[T]], tuple[CacheKey, list[int]]] = {}
        self.by_key: dict[CacheKey, Future[_Resolution[T]]] = {}
        self.stop: BaseException | None = None
        self.workers = _Workers(min(client.concurrency, len(jobs)))

    def interrupt(self, exc: KeyboardInterrupt) -> None:
        """A Ctrl-C: the first stops new requests, a second one ends the run at once."""
        if isinstance(self.stop, KeyboardInterrupt):
            raise exc
        self.stop = exc
        if self.running and self.client.on_interrupt is not None:
            self.client.on_interrupt(len(self.running))

    def start(self) -> list[tuple[int, T]]:
        """Submit jobs up to the concurrency; the cache hits met on the way."""
        client, hits = self.client, []
        while self.pending and self.stop is None and len(self.running) < client.concurrency:
            index, (request, short_key) = self.pending.popleft()
            key = client.full_key(request, short_key)
            if key in self.by_key:  # the same request is already in flight
                self.running[self.by_key[key]][1].append(index)
                continue
            cached = client._cached(key, self.answer)
            if cached is not None:
                hits.append((index, cached))
            elif client.mode == "replay":
                self.stop = CacheMiss(f"no cached answer for {key} (replay mode)")
            else:
                call = partial(client._resolve, request, self.answer, key)
                with _HeldInterrupt() as hold:
                    future = self.workers.submit(call)
                    self.running[future], self.by_key[key] = (key, [index]), future
                if hold.held:
                    self.interrupt(KeyboardInterrupt())
        return hits

    def order(self, future: Future[_Resolution[T]]) -> list[int]:
        return self.running[future][1]

    def take(self, future: Future[_Resolution[T]]) -> tuple[list[tuple[int, T | LLMError]], bool]:
        """Account and cache a finished request: its answer or item error per job.

        Also says whether a Ctrl-C was held back meanwhile.
        """
        results: list[tuple[int, T | LLMError]] = []
        with _HeldInterrupt() as hold:
            key, indexes = self.running.pop(future)
            del self.by_key[key]
            try:
                result: T | LLMError = self.client._finish(future.result())
            except (BudgetExceeded, ProviderError) as exc:
                self.stop = self.stop or exc
            except LLMError as exc:
                results = [(index, exc) for index in indexes]
            except Exception as exc:  # a bug: still keep what else is in flight
                self.stop = self.stop or exc
            else:
                results = [(index, result) for index in indexes]
        return results, hold.held

    def settle(self) -> None:
        """Finish requests in flight into the cache when nobody reads the answers.

        A Ctrl-C here (the second one) gives up on them; the caller's first
        one is already on its way out.
        """
        try:
            for future in as_completed(self.running):
                try:
                    self.client._finish(future.result())
                except SarafanError:
                    continue  # an item error or a stop: nobody reads it
                except Exception:
                    logger.warning("lost the answer of a request in flight", exc_info=True)
        except KeyboardInterrupt:
            return


@dataclass
class RunSummary:
    requests: int = 0  # requests sent to the provider, retries included
    cache_hits: int = 0
    invalid: int = 0  # answers that failed validation
    invalid_kinds: Counter[str] = field(default_factory=Counter)  # by error kind
    usage: Usage = field(default_factory=Usage)
    cost: float = 0.0
    estimated_cost: float = 0.0  # dry run
    long_prompts: int = 0  # requests above LONG_PROMPT_TOKENS


class LLMClient:
    def __init__(  # noqa: PLR0913 - each collaborator is a separate concern
        self,
        provider: Provider,
        prices: Prices,
        cache: ResponseCache,
        recorder: CallRecorder,
        *,
        stage: str,
        mode: Mode = "live",
        budget: float | None = None,
        concurrency: int = 1,
    ) -> None:
        self.provider = provider
        self.prices = prices
        self.cache = cache
        self.recorder = recorder
        self.stage = stage
        self.mode = mode
        self.budget = budget
        self.concurrency = concurrency
        self.summary = RunSummary()
        # Told how many requests are still in flight after a first Ctrl-C,
        # so a waiting user knows the run is finishing, not stuck.
        self.on_interrupt: Callable[[int], None] | None = None
        # Budget accounting shared with worker threads.
        self._lock = threading.Lock()
        self._spent = 0.0
        self._reserved = 0.0  # worst case of the calls in flight
        self._warned_missing_usage = False

    def key(self, content_hash: str, prompt_version: str) -> CacheKey:
        return CacheKey(content_hash, prompt_version, self.provider.model)

    def ask[T: BaseModel](self, request: Request, answer: type[T], key: CacheKey) -> T:
        """A validated answer, from the cache or from the provider.

        The key is completed with a hash of the request itself, so a changed
        instruction text, topic list, rendered turn, schema or provider option
        never reuses an old answer.
        """
        key = self.full_key(request, key)
        cached = self._cached(key, answer)
        if cached is not None:
            return cached
        if self.mode == "replay":
            raise CacheMiss(f"no cached answer for {key} (replay mode)")
        return self._finish(self._resolve(request, answer, key))

    def ask_all[T: BaseModel](
        self, jobs: Sequence[tuple[Request, CacheKey]], answer: type[T]
    ) -> Iterator[tuple[int, T | LLMError]]:
        """Answers to independent requests, up to `concurrency` in flight at once.

        Yields (job index, answer or that job's error) as each one finishes,
        on the caller's thread: the cache and call records are written there,
        so a caller can store results as they come. Jobs with the same key
        share one request.

        A paid request is never thrown away. A budget stop, a provider error
        (a rate limit still hit after the SDK's retries), a replay miss, an
        unexpected error or a Ctrl-C starts no new request; the requests in
        flight finish and are yielded, then that error is raised. If the
        caller stops reading (an interrupt while it stores a result), the
        requests in flight still finish into the cache, so a rerun gets them
        free. A second Ctrl-C while waiting abandons them.
        """
        batch = _Batch(self, jobs, answer)
        try:
            while True:
                try:
                    yield from batch.start()
                    if not batch.running:
                        break
                    finished, _ = wait(batch.running, return_when=FIRST_COMPLETED)
                    for future in sorted(finished, key=batch.order):
                        results, held = batch.take(future)
                        yield from results
                        if held:
                            batch.interrupt(KeyboardInterrupt())
                except KeyboardInterrupt as exc:
                    batch.interrupt(exc)  # raises the second one: abandon the rest
        except GeneratorExit:
            batch.settle()
            raise
        finally:
            batch.workers.close()
        if batch.stop is not None:
            raise batch.stop

    def _cached[T: BaseModel](self, key: CacheKey, answer: type[T]) -> T | None:
        cached = self.cache.get(key)
        if cached is None:
            return None
        self.summary.cache_hits += 1
        return answer.model_validate_json(cached)

    def _resolve[T: BaseModel](
        self, request: Request, answer: type[T], key: CacheKey
    ) -> _Resolution[T]:
        """Send the request (with retries) and validate; may run on a worker thread.

        Touches neither the cache nor the recorder: the calls it made are
        returned and accounted by _finish on the caller's thread.
        """
        resolution: _Resolution[T] = _Resolution(key)
        attempt_request = request
        error = ""
        enlarged = False
        try:
            for _ in range(MAX_ATTEMPTS):
                completion, cost = self._complete(attempt_request)
                if completion.refused:
                    # A distinct result, never retried as a validation failure.
                    resolution.calls.append((completion.usage, cost, "refused", ""))
                    raise RefusalError(f"{self.provider.model} declined the request for {key}")
                if completion.truncated:
                    # The same limit would cut the retry off again: retry the same
                    # request once with twice the limit, then give up on the item.
                    resolution.calls.append((completion.usage, cost, "truncated", ""))
                    if enlarged:
                        raise TruncatedError(
                            f"answer for {key} cut off at "
                            f"{attempt_request.max_output_tokens} tokens"
                        )
                    enlarged = True
                    attempt_request = replace(
                        attempt_request, max_output_tokens=attempt_request.max_output_tokens * 2
                    )
                    continue
                try:
                    parsed = answer.model_validate_json(completion.text, context=request.context)
                except ValidationError as exc:
                    error = _short(exc)
                    kind = exc.errors()[0]["type"] if exc.errors() else "invalid"
                    resolution.calls.append((completion.usage, cost, "invalid", kind))
                    attempt_request = replace(
                        attempt_request,
                        turns=(
                            *attempt_request.turns,
                            Turn("assistant", completion.text or "(empty)"),
                            Turn(
                                "user",
                                "That answer does not match the required JSON schema: "
                                f"{error}. Reply again with the corrected JSON only.",
                            ),
                        ),
                    )
                    continue
                resolution.calls.append((completion.usage, cost, "ok", ""))
                resolution.answer = parsed
                return resolution
            raise LLMError(f"no valid answer for {key} after {MAX_ATTEMPTS} attempts: {error}")
        except SarafanError as exc:  # LLM errors and a budget stop
            resolution.error = exc
            return resolution

    def _finish[T: BaseModel](self, resolution: _Resolution[T]) -> T:
        """Keep a valid paid answer even if writing the accounting log fails."""
        if resolution.answer is not None:
            self.cache.put(resolution.key, resolution.answer.model_dump_json())
        for usage, cost, outcome, kind in resolution.calls:
            self._account(resolution.key, usage, cost, outcome, kind)
            if outcome == "invalid":
                self.summary.invalid += 1
                self.summary.invalid_kinds[kind] += 1
        if resolution.answer is None:
            assert resolution.error is not None
            raise resolution.error
        return resolution.answer

    def _complete(self, request: Request) -> tuple[Completion, float]:
        """One provider call, started only if its worst case fits the budget.

        Spent plus the worst case of the calls in flight never exceeds the
        budget, so the budget holds however many requests run at once.
        """
        worst = self.worst_cost(request)
        with self._lock:
            if self.budget is not None and self._spent + self._reserved + worst > self.budget:
                raise BudgetExceeded(
                    f"budget of ${self.budget:.2f} reached: spent ${self._spent:.4f}, "
                    f"in flight up to ${self._reserved:.4f}, next request up to "
                    f"${worst:.4f}; finished answers are kept"
                )
            self._reserved += worst
        cost = 0.0
        try:
            completion = self.provider.complete(request)
            usage = completion.usage
            cost = worst if usage is None else usage.cost(self.prices)
        finally:
            with self._lock:
                self._reserved -= worst
                self._spent += cost
        return completion, cost

    def worst_cost(self, request: Request) -> float:
        """An upper bound on the cost of one call, without calling anything.

        Every UTF-8 byte counted as a token (a byte-level tokenizer never
        needs more, emoji included), all input priced at the dearer of the
        input and cache write prices, and the full output limit.
        """
        texts = [request.instructions, *(t.text for t in request.turns), json.dumps(request.schema)]
        tokens = sum(len(text.encode("utf-8")) for text in texts) + PROMPT_OVERHEAD_TOKENS
        input_price = max(self.prices.input, self.prices.cache_write)
        return (tokens * input_price + request.max_output_tokens * self.prices.output) / 1_000_000

    def full_key(self, request: Request, key: CacheKey) -> CacheKey:
        """The cache key of `request`: `key` plus a hash of the request itself."""
        turns = [[turn.role, turn.text] for turn in request.turns]
        payload = json.dumps(
            [request.instructions, turns, request.schema, self.provider.options()],
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return replace(key, request_hash=digest)

    def estimate(self, request: Request, key: CacheKey) -> float:
        """Dry run: estimated cost of one request without calling the model.

        Cached answers cost nothing. Otherwise all input is priced as uncached
        and the output at its token limit; caching and shorter answers only
        make the real cost lower.
        """
        return self.estimate_all([(request, key)])

    def estimate_all(self, jobs: Sequence[tuple[Request, CacheKey]]) -> float:
        """Dry run of many requests: `estimate` summed, tokens counted concurrently.

        Counting may call the provider (Anthropic's count endpoint), so it
        runs `concurrency` at a time; the cache is read on the caller's thread.
        """
        to_count = []
        for request, key in jobs:
            if self.cache.get(self.full_key(request, key)) is not None:
                self.summary.cache_hits += 1
            else:
                to_count.append((request, key))
        with ThreadPoolExecutor(self.concurrency, thread_name_prefix="llm-count") as pool:
            counts = list(pool.map(lambda job: self.provider.count_input_tokens(job[0]), to_count))
        total = 0.0
        for (request, key), tokens in zip(to_count, counts, strict=True):
            if tokens > LONG_PROMPT_TOKENS:
                self.summary.long_prompts += 1
                logger.warning(
                    "request for %s has %d input tokens, above the %d-token price tier",
                    key,
                    tokens,
                    LONG_PROMPT_TOKENS,
                )
            total += Usage(input=tokens, output=request.max_output_tokens).cost(self.prices)
        self.summary.estimated_cost += total
        return total

    def _account(
        self, key: CacheKey, reported_usage: Usage | None, cost: float, outcome: Outcome, kind: str
    ) -> None:
        cost_estimated = reported_usage is None
        if reported_usage is None:
            with self._lock:
                warn = not self._warned_missing_usage
                self._warned_missing_usage = True
            if warn:
                logger.warning(
                    "%s omitted token usage; using the worst-case cost estimate for such calls",
                    self.provider.model,
                )
            usage = Usage()
        else:
            usage = reported_usage
        prompt = usage.input + usage.cache_read + usage.cache_write
        if prompt > LONG_PROMPT_TOKENS:
            # Priced higher than configured: our prompts should never get here.
            self.summary.long_prompts += 1
            logger.warning(
                "request for %s used %d input tokens, above the %d-token price tier; "
                "its cost is under-counted",
                key,
                prompt,
                LONG_PROMPT_TOKENS,
            )
        self.summary.requests += 1
        self.summary.usage = self.summary.usage + usage
        self.summary.cost += cost
        self.recorder.record(
            CallRecord(
                stage=self.stage,
                key=key,
                usage=usage,
                cost=cost,
                outcome=outcome,
                created=dt.datetime.now(dt.UTC),
                error_kind=kind,
                cost_estimated=cost_estimated,
            )
        )


def _short(exc: ValidationError) -> str:
    """Validation errors without the echoed input, which can be long."""
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or 'answer'}: {err['msg']}" for err in exc.errors()
    )


class FileCache:
    """Answers kept in a JSON Lines file, for replay in CI.

    The committed cache of the synthetic chat is such a file. Lines are kept
    sorted by key, so regenerating it gives a stable diff.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[CacheKey, str] = {}
        self._used: set[CacheKey] = set()  # read or written since loading
        if path.exists():
            for line in path.read_text("utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    key = CacheKey(
                        row["content_hash"],
                        row["prompt_version"],
                        row["model"],
                        row["request_hash"],
                    )
                    self._entries[key] = row["response"]

    def get(self, key: CacheKey) -> str | None:
        found = self._entries.get(key)
        if found is not None:
            self._used.add(key)
        return found

    def put(self, key: CacheKey, response: str) -> None:
        self._entries[key] = response
        self._used.add(key)

    def save(self, *, only_used: bool = False) -> None:
        """Write the file; with `only_used`, just the answers read or added since loading."""
        entries = {k: v for k, v in self._entries.items() if not only_used or k in self._used}
        lines = [
            json.dumps(
                {
                    "content_hash": key.content_hash,
                    "prompt_version": key.prompt_version,
                    "model": key.model,
                    "request_hash": key.request_hash,
                    "response": response,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            for key, response in sorted(entries.items())
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(f"{line}\n" for line in lines), "utf-8")
