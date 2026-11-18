"""The one entry point for model calls: cache, validation, cost and budget.

Every answer is validated against a pydantic model on our side; an invalid
answer is retried up to twice with the validation error in the prompt.
Validated answers are cached by (content hash, prompt version, model), so a
repeated run costs nothing and an interrupted run keeps finished work.
"""

import datetime as dt
import hashlib
import json
import logging
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

from sarafan.errors import SarafanError
from sarafan.llm.providers import Provider, ProviderError
from sarafan.llm.types import Completion, LLMError, Prices, RefusalError, Request, Turn, Usage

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
Outcome = Literal["ok", "invalid", "truncated", "refused"]


@dataclass(frozen=True, order=True)
class CacheKey:
    content_hash: str  # e.g. an episode's content hash
    prompt_version: str
    model: str
    # Hash of instructions, schema and provider options; filled in by ask().
    request_hash: str = ""


class ResponseCache(Protocol):
    def get(self, key: CacheKey) -> str | None: ...

    def put(self, key: CacheKey, response: str) -> None: ...


@dataclass(frozen=True)
class CallRecord:
    """One request sent to a provider, for cost accounting."""

    stage: str
    key: CacheKey
    usage: Usage
    cost: float
    outcome: Outcome
    created: dt.datetime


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
    calls: list[tuple[Usage, Outcome]] = field(default_factory=list)
    answer: T | None = None
    error: SarafanError | None = None


@dataclass
class RunSummary:
    requests: int = 0  # requests sent to the provider, retries included
    cache_hits: int = 0
    invalid: int = 0  # answers that failed validation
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
        # Budget accounting shared with worker threads.
        self._lock = threading.Lock()
        self._spent = 0.0
        self._reserved = 0.0  # worst case of the calls in flight

    def key(self, content_hash: str, prompt_version: str) -> CacheKey:
        return CacheKey(content_hash, prompt_version, self.provider.model)

    def ask[T: BaseModel](self, request: Request, answer: type[T], key: CacheKey) -> T:
        """A validated answer, from the cache or from the provider.

        The key is completed with a hash of the request itself, so a changed
        instruction text, topic list, schema or provider option never reuses
        an old answer.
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
        so a caller can store results as they come. A budget stop, a provider
        error (a rate limit still hit after the SDK's retries) or a replay
        miss starts no new request; the requests in flight finish and are
        yielded, then that error is raised.
        """
        pending = deque(enumerate(jobs))
        running: dict[Future[_Resolution[T]], int] = {}
        stop: SarafanError | None = None
        pool = ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="llm")
        try:
            while pending or running:
                while pending and stop is None and len(running) < self.concurrency:
                    index, (request, short_key) = pending.popleft()
                    key = self.full_key(request, short_key)
                    cached = self._cached(key, answer)
                    if cached is not None:
                        yield index, cached
                    elif self.mode == "replay":
                        stop = CacheMiss(f"no cached answer for {key} (replay mode)")
                    else:
                        running[pool.submit(self._resolve, request, answer, key)] = index
                if not running:
                    break
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in sorted(finished, key=lambda f: running[f]):
                    index = running.pop(future)
                    try:
                        result: T | LLMError = self._finish(future.result())
                    except (BudgetExceeded, ProviderError) as exc:
                        stop = stop or exc
                        continue
                    except LLMError as exc:
                        result = exc
                    yield index, result
        finally:
            # Normally nothing is left running. On an interrupt, requests in
            # flight are abandoned unstored; finished ones are already kept.
            pool.shutdown(wait=False, cancel_futures=True)
        if stop is not None:
            raise stop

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
                completion = self._complete(attempt_request)
                if completion.refused:
                    # A distinct result, never retried as a validation failure.
                    resolution.calls.append((completion.usage, "refused"))
                    raise RefusalError(f"{self.provider.model} declined the request for {key}")
                if completion.truncated:
                    # The same limit would cut the retry off again: retry the same
                    # request once with twice the limit, then give up on the item.
                    resolution.calls.append((completion.usage, "truncated"))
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
                    parsed = answer.model_validate_json(completion.text)
                except ValidationError as exc:
                    error = _short(exc)
                    resolution.calls.append((completion.usage, "invalid"))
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
                resolution.calls.append((completion.usage, "ok"))
                resolution.answer = parsed
                return resolution
            raise LLMError(f"no valid answer for {key} after {MAX_ATTEMPTS} attempts: {error}")
        except SarafanError as exc:  # LLM errors and a budget stop
            resolution.error = exc
            return resolution

    def _finish[T: BaseModel](self, resolution: _Resolution[T]) -> T:
        """Account the calls of a resolved request, cache its answer or raise its error."""
        for usage, outcome in resolution.calls:
            self._account(resolution.key, usage, outcome)
            if outcome == "invalid":
                self.summary.invalid += 1
        if resolution.answer is None:
            assert resolution.error is not None
            raise resolution.error
        self.cache.put(resolution.key, resolution.answer.model_dump_json())
        return resolution.answer

    def _complete(self, request: Request) -> Completion:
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
        try:
            completion = self.provider.complete(request)
        finally:
            with self._lock:
                self._reserved -= worst
        with self._lock:
            self._spent += completion.usage.cost(self.prices)
        return completion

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
        payload = json.dumps(
            [request.instructions, request.schema, self.provider.options()],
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

    def _account(self, key: CacheKey, usage: Usage, outcome: Outcome) -> None:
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
        cost = usage.cost(self.prices)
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
        return self._entries.get(key)

    def put(self, key: CacheKey, response: str) -> None:
        self._entries[key] = response

    def save(self) -> None:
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
            for key, response in sorted(self._entries.items())
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(f"{line}\n" for line in lines), "utf-8")
