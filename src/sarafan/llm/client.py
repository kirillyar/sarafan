"""The one entry point for model calls: cache, validation, cost and budget.

Every answer is validated against a pydantic model on our side; an invalid
answer is retried up to twice with the validation error in the prompt.
Validated answers are cached by (content hash, prompt version, model), so a
repeated run costs nothing and an interrupted run keeps finished work.
"""

import datetime as dt
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

from sarafan.errors import SarafanError
from sarafan.llm.providers import Provider
from sarafan.llm.types import LLMError, Prices, RefusalError, Request, Turn, Usage

MAX_ATTEMPTS = 3  # the first answer plus two retries with the validation error

Mode = Literal["live", "replay"]
Outcome = Literal["ok", "invalid", "truncated", "refused"]


@dataclass(frozen=True, order=True)
class CacheKey:
    content_hash: str  # e.g. an episode's content hash
    prompt_version: str
    model: str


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


class CacheMiss(SarafanError):
    """Replay mode found no cached answer."""


@dataclass
class RunSummary:
    requests: int = 0  # requests sent to the provider, retries included
    cache_hits: int = 0
    invalid: int = 0  # answers that failed validation
    usage: Usage = field(default_factory=Usage)
    cost: float = 0.0
    estimated_cost: float = 0.0  # dry run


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
    ) -> None:
        self.provider = provider
        self.prices = prices
        self.cache = cache
        self.recorder = recorder
        self.stage = stage
        self.mode = mode
        self.budget = budget
        self.summary = RunSummary()

    def key(self, content_hash: str, prompt_version: str) -> CacheKey:
        return CacheKey(content_hash, prompt_version, self.provider.model)

    def ask[T: BaseModel](self, request: Request, answer: type[T], key: CacheKey) -> T:
        """A validated answer, from the cache or from the provider."""
        cached = self.cache.get(key)
        if cached is not None:
            self.summary.cache_hits += 1
            return answer.model_validate_json(cached)
        if self.mode == "replay":
            raise CacheMiss(f"no cached answer for {key} (replay mode)")
        attempt_request = request
        error = ""
        for _ in range(MAX_ATTEMPTS):
            if self.budget is not None and self.summary.cost >= self.budget:
                raise BudgetExceeded(
                    f"budget of ${self.budget:.2f} spent (${self.summary.cost:.4f}); "
                    "finished answers are kept"
                )
            completion = self.provider.complete(attempt_request)
            if completion.refused:
                # A distinct result, never retried as a validation failure.
                self._account(key, completion.usage, "refused")
                raise RefusalError(f"{self.provider.model} declined the request for {key}")
            try:
                parsed = answer.model_validate_json(completion.text)
            except ValidationError as exc:
                error = _short(exc)
                self._account(
                    key, completion.usage, "truncated" if completion.truncated else "invalid"
                )
                self.summary.invalid += 1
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
            self._account(key, completion.usage, "ok")
            self.cache.put(key, parsed.model_dump_json())
            return parsed
        raise LLMError(f"no valid answer for {key} after {MAX_ATTEMPTS} attempts: {error}")

    def estimate(self, request: Request, key: CacheKey) -> float:
        """Dry run: upper-bound cost of one request without calling the model.

        Cached answers cost nothing. Otherwise all input is priced as uncached
        and the output at its token limit; caching and shorter answers only
        make the real cost lower.
        """
        if self.cache.get(key) is not None:
            self.summary.cache_hits += 1
            return 0.0
        tokens = self.provider.count_input_tokens(request)
        cost = Usage(input=tokens, output=request.max_output_tokens).cost(self.prices)
        self.summary.estimated_cost += cost
        return cost

    def _account(self, key: CacheKey, usage: Usage, outcome: Outcome) -> None:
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
                    key = CacheKey(row["content_hash"], row["prompt_version"], row["model"])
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
                    "response": response,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            for key, response in sorted(self._entries.items())
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(f"{line}\n" for line in lines), "utf-8")
