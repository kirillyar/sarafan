"""The workspace's cached LLM answers and recorded model calls."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sarafan.llm.types import CacheKey, CallRecord, Usage

if TYPE_CHECKING:
    from sarafan.storage import Store


@dataclass(frozen=True)
class LLMTotals:
    stage: str
    model: str
    requests: int
    failed: int  # answers that failed validation, were cut off or were refused
    usage: Usage
    cost: float
    estimated_requests: int


class LLMState:
    def __init__(self, store: Store) -> None:
        self._store = store

    def get(self, key: CacheKey) -> str | None:
        row = self._store.conn.execute(
            "SELECT response FROM llm_cache WHERE chat_id = ? AND content_hash = ?"
            " AND prompt_version = ? AND model = ? AND request_hash = ?",
            (
                self._store.chat_id,
                key.content_hash,
                key.prompt_version,
                key.model,
                key.request_hash,
            ),
        ).fetchone()
        return None if row is None else str(row[0])

    def put(self, key: CacheKey, response: str) -> None:
        with self._store.transaction():
            self._store.conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?, ?)",
                (
                    self._store.chat_id,
                    key.content_hash,
                    key.prompt_version,
                    key.model,
                    key.request_hash,
                    response,
                ),
            )

    def record(self, call: CallRecord) -> None:
        with self._store.transaction():
            self._store.conn.execute(
                "INSERT INTO llm_calls (chat_id, created, stage, content_hash, prompt_version,"
                " model, request_hash, input_tokens, output_tokens, cache_read_tokens,"
                " cache_write_tokens, cost, outcome, error_kind, cost_estimated)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self._store.chat_id,
                    int(call.created.timestamp()),
                    call.stage,
                    call.key.content_hash,
                    call.key.prompt_version,
                    call.key.model,
                    call.key.request_hash,
                    call.usage.input,
                    call.usage.output,
                    call.usage.cache_read,
                    call.usage.cache_write,
                    call.cost,
                    call.outcome,
                    call.error_kind,
                    call.cost_estimated,
                ),
            )

    def llm_totals(self) -> list[LLMTotals]:
        """Requests, tokens and cost per stage and model."""
        rows = self._store.conn.execute(
            "SELECT stage, model, count(*), sum(outcome != 'ok'), sum(input_tokens),"
            " sum(output_tokens), sum(cache_read_tokens), sum(cache_write_tokens), sum(cost),"
            " sum(cost_estimated)"
            " FROM llm_calls WHERE chat_id = ? GROUP BY stage, model ORDER BY stage, model",
            (self._store.chat_id,),
        )
        return [
            LLMTotals(
                stage=r[0],
                model=r[1],
                requests=r[2],
                failed=r[3],
                usage=Usage(r[4], r[5], r[6], r[7]),
                cost=r[8],
                estimated_requests=r[9],
            )
            for r in rows
        ]

    def invalid_kinds(self) -> dict[str, dict[str, int]]:
        """Invalid answers per stage and error kind."""
        rows = self._store.conn.execute(
            "SELECT stage, error_kind, count(*) FROM llm_calls"
            " WHERE chat_id = ? AND outcome = 'invalid'"
            " GROUP BY stage, error_kind ORDER BY stage, count(*) DESC, error_kind",
            (self._store.chat_id,),
        )
        kinds: dict[str, dict[str, int]] = {}
        for stage, kind, count in rows:
            kinds.setdefault(stage, {})[kind or "unknown"] = count
        return kinds

    def cached_answers(self) -> int:
        (count,) = self._store.conn.execute(
            "SELECT count(*) FROM llm_cache WHERE chat_id = ?", (self._store.chat_id,)
        ).fetchone()
        return int(count)
