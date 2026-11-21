"""A live check of the LLM settings: one tiny structured request, sent twice.

Not part of CI: it calls the real provider with the key from the
environment and costs a fraction of a cent. The second call shows whether
prompt caching works (cache read tokens above zero).
"""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, ValidationError

from sarafan.config import LLMSettings
from sarafan.llm.factory import make_provider
from sarafan.llm.types import Completion, Request, Turn

# Instructions long enough to pass the minimum cacheable prefix of current
# models (512 tokens on Claude Haiku 5.5; shorter prefixes are silently not
# cached), so the second call can read them from the cache.
_FILLER = (
    "This text only exists to make the shared prefix long enough for prompt "
    "caching. It carries no instructions of its own and can be ignored. "
)
INSTRUCTIONS = (
    "You check that a structured-output request works. Reply with JSON that "
    'has "ok" set to true and "word" set to the word the user gives.\n\n' + _FILLER * 40
)


class CheckAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    word: str


@dataclass(frozen=True)
class CheckCall:
    completion: Completion
    cost: float | None
    valid: bool


def run_check(settings: LLMSettings, calls: int = 2) -> list[CheckCall]:
    provider = make_provider(settings)
    request = Request(
        instructions=INSTRUCTIONS,
        turns=(Turn("user", "The word is: sarafan"),),
        schema=CheckAnswer.model_json_schema(),
        schema_name="check_answer",
        max_output_tokens=1024,
    )
    results = []
    for _ in range(calls):
        completion = provider.complete(request)
        try:
            answer = CheckAnswer.model_validate_json(completion.text)
            valid = not completion.refused and answer.ok and answer.word == "sarafan"
        except ValidationError:
            valid = False
        usage = completion.usage
        cost = None if usage is None else usage.cost(settings.prices)
        results.append(CheckCall(completion, cost, valid))
    return results
