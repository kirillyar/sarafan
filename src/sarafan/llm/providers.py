"""Provider adapters: one interface, two official SDKs.

API keys come only from the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY);
the SDKs read them. Network errors, rate limits and server errors are
retried by the SDKs with exponential backoff (`max_retries`).
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal, Protocol

import anthropic
import openai
from anthropic.types import MessageParam, OutputConfigParam, TextBlockParam
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONSchema

from sarafan.llm.types import Completion, LLMError, Request, Usage

MAX_RETRIES = 6  # SDK retries with backoff for 408/409/429/5xx and network errors

# Rough characters per token for a local estimate where the provider has no
# counting endpoint (Cyrillic text runs at about 2-3 characters per token).
CHARS_PER_TOKEN = 2.5

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ProviderError(LLMError):
    """The provider could not be reached or rejected the request."""


@contextmanager
def _sdk_errors(name: str, key_variable: str) -> Iterator[None]:
    """Turn SDK exceptions into user errors with a hint what to do."""
    try:
        yield
    except (anthropic.AuthenticationError, openai.AuthenticationError) as exc:
        raise ProviderError(f"{name} rejected the key: check {key_variable}") from exc
    except (anthropic.PermissionDeniedError, openai.PermissionDeniedError) as exc:
        raise ProviderError(f"{name} denied access: {exc.message}") from exc
    except (anthropic.RateLimitError, openai.RateLimitError) as exc:
        raise ProviderError(
            f"{name} rate limit still hit after {MAX_RETRIES} retries; try again later"
        ) from exc
    except (anthropic.APIConnectionError, openai.APIConnectionError) as exc:
        # Timeouts are connection errors too; the SDK has already retried.
        raise ProviderError(f"cannot reach {name} after {MAX_RETRIES} retries: {exc}") from exc
    except (anthropic.APIStatusError, openai.APIStatusError) as exc:
        raise ProviderError(f"{name} error {exc.status_code}: {exc.message}") from exc
    except (anthropic.AnthropicError, openai.OpenAIError) as exc:
        # Includes missing credentials, detected before any request is sent.
        raise ProviderError(f"{name}: {exc} (is {key_variable} set?)") from exc


class Provider(Protocol):
    @property
    def model(self) -> str: ...

    def options(self) -> dict[str, object]:
        """Settings besides the model that shape the answer (part of the cache key)."""
        ...

    def complete(self, request: Request) -> Completion: ...

    def count_input_tokens(self, request: Request) -> int:
        """Input tokens of the request, without generating anything."""
        ...


class AnthropicProvider:
    """Claude through the official `anthropic` SDK."""

    def __init__(
        self, model: str, effort: Effort | None = None, client: anthropic.Anthropic | None = None
    ) -> None:
        self.model = model
        self.effort = effort
        self._client = client or anthropic.Anthropic(max_retries=MAX_RETRIES)

    def options(self) -> dict[str, object]:
        return {"provider": "anthropic", "effort": self.effort}

    def _output_config(self, request: Request) -> OutputConfigParam:
        output_config: OutputConfigParam = {
            "format": {"type": "json_schema", "schema": request.schema}
        }
        if self.effort:
            output_config["effort"] = self.effort
        return output_config

    @staticmethod
    def _system(request: Request) -> list[TextBlockParam]:
        # The shared instructions are the cached prefix of every request.
        return [
            {"type": "text", "text": request.instructions, "cache_control": {"type": "ephemeral"}}
        ]

    @staticmethod
    def _messages(request: Request) -> list[MessageParam]:
        messages: list[MessageParam] = []
        for turn in request.turns:
            if turn.role == "assistant":
                messages.append({"role": "assistant", "content": turn.text})
            else:
                messages.append({"role": "user", "content": turn.text})
        return messages

    def complete(self, request: Request) -> Completion:
        with _sdk_errors("Anthropic", "ANTHROPIC_API_KEY"):
            response = self._client.messages.create(
                model=self.model,
                max_tokens=request.max_output_tokens,
                system=self._system(request),
                messages=self._messages(request),
                output_config=self._output_config(request),
            )
        usage = Usage(
            input=response.usage.input_tokens,
            output=response.usage.output_tokens,
            cache_read=response.usage.cache_read_input_tokens or 0,
            cache_write=response.usage.cache_creation_input_tokens or 0,
        )
        # Checked before the content is read: a refusal is billed but has no answer.
        if response.stop_reason == "refusal":
            return Completion(text="", usage=usage, refused=True)
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(text=text, usage=usage, truncated=response.stop_reason == "max_tokens")

    def count_input_tokens(self, request: Request) -> int:
        # With output_config, the tokens the schema adds to the prompt count too.
        with _sdk_errors("Anthropic", "ANTHROPIC_API_KEY"):
            result = self._client.messages.count_tokens(
                model=self.model,
                system=self._system(request),
                messages=self._messages(request),
                output_config=self._output_config(request),
            )
        return int(result.input_tokens)


class OpenAIProvider:
    """OpenAI or any OpenAI-compatible endpoint through the official `openai` SDK."""

    def __init__(
        self, model: str, base_url: str | None = None, client: openai.OpenAI | None = None
    ) -> None:
        self.model = model
        self.base_url = base_url
        with _sdk_errors("OpenAI", "OPENAI_API_KEY"):
            self._client = client or openai.OpenAI(base_url=base_url, max_retries=MAX_RETRIES)

    def options(self) -> dict[str, object]:
        return {"provider": "openai", "base_url": self.base_url}

    def complete(self, request: Request) -> Completion:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": request.instructions}
        ]
        for turn in request.turns:
            if turn.role == "assistant":
                messages.append({"role": "assistant", "content": turn.text})
            else:
                messages.append({"role": "user", "content": turn.text})
        # Not strict: compatible endpoints differ in schema support, and the
        # answer is validated on our side anyway. Prompt caching is automatic.
        response_format: ResponseFormatJSONSchema = {
            "type": "json_schema",
            "json_schema": {"name": request.schema_name, "schema": request.schema},
        }
        with _sdk_errors("OpenAI", "OPENAI_API_KEY"):
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=request.max_output_tokens,
                response_format=response_format,
            )
        usage = response.usage
        tokens = None
        if usage is not None:
            details = usage.prompt_tokens_details
            cached = (details.cached_tokens or 0) if details is not None else 0
            tokens = Usage(
                input=usage.prompt_tokens - cached,
                output=usage.completion_tokens,
                cache_read=cached,
            )
        choice = response.choices[0]
        if choice.message.refusal:
            return Completion(text="", usage=tokens, refused=True)
        return Completion(
            text=choice.message.content or "",
            usage=tokens,
            truncated=choice.finish_reason == "length",
        )

    def count_input_tokens(self, request: Request) -> int:
        # No counting endpoint on compatible servers: a local estimate, with
        # the schema text included since structured output adds it.
        return estimate_input_tokens(request)


def estimate_input_tokens(request: Request) -> int:
    chars = len(request.instructions) + sum(len(t.text) for t in request.turns)
    return round((chars + len(json.dumps(request.schema))) / CHARS_PER_TOKEN)
