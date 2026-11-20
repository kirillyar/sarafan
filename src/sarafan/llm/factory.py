"""Build the LLM client for a stage from the chat's settings."""

from dataclasses import dataclass
from pathlib import Path

from sarafan.config import LLMSettings
from sarafan.llm.client import FileCache, LLMClient, Mode, ResponseCache
from sarafan.llm.providers import (
    AnthropicProvider,
    OpenAIProvider,
    Provider,
    ProviderError,
    estimate_input_tokens,
)
from sarafan.llm.types import Completion, Request
from sarafan.storage import Store


def make_provider(settings: LLMSettings) -> Provider:
    if settings.provider == "openai":
        return OpenAIProvider(settings.model, base_url=settings.base_url)
    return AnthropicProvider(settings.model, effort=settings.effort)


@dataclass(frozen=True)
class _OfflineProvider:
    settings: LLMSettings

    @property
    def model(self) -> str:
        return self.settings.model

    def options(self) -> dict[str, object]:
        if self.settings.provider == "openai":
            return {"provider": "openai", "base_url": self.settings.base_url}
        return {"provider": "anthropic", "effort": self.settings.effort}

    def complete(self, request: Request) -> Completion:
        raise ProviderError("offline mode cannot send a model request")

    def count_input_tokens(self, request: Request) -> int:
        return estimate_input_tokens(request)


def offline_provider(settings: LLMSettings) -> Provider:
    """Fingerprint requests and estimate tokens locally without a provider SDK client."""
    return _OfflineProvider(settings)


def make_client(  # noqa: PLR0913 - mirrors the stage's command-line options
    store: Store,
    settings: LLMSettings,
    *,
    stage: str,
    mode: Mode = "live",
    budget: float | None = None,
    replay_file: Path | None = None,
    provider: Provider | None = None,
) -> LLMClient:
    """A client that caches answers in the chat's database.

    With `replay_file` (replay mode in CI), answers come from that committed
    file instead, and nothing is sent to a provider.
    """
    cache: ResponseCache = FileCache(replay_file) if replay_file is not None else store.llm
    factory = offline_provider if mode == "replay" else make_provider
    return LLMClient(
        provider or factory(settings),
        settings.prices,
        cache,
        store.llm,
        stage=stage,
        mode=mode,
        budget=budget,
        concurrency=settings.concurrency,
    )
