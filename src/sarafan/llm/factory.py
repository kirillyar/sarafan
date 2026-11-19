"""Build the LLM client for a stage from the chat's settings."""

from pathlib import Path

import anthropic
import openai

from sarafan.config import LLMSettings
from sarafan.llm.client import FileCache, LLMClient, Mode, ResponseCache
from sarafan.llm.providers import AnthropicProvider, OpenAIProvider, Provider
from sarafan.storage import Store


def make_provider(settings: LLMSettings) -> Provider:
    if settings.provider == "openai":
        return OpenAIProvider(settings.model, base_url=settings.base_url)
    return AnthropicProvider(settings.model, effort=settings.effort)


# Never sent: an offline provider must not be able to spend anything.
_OFFLINE_KEY = "sarafan-offline-no-key"


def offline_provider(settings: LLMSettings) -> Provider:
    """The configured model and options without a usable key.

    For stages that only need cache keys (which results are current), so
    they run without a provider key in the environment.
    """
    if settings.provider == "openai":
        client = openai.OpenAI(api_key=_OFFLINE_KEY, base_url=settings.base_url, max_retries=0)
        return OpenAIProvider(settings.model, base_url=settings.base_url, client=client)
    return AnthropicProvider(
        settings.model,
        effort=settings.effort,
        client=anthropic.Anthropic(api_key=_OFFLINE_KEY, max_retries=0),
    )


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
    cache: ResponseCache = FileCache(replay_file) if replay_file is not None else store
    return LLMClient(
        provider or make_provider(settings),
        settings.prices,
        cache,
        store,
        stage=stage,
        mode=mode,
        budget=budget,
        concurrency=settings.concurrency,
    )
