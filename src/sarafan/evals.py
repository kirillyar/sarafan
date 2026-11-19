"""The public eval: the card pipeline on the synthetic chat, scored by its ground truth.

The chat is generated with a fixed seed, so a run is reproducible. Model
answers come from a committed cache file (replay), so CI needs no key and
fails on a cache miss; `live` asks the model for what the cache lacks and
records the answers. Results are stored per card prompt version in a
committed JSON file, which is also the bar a replay run must not fall below.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from sarafan.cards import PROMPT_VERSION, CardsRun, extract_cards, merged_cards, request_hash
from sarafan.config import ChatConfig, TopicSpec, load_config, write_config
from sarafan.errors import SarafanError
from sarafan.llm.client import FileCache, LLMClient, Progress, RunSummary
from sarafan.llm.factory import make_provider
from sarafan.llm.providers import Provider
from sarafan.prefilter import run_prefilter
from sarafan.synth import GroundTruth, write
from sarafan.synth.evaluate import HIGHER_IS_BETTER, CardQuality, card_quality
from sarafan.synth.generator import load_templates
from sarafan.units import load_units
from sarafan.windows import WindowParams, run_windows
from sarafan.workspace import config_path_for, init_workspace, open_workspace

EVAL_SEED = 42
# Smaller than the default windows, so the synthetic chat has enough of them
# for per-window numbers.
EVAL_WINDOW_SIZE = 24
EVAL_WINDOW_STEP = 16
EVAL_DESCRIPTION = "Owners of one car model sharing advice on running and repairing it."
CACHE_FILE = "public_cache.jsonl"
RESULTS_FILE = "public_results.json"
# Replay is deterministic; this only absorbs float noise.
TOLERANCE = 1e-9


@dataclass(frozen=True)
class EvalRun:
    quality: CardQuality
    model: str
    cards: CardsRun
    summary: RunSummary


def eval_config(config: ChatConfig) -> ChatConfig:
    """The chat's default config with the generator's topics and eval windows."""
    templates = load_templates()
    topics = [TopicSpec(title=t) for key, t in templates.forum_topics.items() if key != "offtopic"]
    return config.model_copy(
        update={
            "topics": topics,
            "description": EVAL_DESCRIPTION,
            "window_size": EVAL_WINDOW_SIZE,
            "window_step": EVAL_WINDOW_STEP,
            "unit": "windows",
        }
    )


def run_public_eval(  # noqa: PLR0913 - the options of one eval run
    workdir: Path,
    cache_file: Path,
    *,
    live: bool = False,
    budget: float | None = None,
    provider: Provider | None = None,
    progress: Progress | None = None,
) -> EvalRun:
    """Build the synthetic chat in `workdir` (empty), extract cards, score them.

    With `live`, answers missing from `cache_file` are asked for and the file
    is rewritten with exactly the answers this run used, also when the run
    stops early, so paid answers are kept.
    """
    export, truth_path = write(EVAL_SEED, workdir)
    init_workspace(export)
    config_path = config_path_for(export)
    write_config(config_path, eval_config(load_config(config_path)))
    workspace = open_workspace(export)
    config = workspace.config
    truth = GroundTruth.model_validate_json(truth_path.read_text("utf-8"))
    run_prefilter(workspace)
    cache = FileCache(cache_file)
    with workspace.open_store() as store:
        run_windows(store, WindowParams.from_config(config))
        client = LLMClient(
            provider or make_provider(config.llm),
            config.llm.prices,
            cache,
            store,
            stage="cards",
            mode="live" if live else "replay",
            budget=budget,
            concurrency=config.llm.concurrency,
        )
        try:
            cards = extract_cards(store, client, config, progress=progress)
        finally:
            if live:
                cache.save(only_used=True)
        if cards.stopped:
            raise SarafanError(f"the eval stopped early: {cards.stopped}")
        units = load_units(store, config.unit)
        candidates = store.load_candidates(config.unit, PROMPT_VERSION)
        merged = merged_cards(store, config.unit, request_hash(client, config))
        messages = {m.message_id: m for m in store.load_messages()}
    templates = load_templates()
    quality = card_quality(
        truth,
        units,
        candidates,
        merged,
        messages=messages,
        topic_titles=dict(templates.forum_topics),
    )
    return EvalRun(quality, client.provider.model, cards, client.summary)


# Results per prompt version


def load_results(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text("utf-8"))
    if not isinstance(data, dict):
        raise SarafanError(f"{path} is not a results file")
    return data


def result_record(run: EvalRun) -> dict[str, object]:
    quality = run.quality
    return {
        "model": run.model,
        "metrics": quality.metrics(),
        "found_by_case": {case: list(pair) for case, pair in quality.found_by_case.items()},
        "noise_by_role": quality.noise_by_role,
        "wrong_language": quality.wrong_language,
        "counts": {
            "facts": quality.facts,
            "found": quality.found,
            "cards": quality.cards,
            "units": quality.units,
            "units_without_facts": quality.units_without_facts,
            "candidates": quality.candidates,
        },
    }


def save_results(path: Path, version: int, record: dict[str, object]) -> None:
    results = load_results(path)
    results[str(version)] = record
    ordered = dict(sorted(results.items(), key=lambda item: int(item[0])))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", "utf-8")


def metrics_of(results: dict[str, dict[str, object]], version: int) -> dict[str, float]:
    record = results.get(str(version))
    if record is None:
        raise SarafanError(f"no recorded eval results for prompt version {version}")
    metrics = record["metrics"]
    if not isinstance(metrics, dict):
        raise SarafanError(f"eval results of prompt version {version} have no metrics")
    return {str(k): float(v) for k, v in metrics.items()}


def regressions(
    recorded: dict[str, float], current: dict[str, float]
) -> list[tuple[str, float, float]]:
    """Metrics worse than recorded: (name, recorded, current)."""
    worse = []
    for name, now in current.items():
        before = recorded.get(name)
        if before is None:
            continue
        drop = before - now if name in HIGHER_IS_BETTER else now - before
        if drop > TOLERANCE:
            worse.append((name, before, now))
    return worse


# Counts a share is taken of: when one drops to zero, the shares over it read
# as perfect, so the check fails on the count itself.
GUARDED_COUNTS = ("cards", "found", "units_without_facts")


def vanished(record: dict[str, object], quality: CardQuality) -> list[str]:
    """Guarded counts that were above zero in `record` and are zero now."""
    counts = record.get("counts")
    if not isinstance(counts, dict):
        return []
    now = {
        "cards": quality.cards,
        "found": quality.found,
        "units_without_facts": quality.units_without_facts,
    }
    return [name for name in GUARDED_COUNTS if counts.get(name) and not now[name]]


def better_direction(name: str) -> str:
    return "higher" if name in HIGHER_IS_BETTER else "lower"
