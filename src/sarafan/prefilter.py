"""First pipeline stage: store new messages and drop the ones without content.

Short messages are never dropped: a reply like "yes, they fit" can be the
most valuable part of a discussion, and value is judged per window later.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from sarafan.errors import SarafanError
from sarafan.models import StoredMessage, TopicStatus
from sarafan.parse import IngestResult, RawMessage, has_text_structure, ingest
from sarafan.stages import prefilter_input
from sarafan.storage import Store
from sarafan.workspace import Workspace

# Drop reasons. Service messages and unknown element types are recorded by
# ingest as skipped with the reasons "service" and "unsupported".
STICKER = "sticker"
GIF = "gif"
BOT = "bot"
LISTED_BOT = "listed_bot"
MEDIA_WITHOUT_TEXT = "media_without_text"
EMPTY = "empty"
UNSUPPORTED = "unsupported"  # message structure not understood

# Media dropped whatever the caption says.
_DROPPED_MEDIA = {"sticker": STICKER, "gif": GIF}

# Polls are kept: the question and answers are text.
_TEXTLESS_MEDIA_KINDS = frozenset(
    {"photo", "video", "voice", "video message", "audio", "file", "contact", "location", "media"}
)

# Display name endings that make a sender a bot candidate in stats; compared
# after casefold(). The second one is the Russian word for "bot".
BOT_NAME_ENDINGS = ("bot", "\u0431\u043e\u0442")

# "Single participant, a few words, no reply": counted, never dropped.
FEW_WORDS = 3


def classify(raw: RawMessage, message: StoredMessage) -> str | None:
    """Drop reason for one new message, or None to keep it."""
    if not has_text_structure(raw):
        return UNSUPPORTED
    if "via_bot" in raw or "inline_bot_buttons" in raw:
        return BOT
    if message.media in _DROPPED_MEDIA:
        return _DROPPED_MEDIA[message.media]
    if message.media in _TEXTLESS_MEDIA_KINDS and message.text == f"[{message.media}]":
        return MEDIA_WITHOUT_TEXT
    if not message.text:
        return EMPTY
    return None


def run_prefilter(workspace: Workspace) -> IngestResult:
    """Add new messages of the export and apply the `bots` list from the config.

    The bots list is applied to all stored messages on every run, so adding or
    removing an id in sarafan.toml takes effect without re-reading the export.
    """
    inputs = prefilter_input(workspace)
    result = ingest(workspace, classify)
    if inputs != prefilter_input(workspace):
        raise SarafanError("export changed while reading it; run `sarafan prefilter` again")
    with workspace.open_store() as store, store.transaction():
        store.mark_listed_senders(workspace.config.bots, LISTED_BOT)
        store.save_stage_input("prefilter", inputs)
    return result


@dataclass(frozen=True)
class PrefilterStats:
    total: int
    kept: int
    dropped: dict[str, int]
    few_words_unanswered: int
    bot_candidates: list[tuple[str, str, int]]


def prefilter_stats(store: Store, bots: Iterable[str] = ()) -> PrefilterStats:
    """Stage counts, plus senders named like bots that `bots` does not list."""
    counts = store.count_by_reason()
    kept = counts.pop(None, 0)
    dropped = {reason: n for reason, n in sorted(counts.items()) if reason is not None}
    few_words = sum(1 for _, text in store.iter_unanswered_kept() if len(text.split()) <= FEW_WORDS)
    return PrefilterStats(
        total=kept + sum(dropped.values()),
        kept=kept,
        dropped=dropped,
        few_words_unanswered=few_words,
        bot_candidates=bot_candidates(store, bots),
    )


def bot_candidates(store: Store, bots: Iterable[str]) -> list[tuple[str, str, int]]:
    """Senders not in `bots` whose display name ends like a bot's name.

    Nothing is dropped by name; the list only tells the owner which ids to add.
    """
    listed = set(bots)
    return [
        (from_id, name, count)
        for from_id, name, count in store.named_senders()
        if from_id not in listed and name.rstrip().casefold().endswith(BOT_NAME_ENDINGS)
    ]


@dataclass(frozen=True)
class TopicCount:
    """Messages of one forum topic, or of "no topic" / "unknown" (title None)."""

    status: TopicStatus
    topic_id: int | None
    title: str | None
    messages: int
    kept: int


def topic_stats(store: Store) -> list[TopicCount]:
    """Message counts per topic. Titles are for local output only."""
    titles = {t.topic_id: t.title for t in store.load_topics()}
    return [
        TopicCount(status, topic_id, titles.get(topic_id) if topic_id else None, total, kept)
        for status, topic_id, total, kept in store.count_by_topic()
    ]
