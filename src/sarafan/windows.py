"""Overlapping windows of consecutive messages, the unit the card model reads.

Episodes guess conversation boundaries with rules, which works poorly on a
busy chat. Windows make no guess: each stream (a forum topic, or all
messages without a known topic) is cut into overlapping runs of consecutive
kept messages, and the model sorts out who answers whom. A reply whose
target lies outside its window gets the target attached as context.

Windows sit at fixed positions from the start of their stream, so a newer
export changes only the last window of a stream and adds new ones. Every run
recomputes all windows from the stored messages and writes only the ones
that changed, like episode assembly.
"""

import hashlib
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self

from sarafan.config import (
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STEP,
    DEFAULT_WINDOW_TOKENS,
    ChatConfig,
)
from sarafan.models import StoredMessage, Window
from sarafan.storage import Store

MAX_CONTEXT = 20
CONTEXT_STEPS = 2
CHARS_PER_TOKEN = 2.5  # local estimate, the same as the OpenAI adapter's
MAIN_STREAM = "main"  # messages without a topic or with an unknown one


@dataclass(frozen=True)
class WindowParams:
    size: int = DEFAULT_WINDOW_SIZE
    step: int = DEFAULT_WINDOW_STEP  # overlap = size - step
    max_tokens: int = DEFAULT_WINDOW_TOKENS

    @classmethod
    def from_config(cls, config: ChatConfig) -> Self:
        return cls(config.window_size, config.window_step, config.window_max_tokens)


def stream_of(message: StoredMessage) -> str:
    if message.topic_status == "topic":
        return f"topic:{message.topic_id}"
    return MAIN_STREAM


def estimate_tokens(text: str) -> int:
    return round(len(text) / CHARS_PER_TOKEN)


def _message_tokens(message: StoredMessage) -> int:
    # Author and a short header per message, as rendered in the prompt.
    return estimate_tokens(message.text) + 8


def build_windows(messages: Iterable[StoredMessage], params: WindowParams) -> list[Window]:
    """All windows of the kept messages; `messages` are all stored messages."""
    by_id = {m.message_id: m for m in messages}
    streams: dict[str, list[StoredMessage]] = {}
    for message in sorted(by_id.values(), key=lambda m: m.message_id):
        if message.drop_reason is None:
            streams.setdefault(stream_of(message), []).append(message)
    windows: list[Window] = []
    for stream, kept in sorted(streams.items()):
        for start in _starts(len(kept), params):
            run = kept[start : start + params.size]
            windows += _fit(stream, run, by_id, params.max_tokens)
    return sorted(windows, key=lambda w: w.window_id)


def _starts(count: int, params: WindowParams) -> list[int]:
    """Fixed start positions; a window is added only if it reaches new messages."""
    starts = [0]
    # The next window is needed while the previous one ends before the stream does.
    while starts[-1] + params.size < count:
        starts.append(starts[-1] + params.step)
    return starts


def _fit(
    stream: str, run: list[StoredMessage], by_id: dict[int, StoredMessage], max_tokens: int
) -> list[Window]:
    """The window, or its halves (recursively) when it is over the token limit."""
    window = _window(stream, run, by_id)
    if window.tokens <= max_tokens or len(run) == 1:
        return [window]
    middle = len(run) // 2
    return _fit(stream, run[:middle], by_id, max_tokens) + _fit(
        stream, run[middle:], by_id, max_tokens
    )


def context_for(run: list[StoredMessage], by_id: dict[int, StoredMessage]) -> list[int]:
    """Reply targets outside the run, up to two steps up the chain.

    Dropped messages are passed through without being attached; at most
    MAX_CONTEXT messages are attached, in order of first need.
    """
    inside = {m.message_id for m in run}
    attached: list[int] = []
    for message in run:
        target = message.reply_to_message_id
        steps = 0
        while target is not None and steps < CONTEXT_STEPS and len(attached) < MAX_CONTEXT:
            if target in inside:
                break
            parent = by_id.get(target)
            if parent is None:
                break
            if parent.drop_reason is None:
                if target not in attached:
                    attached.append(target)
                steps += 1
            target = parent.reply_to_message_id
    return sorted(attached)


def _window(stream: str, run: list[StoredMessage], by_id: dict[int, StoredMessage]) -> Window:
    context = context_for(run, by_id)
    tokens = sum(_message_tokens(m) for m in run) + sum(_message_tokens(by_id[i]) for i in context)
    payload = {
        "messages": [[m.message_id, m.author, m.reply_to_message_id, m.text] for m in run],
        "context": [[i, by_id[i].author, by_id[i].text] for i in context],
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return Window(
        window_id=run[0].message_id,
        stream=stream,
        message_ids=[m.message_id for m in run],
        context_ids=context,
        tokens=tokens,
        content_hash=hashlib.sha256(data.encode("utf-8")).hexdigest(),
    )


@dataclass(frozen=True)
class WindowsResult:
    total: int
    new: int
    changed: int
    unchanged: int
    removed: int


def run_windows(store: Store, params: WindowParams) -> WindowsResult:
    """Rebuild windows from stored messages and write only the differences."""
    windows = build_windows(store.load_messages(), params)
    old = {w.window_id: w for w in store.load_windows()}
    new_ids = {w.window_id for w in windows}
    removed = [i for i in old if i not in new_ids]
    changed = [w for w in windows if w.window_id in old and old[w.window_id] != w]
    added = [w for w in windows if w.window_id not in old]
    with store.transaction():
        store.delete_windows(removed)
        store.save_windows(changed + added)
    return WindowsResult(
        total=len(windows),
        new=len(added),
        changed=len(changed),
        unchanged=len(windows) - len(added) - len(changed),
        removed=len(removed),
    )


# Evaluation (counts only, nothing stored)

HOLDOUT_SHARE = 0.1


@dataclass(frozen=True)
class WindowEvaluation:
    replies: int  # kept replies to kept messages
    covered: int  # target in a window holding the reply, or in its context
    hidden: int
    hidden_inside: int  # hidden-link replies whose target is inside the window itself
    windows: int
    tokens: int  # total input tokens to send
    overlap: float  # window message slots per kept message

    @property
    def covered_share(self) -> float:
        return self.covered / self.replies if self.replies else 0.0

    @property
    def hidden_share(self) -> float:
        return self.hidden_inside / self.hidden if self.hidden else 0.0


def evaluate_windows(
    messages: list[StoredMessage], params: WindowParams, *, seed: int = 0
) -> WindowEvaluation:
    kept = {m.message_id for m in messages if m.drop_reason is None}
    replies = {
        m.message_id: m.reply_to_message_id
        for m in messages
        if m.drop_reason is None and m.reply_to_message_id in kept
    }
    windows = build_windows(messages, params)
    holding = _holding(windows)
    covered = sum(
        any(target in w.message_ids or target in w.context_ids for w in holding[r])
        for r, target in replies.items()
    )
    count = round(len(replies) * HOLDOUT_SHARE)
    hidden = set(random.Random(seed).sample(sorted(replies), count))
    trial = [
        m.model_copy(update={"reply_to_message_id": None}) if m.message_id in hidden else m
        for m in messages
    ]
    trial_holding = _holding(build_windows(trial, params))
    hidden_inside = sum(any(replies[r] in w.message_ids for w in trial_holding[r]) for r in hidden)
    slots = sum(len(w.message_ids) for w in windows)
    return WindowEvaluation(
        replies=len(replies),
        covered=covered,
        hidden=len(hidden),
        hidden_inside=hidden_inside,
        windows=len(windows),
        tokens=sum(w.tokens for w in windows),
        overlap=slots / len(kept) if kept else 0.0,
    )


def _holding(windows: list[Window]) -> dict[int, list[Window]]:
    """Message id -> the windows that hold it as a window message."""
    index: dict[int, list[Window]] = {}
    for window in windows:
        for message_id in window.message_ids:
            index.setdefault(message_id, []).append(window)
    return index
