"""Second pipeline stage: group kept messages into discussion episodes.

No LLM is involved. Messages are taken in id order and placed by these
rules, first match wins:

1. A reply with a link joins the episode of its target, however late.
   Dropped messages take part in resolving the chain but not in the text.
2. A message without a usable link joins the episode where its author
   wrote within the time window.
3. Otherwise it joins the most recently active episode within the join
   window (by default the same window).
4. Otherwise it starts a new episode.

Optionally an episode closes to rules 2 and 3 once it has a number of
messages or has lasted a while; linked replies still join it.

A forum topic is a hard boundary: rules 2 and 3 only look at episodes of the
message's own topic, and messages without a topic form their own group.
Messages with an unknown topic follow their reply chain only. Episodes over
the size limit are cut at their largest pause.

Assignment of a message depends only on earlier messages, so every run
recomputes all episodes from the stored messages and writes only those that
changed: an episode that received no new message keeps its content and hash.
"""

import datetime as dt
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from sarafan.config import ChatConfig
from sarafan.models import Episode, StoredMessage, TopicStatus
from sarafan.storage import Store
from sarafan.workspace import Workspace

GroupKey = tuple[TopicStatus, int | None]

SAMPLE_FILE_NAME = "episodes_sample.txt"

# Size buckets for stats: (label, smallest, largest).
SIZE_BUCKETS = (
    ("1", 1, 1),
    ("2", 2, 2),
    ("3-5", 3, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21+", 21, None),
)


@dataclass(eq=False)  # drafts are compared by identity
class _Draft:
    """An episode while it is being assembled."""

    group: GroupKey
    messages: list[StoredMessage] = field(default_factory=list)
    last_active: dt.datetime | None = None
    author_last: dict[str, dt.datetime] = field(default_factory=dict)

    def add(self, message: StoredMessage) -> None:
        self.messages.append(message)
        self.last_active = message.date
        self.author_last[message.from_id] = message.date


@dataclass(frozen=True)
class AssemblyParams:
    """Settings of episode assembly; see `ChatConfig` for their meaning."""

    window: dt.timedelta
    max_messages: int
    join_window: dt.timedelta | None = None  # rule 3; None: same as window
    close_after_messages: int | None = None
    close_after: dt.timedelta | None = None

    @classmethod
    def from_config(cls, config: ChatConfig) -> Self:
        def minutes(value: int | None) -> dt.timedelta | None:
            return None if value is None else dt.timedelta(minutes=value)

        return cls(
            window=dt.timedelta(minutes=config.episode_window_minutes),
            max_messages=config.episode_max_messages,
            join_window=minutes(config.episode_join_window_minutes),
            close_after_messages=config.episode_close_after_messages,
            close_after=minutes(config.episode_close_after_minutes),
        )

    def is_closed(self, draft: _Draft) -> bool:
        """Closed episodes take only linked replies (rule 1)."""
        if self.close_after_messages is not None and (
            len(draft.messages) >= self.close_after_messages
        ):
            return True
        return (
            self.close_after is not None
            and draft.last_active is not None
            and draft.last_active - draft.messages[0].date > self.close_after
        )


def _group(message: StoredMessage) -> GroupKey:
    return message.topic_status, message.topic_id


def assemble(messages: list[StoredMessage], params: AssemblyParams) -> list[Episode]:
    """Episodes of the kept messages; `messages` are all stored messages."""
    drafts, links = _build_drafts(messages, params)
    episodes: list[Episode] = []
    for draft in drafts:
        for part in _cut(draft.messages, params.max_messages, links):
            episodes.append(_episode(part, draft.group))
    return sorted(episodes, key=lambda e: e.episode_id)


def _build_drafts(
    messages: list[StoredMessage], params: AssemblyParams
) -> tuple[list[_Draft], dict[int, int]]:
    """Episodes before the size cut, and the rule-1 links between kept messages."""
    episode_of: dict[int, _Draft] = {}  # message id -> draft, dropped ones too
    # Message id -> nearest kept message up its reply chain (itself if kept),
    # so a reply through a dropped sticker still links two kept messages.
    anchor: dict[int, int] = {}
    links: dict[int, int] = {}  # kept reply -> kept message it answers (rule 1)
    drafts: list[_Draft] = []
    recent: dict[GroupKey, list[_Draft]] = {}  # drafts that rules 2 and 3 may join

    for message in sorted(messages, key=lambda m: m.message_id):
        target = message.reply_to_message_id
        linked = episode_of.get(target) if target is not None else None
        if message.drop_reason is not None:
            # Dropped messages carry the chain but add no text.
            if linked is not None and target is not None:
                episode_of[message.message_id] = linked
                anchor[message.message_id] = anchor[target]
            continue
        anchor[message.message_id] = message.message_id
        if linked is not None and target is not None:
            links[message.message_id] = anchor[target]
        draft = linked or _by_time(message, recent, params)
        if draft is None:
            draft = _Draft(group=_group(message))
            drafts.append(draft)
        draft.add(message)
        episode_of[message.message_id] = draft
        # A late reply makes a quiet episode active again for rules 2 and 3.
        if draft.group[0] != "unknown":
            active = recent.setdefault(draft.group, [])
            if draft not in active:
                active.append(draft)
    return drafts, links


def _by_time(
    message: StoredMessage, recent: dict[GroupKey, list[_Draft]], params: AssemblyParams
) -> _Draft | None:
    """Rules 2 and 3: an open episode of the same group, recently active."""
    if message.topic_status == "unknown":
        return None
    join_window = params.join_window or params.window
    candidates = recent.get(_group(message), [])
    # Forget episodes that went quiet for both rules; message dates do not go
    # backwards, and a late linked reply puts an episode back.
    horizon = message.date - max(params.window, join_window)
    candidates[:] = [d for d in candidates if d.last_active and d.last_active >= horizon]
    open_drafts = [d for d in candidates if not params.is_closed(d)]
    since = message.date - params.window
    same_author = [d for d in open_drafts if _wrote_since(d, message.from_id, since)]
    if same_author:
        return max(same_author, key=_activity_key)
    joined_since = message.date - join_window
    active = [d for d in open_drafts if d.last_active and d.last_active >= joined_since]
    return max(active, key=_activity_key, default=None)


def _wrote_since(draft: _Draft, from_id: str, since: dt.datetime) -> bool:
    last = draft.author_last.get(from_id)
    return last is not None and last >= since


def _activity_key(draft: _Draft) -> tuple[dt.datetime, int]:
    assert draft.last_active is not None
    return draft.last_active, draft.messages[-1].message_id


def _cut(
    messages: list[StoredMessage], max_messages: int, links: dict[int, int]
) -> list[list[StoredMessage]]:
    """Split at the largest pause until every part fits the size limit.

    A pause that a reply link crosses (answered message before it, reply
    after it) is only cut when every pause of the part is crossed, so a late
    reply stays with the message it answers. Iterative, so a huge draft (a
    flood with equal timestamps) cannot exhaust the recursion limit.
    """
    pending = [sorted(messages, key=lambda m: m.message_id)]
    parts: list[list[StoredMessage]] = []
    while pending:
        part = pending.pop()
        if len(part) <= max_messages:
            parts.append(part)
            continue
        cut_after = _cut_point(part, links)
        # Left half is processed first, so parts come out in message order.
        pending += [part[cut_after + 1 :], part[: cut_after + 1]]
    return parts


def _cut_point(part: list[StoredMessage], links: dict[int, int]) -> int:
    """Index of the message after which to cut: the largest pause no reply
    link crosses, or the largest pause at all when every one is crossed.

    Among equal pauses the one closest to the middle wins (the earlier one on
    a tie), so equal gaps halve the draft instead of shaving one message off.
    """
    position = {m.message_id: i for i, m in enumerate(part)}
    # crossing[i] > 0: some link spans the pause between part[i] and part[i + 1].
    crossing = [0] * len(part)
    for i, message in enumerate(part):
        answered = position.get(links.get(message.message_id, -1))
        if answered is not None and answered < i:
            crossing[answered] += 1
            crossing[i] -= 1
    free: list[int] = []
    open_links = 0
    for i in range(len(part) - 1):
        open_links += crossing[i]
        if open_links == 0:
            free.append(i)
    middle = (len(part) - 1) / 2

    def key(i: int) -> tuple[dt.timedelta, float, int]:
        return part[i + 1].date - part[i].date, -abs(i + 0.5 - middle), -i

    return max(free or range(len(part) - 1), key=key)


def content_hash(messages: list[StoredMessage]) -> str:
    """Hash of what an LLM would see: ids, authors, reply links, text, topic."""
    payload = [
        [m.message_id, m.author, m.reply_to_message_id, m.text, m.topic_status, m.topic_id]
        for m in messages
    ]
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _episode(messages: list[StoredMessage], group: GroupKey) -> Episode:
    status, topic_id = group
    return Episode(
        episode_id=messages[0].message_id,
        message_ids=[m.message_id for m in messages],
        date_from=min(m.date for m in messages),
        date_to=max(m.date for m in messages),
        participants=len({m.from_id for m in messages}),
        topic_status=status,
        topic_id=topic_id,
        content_hash=content_hash(messages),
    )


@dataclass(frozen=True)
class AssemblyResult:
    total: int
    new: int
    changed: int
    unchanged: int
    removed: int


def run_episodes(workspace: Workspace) -> AssemblyResult:
    """Rebuild episodes from stored messages and write only the differences.

    A removed or changed episode loses its cards (through the foreign key or
    the changed hash), so they are extracted again.
    """
    with workspace.open_store() as store:
        episodes = assemble(store.load_messages(), AssemblyParams.from_config(workspace.config))
        old = {e.episode_id: e for e in store.load_episodes()}
        new_ids = {e.episode_id for e in episodes}
        removed = [episode_id for episode_id in old if episode_id not in new_ids]
        changed = [e for e in episodes if e.episode_id in old and old[e.episode_id] != e]
        added = [e for e in episodes if e.episode_id not in old]
        with store.transaction():
            store.delete_episodes(removed)
            # A changed episode's cards describe old content.
            store.delete_cards_of([e.episode_id for e in changed])
            store.save_episodes(changed + added)
    return AssemblyResult(
        total=len(episodes),
        new=len(added),
        changed=len(changed),
        unchanged=len(episodes) - len(added) - len(changed),
        removed=len(removed),
    )


@dataclass(frozen=True)
class EpisodeStats:
    episodes: int
    messages: int
    sizes: dict[str, int]
    single_share: float


def episode_stats(store: Store) -> EpisodeStats:
    return _summary(store.load_episodes())


def _summary(episodes: list[Episode]) -> EpisodeStats:
    sizes = Counter(len(e.message_ids) for e in episodes)
    buckets = {
        label: sum(n for size, n in sizes.items() if low <= size and (high is None or size <= high))
        for label, low, high in SIZE_BUCKETS
    }
    return EpisodeStats(
        episodes=len(episodes),
        messages=sum(size * n for size, n in sizes.items()),
        sizes=buckets,
        single_share=sizes[1] / len(episodes) if episodes else 0.0,
    )


HOLDOUT_SHARE = 0.1


@dataclass(frozen=True)
class Evaluation:
    """How well assembly keeps replies with what they answer; counts only."""

    hidden: int  # linked replies whose link was hidden
    hidden_joined: int  # ... that still landed in their target's episode
    visible: int  # linked replies left as they are
    visible_separated: int  # ... that a cut separated from their target
    largest_draft: int  # messages in the largest episode before the size cut
    summary: EpisodeStats

    @property
    def hidden_share(self) -> float:
        return self.hidden_joined / self.hidden if self.hidden else 0.0

    @property
    def separated_share(self) -> float:
        return self.visible_separated / self.visible if self.visible else 0.0


def evaluate(
    messages: list[StoredMessage],
    params: AssemblyParams,
    *,
    holdout: float = HOLDOUT_SHARE,
    seed: int = 0,
) -> Evaluation:
    """Assemble with the reply link hidden on a seeded share of linked replies.

    A reply links a kept message to a kept message. A hidden reply that still
    lands in its target's episode shows how well the rules without links
    (2 and 3) place messages whose link is simply missing in the export.
    Nothing is stored.
    """
    kept = {m.message_id for m in messages if m.drop_reason is None}
    replies = {
        m.message_id: m.reply_to_message_id
        for m in messages
        if m.drop_reason is None and m.reply_to_message_id in kept
    }
    hidden = set(random.Random(seed).sample(sorted(replies), round(len(replies) * holdout)))
    trial = [
        m.model_copy(update={"reply_to_message_id": None}) if m.message_id in hidden else m
        for m in messages
    ]
    drafts, links = _build_drafts(trial, params)
    episodes = [
        _episode(part, draft.group)
        for draft in drafts
        for part in _cut(draft.messages, params.max_messages, links)
    ]
    episode_of = {m: e.episode_id for e in episodes for m in e.message_ids}
    together = {reply: episode_of[reply] == episode_of[target] for reply, target in replies.items()}
    return Evaluation(
        hidden=len(hidden),
        hidden_joined=sum(together[r] for r in hidden),
        visible=len(replies) - len(hidden),
        visible_separated=sum(not ok for r, ok in together.items() if r not in hidden),
        # Measured on the untouched messages: hidden links change the drafts.
        largest_draft=max((len(d.messages) for d in _build_drafts(messages, params)[0]), default=0),
        summary=_summary(episodes),
    )


def write_sample(workspace: Workspace, count: int, seed: int = 0) -> Path:
    """Write `count` random episodes with their text for the owner to review.

    The file holds real chat text and stays in `.sarafan/`; authors appear as
    pseudonyms.
    """
    with workspace.open_store() as store:
        episodes = store.load_episodes()
        messages = {m.message_id: m for m in store.load_messages()}
        titles = {t.topic_id: t.title for t in store.load_topics()}
    chosen = sorted(
        random.Random(seed).sample(episodes, min(count, len(episodes))),
        key=lambda e: e.episode_id,
    )
    lines: list[str] = []
    for episode in chosen:
        topic = (
            f"topic #{episode.topic_id} {titles.get(episode.topic_id or 0, '')}".rstrip()
            if episode.topic_status == "topic"
            else f"{episode.topic_status} topic"
        )
        lines.append(
            f"=== episode {episode.episode_id}: {len(episode.message_ids)} messages, "
            f"{episode.participants} participants, {topic}, "
            f"{episode.date_from:%Y-%m-%d %H:%M} - {episode.date_to:%Y-%m-%d %H:%M} UTC"
        )
        for message_id in episode.message_ids:
            m = messages[message_id]
            reply = f" -> {m.reply_to_message_id}" if m.reply_to_message_id else ""
            lines.append(f"[{m.message_id}{reply}] {m.date:%H:%M} {m.author}: {m.text}")
        lines.append("")
    path = workspace.state_dir / SAMPLE_FILE_NAME
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
