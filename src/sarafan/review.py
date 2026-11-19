"""Manual samples the owner marks by hand: cards, windows without cards, merges.

Each sample is a text file in `.sarafan/` with real chat text, so it stays
on the owner's machine. Every item ends with one `mark <name>:` line per
question; the owner writes `y` or `n` after the colon, and the totals are
read back from the same file.
"""

import random
import re
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from sarafan.cards import (
    PROMPT_VERSION,
    card_text,
    chat_script,
    current_units,
    merge_candidates,
    render_unit,
)
from sarafan.errors import SarafanError
from sarafan.models import Card, StoredMessage
from sarafan.storage import CardCandidate, Store
from sarafan.units import UnitKind

DEFAULT_REVIEW_SIZE = 50


class ReviewKind(StrEnum):
    CARDS = "cards"  # faithfulness and noise of merged cards
    LOSSES = "losses"  # units the model gave no card: was something lost?
    MERGES = "merges"  # cards of overlapping units merged into one: wrongly?


# The questions asked about every item, each answered yes or no.
MARKS: dict[ReviewKind, dict[str, str]] = {
    ReviewKind.CARDS: {
        "faithful": "does the card say what its messages say?",
        "noise": "is the card useless for a reader of the chat?",
    },
    ReviewKind.LOSSES: {"lost": "was there a question with an answer or an experience report?"},
    ReviewKind.MERGES: {"wrong": "do the merged cards say different things?"},
}
YES, NO = frozenset({"y", "yes"}), frozenset({"n", "no"})
_MARK = re.compile(r"^mark (\w+):(.*)$")


def review_path(state_dir: Path, kind: ReviewKind) -> Path:
    return state_dir / f"review_{kind}.txt"


@dataclass(frozen=True)
class ReviewItem:
    title: str
    text: str


def review_items(  # noqa: PLR0913 - one sample with what it is drawn from
    store: Store,
    unit_kind: UnitKind,
    fingerprint: str,
    kind: ReviewKind,
    *,
    size: int,
    seed: int,
) -> list[ReviewItem]:
    """A seeded random sample of up to `size` items, in chat order."""
    units = current_units(store, unit_kind, fingerprint)
    by_id = {u.unit_id: u for u in units}
    candidates = [c for c in store.load_candidates(unit_kind, PROMPT_VERSION) if c.unit_id in by_id]
    messages = {m.message_id: m for m in store.load_messages()}
    script = chat_script(messages.values())
    items: list[tuple[tuple[int, int], ReviewItem]] = []
    if kind == ReviewKind.CARDS:
        merged = merge_candidates(candidates, {u.unit_id: u.order for u in units})
        for candidate in merged:
            card = candidate.card
            text = "\n".join([card_text(card), "--- messages", *_message_lines(card, messages)])
            items.append(((card.anchor_id, 0), ReviewItem(f"card {card.anchor_id}", text)))
    elif kind == ReviewKind.LOSSES:
        with_cards = {c.unit_id for c in candidates}
        reasons = store.load_unit_results(unit_kind, PROMPT_VERSION)
        for unit in units:
            result = reasons.get(unit.unit_id)
            if unit.unit_id in with_cards or result is None or result.status != "empty":
                continue
            text = f"{render_unit(unit, messages, script).text}\n--- no cards: {result.reason}"
            items.append((unit.order, ReviewItem(f"{unit.kind} {unit.unit_id}", text)))
    else:
        groups: dict[int, list[CardCandidate]] = {}
        for candidate in candidates:
            groups.setdefault(candidate.card.anchor_id, []).append(candidate)
        order = {u.unit_id: u.order for u in units}
        for anchor, group in groups.items():
            if len(group) < 2:  # noqa: PLR2004 - a merge needs two cards
                continue
            (kept,) = merge_candidates(group, order)
            blocks = [f"kept, from {kept.unit_id}:\n{card_text(kept.card)}"]
            blocks += [
                f"dropped, from {c.unit_id}:\n{card_text(c.card)}" for c in group if c is not kept
            ]
            items.append(((anchor, 0), ReviewItem(f"merge at {anchor}", "\n".join(blocks))))
    chosen = random.Random(seed).sample(items, min(size, len(items)))
    return [item for _, item in sorted(chosen, key=lambda pair: pair[0])]


def _message_lines(card: Card, messages: dict[int, StoredMessage]) -> list[str]:
    lines = []
    for message_id in card.message_ids:
        message = messages[message_id]
        day = message.date.strftime("%Y-%m-%d")
        lines.append(f"[{message_id}] ({day}, {message.author}) {message.text}")
    return lines


def write_review(path: Path, kind: ReviewKind, items: list[ReviewItem]) -> None:
    questions = "\n".join(f"#   {name}: {question}" for name, question in MARKS[kind].items())
    header = (
        f"# Review sample: {kind}, {len(items)} items. Real chat text: keep it local.\n"
        "# Write y or n after each `mark` line, then run `sarafan review totals`.\n"
        f"{questions}\n"
    )
    marks = "".join(f"mark {name}: \n" for name in MARKS[kind])
    blocks = [f"=== {item.title}\n{item.text}\n{marks}" for item in items]
    path.write_text(header + "\n" + "\n".join(blocks), encoding="utf-8")


@dataclass(frozen=True)
class ReviewTotals:
    items: int
    marks: dict[str, Counter[str]]  # mark name -> "yes", "no", "unmarked"


def read_review(path: Path, kind: ReviewKind) -> ReviewTotals:
    if not path.exists():
        raise SarafanError(f"{path} does not exist; write it with `sarafan review write`")
    marks: dict[str, Counter[str]] = {name: Counter() for name in MARKS[kind]}
    items = 0
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if line.startswith("=== "):
            items += 1
        found = _MARK.match(line)
        if found is None:
            continue
        name, value = found.group(1), found.group(2).strip().lower()
        if name not in marks:
            raise SarafanError(f"{path}:{number}: unknown mark {name!r}")
        if value in YES:
            marks[name]["yes"] += 1
        elif value in NO:
            marks[name]["no"] += 1
        elif not value:
            marks[name]["unmarked"] += 1
        else:
            raise SarafanError(f"{path}:{number}: write y or n, not {value!r}")
    return ReviewTotals(items, marks)
