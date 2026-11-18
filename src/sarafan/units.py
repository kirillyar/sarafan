"""The unit the card model reads: a window (default) or an episode.

Both are an ordered list of kept messages, optional context messages and a
content hash; `unit` in sarafan.toml chooses which one card extraction uses.
"""

from dataclasses import dataclass
from typing import Literal

from sarafan.errors import SarafanError
from sarafan.storage import Store

UnitKind = Literal["windows", "episodes"]


@dataclass(frozen=True)
class ReadUnit:
    kind: UnitKind
    unit_id: str  # "<first>-<last>" for windows, the first message id for episodes
    message_ids: tuple[int, ...]
    context_ids: tuple[int, ...]
    content_hash: str

    @property
    def order(self) -> tuple[int, int]:
        """Earlier units first: by first, then last message id."""
        return self.message_ids[0], self.message_ids[-1]


def load_units(store: Store, kind: UnitKind) -> list[ReadUnit]:
    if kind == "windows":
        units = [
            ReadUnit(
                "windows", w.window_id, tuple(w.message_ids), tuple(w.context_ids), w.content_hash
            )
            for w in store.load_windows()
        ]
        hint = "sarafan windows"
    else:
        units = [
            ReadUnit("episodes", str(e.episode_id), tuple(e.message_ids), (), e.content_hash)
            for e in store.load_episodes()
        ]
        hint = "sarafan episodes"
    if not units:
        raise SarafanError(f"no {kind} stored; run `{hint}` first")
    return sorted(units, key=lambda u: u.order)
