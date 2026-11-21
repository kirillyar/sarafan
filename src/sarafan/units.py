"""Read windows in chat order for card extraction."""

from dataclasses import dataclass

from sarafan.errors import SarafanError
from sarafan.models import Window
from sarafan.storage import Store


@dataclass(frozen=True)
class ReadUnit:
    unit_id: str  # "<first>-<last>"
    message_ids: tuple[int, ...]
    context_ids: tuple[int, ...]
    content_hash: str

    @property
    def order(self) -> tuple[int, int]:
        """Earlier units first: by first, then last message id."""
        return self.message_ids[0], self.message_ids[-1]


def load_units(store: Store) -> list[ReadUnit]:
    units = units_from_windows(store.load_windows())
    if not units:
        raise SarafanError("no windows stored; run `sarafan windows` first")
    return units


def units_from_windows(windows: list[Window]) -> list[ReadUnit]:
    units = [
        ReadUnit(w.window_id, tuple(w.message_ids), tuple(w.context_ids), w.content_hash)
        for w in windows
    ]
    return sorted(units, key=lambda u: u.order)
