"""Token counting for card sizes: exact with tiktoken, an upper bound when it cannot load."""

import random
import string
import sys
from collections.abc import Iterator

import pytest

from sarafan.tokens import UPPER_BOUND, TokenCounter, chunk_counter, upper_bound
from tests.test_documents import ANSWERS, NAMES

RUSSIAN = "".join(map(chr, [*range(0x430, 0x43D), 0x451]))  # a to m, and yo
OTHERS = "\u0400\u0409\u20ac\u2014\u00ab\u00bb\u2026\u2116\U0001f600\U0001d4d0\u00fc\u4e2d"


@pytest.fixture
def exact() -> TokenCounter:
    counter = chunk_counter()
    if not counter.exact:
        pytest.skip("tiktoken or its o200k_base encoding cannot be loaded (offline?)")
    return counter


@pytest.fixture
def fresh() -> Iterator[None]:
    chunk_counter.cache_clear()
    yield
    chunk_counter.cache_clear()


def _samples() -> list[str]:
    rnd = random.Random(3)
    alphabet = string.printable + RUSSIAN + RUSSIAN.upper() + OTHERS
    texts = ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 200))) for _ in range(2000)]
    texts += [f"People: {name} (asked, 1830), {name} 2 (1834)" for name in NAMES.values()]
    texts += [answer * 50 for answer in ANSWERS.values()]
    return texts


def test_upper_bound_is_never_below_o200k(exact: TokenCounter) -> None:
    for text in _samples():
        assert upper_bound(text) >= exact(text), text


def test_upper_bound_by_character() -> None:
    assert upper_bound("") == 0
    assert upper_bound("abc 123") == 7  # ASCII: one each
    assert upper_bound("\u043f\u0440\u0438\u0432\u0435\u0442") == 6  # Russian letters: one each
    assert upper_bound("\u0409") == 2  # other Cyrillic: its two bytes
    assert upper_bound("\U0001f600") == 4  # emoji: four bytes
    assert UPPER_BOUND("abc") == 3
    assert not UPPER_BOUND.exact


@pytest.mark.usefixtures("fresh")
def test_without_tiktoken_the_bound_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tiktoken", None)  # import fails
    assert chunk_counter() is UPPER_BOUND


@pytest.mark.usefixtures("fresh")
def test_an_encoding_that_cannot_load_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken  # noqa: PLC0415 - patched for this test only

    def offline(name: str) -> object:
        raise OSError(f"cannot fetch {name}")

    monkeypatch.setattr(tiktoken, "get_encoding", offline)
    assert chunk_counter() is UPPER_BOUND


def test_exact_counter_counts_o200k(exact: TokenCounter) -> None:
    assert exact.name == "exact (o200k_base)"
    assert exact("hello world") == 2
