"""Counting the tokens of a card the way open-notebook does, or bounding them.

open-notebook cuts a source into chunks of at most 400 tokens of OpenAI's
`o200k_base` encoding, so a card stays one chunk only below that. With the
optional `tiktoken` package (`sarafan[tokens]`) the count is exact. Without
it, or when its encoding cannot be loaded (it is downloaded on first use),
an upper bound takes its place: a card may be trimmed more than it needs,
but is never taken for fitting when it does not.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass

ENCODING = "o200k_base"
# Every character costs at most one token in o200k_base when it is ASCII or a
# letter of the Russian alphabet; any other character at most its UTF-8 bytes
# (a byte-level BPE token holds at least one byte). Checked with tiktoken: no
# single such character, and no random string of them (50,000 strings of up
# to 120 characters, mixed with emoji, styled letters and other scripts at
# their byte counts), took more. Rarer Cyrillic letters such as "Ѐ" or "Љ"
# take two tokens, which their two bytes cover.
_ONE_TOKEN = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")


def upper_bound(text: str) -> int:
    """At least as many as the o200k_base tokens of `text`."""
    return sum(1 if char in _ONE_TOKEN else len(char.encode("utf-8")) for char in text)


@dataclass(frozen=True)
class TokenCounter:
    name: str  # what the counts are, for reports
    exact: bool
    count: Callable[[str], int]

    def __call__(self, text: str) -> int:
        return self.count(text)


UPPER_BOUND = TokenCounter("upper bound (tiktoken not available)", False, upper_bound)


@functools.cache
def chunk_counter() -> TokenCounter:
    """The exact o200k_base counter if tiktoken and its encoding load, else the bound."""
    try:
        import tiktoken  # noqa: PLC0415 - optional, and it may fetch its encoding

        encoding = tiktoken.get_encoding(ENCODING)
    except Exception:
        return UPPER_BOUND
    return TokenCounter(
        f"exact ({ENCODING})", True, lambda text: len(encoding.encode(text, disallowed_special=()))
    )
