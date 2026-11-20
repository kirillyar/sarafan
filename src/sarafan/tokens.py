"""Counting the tokens of a card the way open-notebook does, or bounding them.

open-notebook cuts a source into chunks of at most 400 tokens of OpenAI's
`o200k_base` encoding, so a card stays one chunk only below that. tiktoken
counts them exactly; its encoding is downloaded on first use. When it cannot
be loaded (offline on the first run, a broken cache), an upper bound takes
its place: a card may be trimmed more than it needs, but is never taken for
fitting when it does not.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass

ENCODING = "o200k_base"
CARD_TOKEN_LIMIT = 400
# Every character costs at most one token in o200k_base when it is ASCII or a
# letter of the Russian alphabet; any other character at most its UTF-8 bytes
# (a byte-level BPE token holds at least one byte). Checked with tiktoken: no
# single such character, and no random string of them (50,000 strings of up
# to 120 characters, mixed with emoji, styled letters and other scripts at
# their byte counts), took more. Rarer Cyrillic letters such as U+0400 or U+0409
# take two tokens, which their two bytes cover.
# The 66 letters of the Russian alphabet: U+0410..U+044F, and U+0401, U+0451.
_ONE_TOKEN = frozenset(map(chr, [*range(0x410, 0x450), 0x401, 0x451]))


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


UPPER_BOUND = TokenCounter(
    "upper bound (the o200k_base encoding could not be loaded)", False, upper_bound
)


@functools.cache
def chunk_counter() -> TokenCounter:
    """The exact o200k_base counter if its encoding loads, else the bound."""
    try:
        import tiktoken  # noqa: PLC0415 - loaded only when a size is needed

        encoding = tiktoken.get_encoding(ENCODING)
    except Exception:
        return UPPER_BOUND
    return TokenCounter(
        f"exact ({ENCODING})", True, lambda text: len(encoding.encode(text, disallowed_special=()))
    )
