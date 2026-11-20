"""Text checks shared by card extraction, deduplication and evaluation."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping

from pydantic_core import PydanticCustomError

from sarafan.models import StoredMessage

FEW_WORDS = 3  # a short message for stats and topic sampling

_PSEUDONYM = re.compile(r"\buser_\d+\b")
# JSON residue at the end of a text field: a closing brace or bracket right
# after sentence punctuation or a quote (`.}],`), or a run of JSON punctuation
# such as `}],`, `"}`, `"],` or `",`. A field that ends with a bracket of its
# own, such as `engines [1.6]`, is no residue.
_JSON_TAIL = re.compile(r'(?:(?<=[.!?…"»])[}\]]|[}\]]\s*[,}\]]|"\s*[,}\]])[\s,"}\]]*$')
TEXT_FIELDS = ("question", "answer", "conditions", "dispute")
# A text field is checked for its language only from this many letters on:
# short fields are often a brand name or a code in Latin script.
LANGUAGE_MIN_LETTERS = 20


def check_names(texts: Mapping[str, str]) -> None:
    """No text field may name a participant by their pseudonym."""
    for name, text in texts.items():
        if _PSEUDONYM.search(text):
            raise PydanticCustomError(
                "card_names",
                "{name} names a participant; describe them without names",
                {"name": name},
            )


def check_json_tail(texts: Mapping[str, str], context: Mapping[str, object] | None) -> None:
    """No text field may end with JSON punctuation left over from the answer.

    Seen live: an answer whose dispute ended in `.}],`. Checked only for a
    fresh answer (with a validation context): a cached answer read back is
    not judged again, so a stored answer never stops a run.
    """
    if context is None:
        return
    for name, text in texts.items():
        tail = _JSON_TAIL.search(text.strip())
        if tail:
            raise PydanticCustomError(
                "card_json_tail",
                '{name} ends with "{tail}", JSON punctuation left over from the answer; '
                "end the field with its last sentence",
                {"name": name, "tail": tail[0]},
            )


def check_language(texts: Mapping[str, str], context: Mapping[str, object] | None) -> None:
    """Every text field mostly in the chat's script, or the unit's (`window_script`).

    Needs the chat's script (`script`) in the validation context and is
    skipped without it (e.g. when a cached answer is read back).
    """
    context = context or {}
    script, window_script = context.get("script"), context.get("window_script")
    if not isinstance(script, str):
        return
    for name, text in texts.items():
        other = foreign_script(
            text, script, window_script if isinstance(window_script, str) else None
        )
        if other is not None:
            raise PydanticCustomError(
                "card_language",
                "{name} is written in {other} script; write it in the language of "
                "the messages ({script} script), not in English",
                {"name": name, "other": other.title(), "script": script.title()},
            )


def chat_script(messages: Iterable[StoredMessage]) -> str | None:
    """The dominant script of the kept message texts of the whole chat."""
    counts: Counter[str] = Counter()
    for message in messages:
        if message.drop_reason is None:
            counts.update(_scripts(message.text))
    return counts.most_common(1)[0][0] if counts else None


def _scripts(text: str) -> list[str]:
    return [unicodedata.name(char, "?").split(" ")[0] for char in text if char.isalpha()]


def dominant_script(text: str) -> str | None:
    """The writing system of most letters in `text` (e.g. "CYRILLIC", "LATIN")."""
    counts: Counter[str] = Counter(_scripts(text))
    return counts.most_common(1)[0][0] if counts else None


def foreign_script(text: str, *allowed: str | None) -> str | None:
    """The script of `text` when more than half its letters are in none of `allowed`.

    None when the text is short (fewer than LANGUAGE_MIN_LETTERS letters),
    mostly in the allowed scripts, or when no script is known.
    """
    scripts = _scripts(text)
    known = {s for s in allowed if s is not None}
    if not known or len(scripts) < LANGUAGE_MIN_LETTERS:
        return None
    counts = Counter(s for s in scripts if s not in known)
    if sum(counts.values()) * 2 <= len(scripts):
        return None
    return counts.most_common(1)[0][0]
