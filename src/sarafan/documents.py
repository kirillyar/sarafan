"""Per-topic markdown documents built from the merged cards.

One document per topic, titled `<chat name> — <topic>`. Topics with fewer
than `topic_min_cards` cards (and cards of the `other` topic) go into one
`<chat name> — <Misc title>` document; a document above `topic_max_cards`
is split by the year of its questions.

open-notebook splits markdown at every `#`, `##` and `###` heading and
keeps sections under 400 tokens whole (see `docs/open-notebook-api.md`), so
each card is exactly one `##` block: no body line may start like a heading,
and each card repeats the chat name and topic, since the document title
reaches no chunk. Source links are built from the cards'
message ids and the current link template, not taken from extraction time.

What open-notebook gets has no preamble: it starts with the first card, so
every search chunk is a card. A YAML frontmatter and a `#` title, chunks of
their own there, are kept only in the files written to disk.
"""

import datetime as dt
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from sarafan.cards import CARD_TOKEN_LIMIT
from sarafan.config import ChatConfig
from sarafan.errors import SarafanError
from sarafan.models import OTHER_TOPIC, Card, Pseudonym
from sarafan.tokens import TokenCounter, chunk_counter

# Questions whose word stems overlap by at least this Jaccard share are
# placed next to each other.
SIMILAR_QUESTIONS = 0.5
STEM_LENGTH = 5  # a crude stem: the start of a word, enough to tie word forms
MIN_WORD_LENGTH = 3
SOURCE_LABEL = "telegram"
# Part of every content hash: a change in what is uploaded re-publishes.
# 2: uploads without frontmatter and title.
DOCUMENT_FORMAT = 2

_PSEUDONYM = re.compile(r"\buser_\d+\b")
# A line that a markdown splitter would read as a heading (one to six `#`
# followed by a space or the end of the line), or as a code fence, inside
# which it stops splitting at headings: both after any leading whitespace.
_HEADING_LIKE = re.compile(r"^(\s*)(#{1,6}(?=\s|$)|```|~~~)")
_WORD = re.compile(r"\w+")
# Characters that would restyle a name or start a link in markdown.
_MARKUP = re.compile(r"([\\`*_~\[\]<>])")
_ROLE = {"qa": "asked", "experience": "reported"}
LINKED_SOURCES = 5  # source messages of a card given as links, the anchor included
_CONSENSUS = {"agreed": "Agreed", "disputed": "Disputed", "single": "Single report"}


@dataclass(frozen=True)
class Document:
    key: str  # the title without the chat name; unique within a chat
    title: str
    topic: str  # the topic title, or the Misc title
    content: str  # markdown with YAML frontmatter and a title, as written to files
    upload: str  # the cards alone, as uploaded to open-notebook
    content_hash: str  # of both, without the generation time
    cards: int


@dataclass(frozen=True)
class Author:
    """Who wrote a message: a person key (`user123`) and the local display name."""

    key: str
    name: str | None


@dataclass
class Documents:
    documents: list[Document] = field(default_factory=list)
    named: int = 0  # cards left out because they name a participant
    over_limit: int = 0  # cards above CARD_TOKEN_LIMIT, published anyway
    # Cards whose People line left people out (or was left out) to stay one chunk.
    people_trimmed: int = 0
    counter: str = ""  # what counted the tokens: exact, or an upper bound
    # Ids of cards whose text mentions a known participant: left out unless
    # `publish_mentions` is set in sarafan.toml.
    mentioning: list[str] = field(default_factory=list)


def participant_pattern(pseudonyms: Iterable[Pseudonym]) -> re.Pattern[str] | None:
    """Whole-word, case-insensitive matcher of what the chat knows about people.

    Usernames (`@name` keys) match with or without the `@`; display names
    match only when they have two or more words, since single words are too
    often ordinary words. None when there is nothing to look for.
    """
    names: set[str] = set()
    for pseudonym in pseudonyms:
        if pseudonym.key.startswith("@") and len(pseudonym.key) > 1:
            names.add("@?" + re.escape(pseudonym.key[1:]))
        words = (pseudonym.name or "").split()
        if len(words) >= 2:  # noqa: PLR2004 - a first and a last name at least
            names.add(r"\s+".join(re.escape(w) for w in words))
    if not names:
        return None
    alternatives = "|".join(sorted(names, key=lambda n: (-len(n), n)))
    return re.compile(rf"(?<![\w@])(?:{alternatives})(?!\w)", re.IGNORECASE)


def mentions_participant(card: Card, pattern: re.Pattern[str] | None) -> bool:
    return pattern is not None and any(pattern.search(text) for text in _texts(card))


def build_documents(  # noqa: PLR0913 - the cards and what they are built with
    cards: Iterable[Card],
    config: ChatConfig,
    *,
    generated_at: dt.datetime,
    pseudonyms: Iterable[Pseudonym] = (),
    authors: Mapping[int, Author] | None = None,
    counter: TokenCounter | None = None,
) -> Documents:
    """`pseudonyms`: the chat's people; cards mentioning them are listed in
    `mentioning` and left out unless `publish_mentions` is set. `authors`
    (message id -> author) names the people of every card when
    `publish_authors` is set."""
    if config.publish.publish_authors and authors is None:
        raise ValueError("publish_authors needs the authors of the messages")
    people = authors if config.publish.publish_authors else None
    count = counter or chunk_counter()
    result = Documents(counter=count.name)
    pattern = participant_pattern(pseudonyms)
    titles = {t.title for t in config.topics}
    by_topic: dict[str, list[Card]] = {}
    for card in cards:
        if any(_PSEUDONYM.search(text) for text in _texts(card)):
            result.named += 1
            continue
        if mentions_participant(card, pattern):
            result.mentioning.append(card.card_id)
            if not config.publish.publish_mentions:
                continue
        by_topic.setdefault(card.topic, []).append(card)
    misc: list[Card] = []
    groups: list[tuple[str, list[Card]]] = []
    for topic in sorted(by_topic):
        found = by_topic[topic]
        if (
            topic == OTHER_TOPIC
            or topic not in titles
            or len(found) < config.publish.topic_min_cards
        ):
            misc.extend(found)
        else:
            groups.append((topic, found))
    if misc:
        groups.append((config.publish.misc_title, misc))
    seen: dict[str, str] = {}
    for topic, found in groups:
        for key, part in _split_by_year(topic, found, config.publish.topic_max_cards):
            if key.casefold() in seen:
                raise SarafanError(
                    f"two documents would be titled {key!r} (topics {seen[key.casefold()]!r} "
                    f"and {topic!r}); rename the Misc title or a topic in sarafan.toml"
                )
            seen[key.casefold()] = topic
            document, over, trimmed = _document(
                key, topic, part, config, generated_at, people, count
            )
            result.documents.append(document)
            result.over_limit += over
            result.people_trimmed += trimmed
    return result


def _texts(card: Card) -> list[str]:
    return [card.question, card.answer, card.conditions, card.dispute]


def _split_by_year(topic: str, cards: list[Card], limit: int) -> list[tuple[str, list[Card]]]:
    if len(cards) <= limit:
        return [(topic, cards)]
    years: dict[int, list[Card]] = {}
    for card in cards:
        years.setdefault(card.date_from.year, []).append(card)
    return [(f"{topic} ({year})", years[year]) for year in sorted(years, reverse=True)]


def _document(  # noqa: PLR0913, PLR0917 - one document and what it is built from
    key: str,
    topic: str,
    cards: list[Card],
    config: ChatConfig,
    generated_at: dt.datetime,
    authors: Mapping[int, Author] | None,
    count: TokenCounter,
) -> tuple[Document, int, int]:
    chat = config.chat.name
    title = f"{chat} — {key}"
    built = [_card_block(card, config, topic, authors, count) for card in order_cards(cards)]
    blocks = [block for block, _ in built]
    period = (
        f"{min(c.date_from for c in cards).isoformat()} — "
        f"{max(c.date_to for c in cards).isoformat()}"
    )
    meta = {"source": SOURCE_LABEL, "chat": chat, "topic": topic, "period": period}
    head = [f"{name}: {_yaml_string(value)}" for name, value in meta.items()]
    head.append(f"cards: {len(cards)}")
    upload = "\n\n".join(blocks) + "\n"
    body = f"# {_one_line(title)}\n\n{upload}"
    stable = f"format: {DOCUMENT_FORMAT}\n" + "\n".join(head) + "\n" + body
    stamp = f"generated_at: {_yaml_string(generated_at.isoformat(timespec='seconds'))}"
    content = "---\n" + "\n".join([*head, stamp]) + "\n---\n\n" + body
    document = Document(
        key=key,
        title=title,
        topic=topic,
        content=content,
        upload=upload,
        content_hash=hashlib.sha256(stable.encode("utf-8")).hexdigest(),
        cards=len(cards),
    )
    over = sum(count(block) > CARD_TOKEN_LIMIT for block in blocks)
    return document, over, sum(trimmed for _, trimmed in built)


def _yaml_string(value: str) -> str:
    """A double-quoted scalar: JSON strings are valid YAML."""
    return json.dumps(value, ensure_ascii=False)


def card_block(
    card: Card,
    config: ChatConfig,
    topic: str,
    authors: Mapping[int, Author] | None = None,
    counter: TokenCounter | None = None,
) -> str:
    """One card as one `##` section.

    `topic` is the document's topic; in the Misc document a card names its
    own topic when it has one. With `authors`, a last line names the people
    whose messages the card relies on.
    """
    return _card_block(card, config, topic, authors, counter or chunk_counter())[0]


def _card_block(
    card: Card,
    config: ChatConfig,
    topic: str,
    authors: Mapping[int, Author] | None,
    count: TokenCounter,
) -> tuple[str, bool]:
    """The block, and whether its People line had to leave people out (or go).

    With the line, a card that fits in one chunk by `count` still fits; a
    card over the limit without it gets no line, so it grows no further.
    """
    label = card.topic if card.topic not in {OTHER_TOPIC, topic} else topic
    lines = [
        f"## {_one_line(card.question)}",
        f"*{_one_line(config.chat.name)} · {_one_line(label)}*",
        "",
        escape_headings(card.answer),
    ]
    if card.conditions:
        lines += ["", f"Conditions: {escape_headings(card.conditions)}"]
    status = _CONSENSUS[card.consensus]
    if card.dispute:
        status += f": {escape_headings(card.dispute)}"
    period = card.date_from.isoformat()
    if card.date_to != card.date_from:
        period += f" — {card.date_to.isoformat()}"
    lines += ["", f"{_sentence(status)} +{card.confirmations}/-{card.objections}, {period}."]
    if card.merged_from:
        block = _first_fitting("\n".join(lines), merged_sources_lines(card, config), count)
    else:
        block = "\n".join([*lines, sources_line(card, config)])
    if authors is None:
        return block, False
    options = people_lines(card, authors)
    if count(block) <= CARD_TOKEN_LIMIT:
        for line in options:
            if count(f"{block}\n{line}") <= CARD_TOKEN_LIMIT:
                return f"{block}\n{line}", line is not options[0]
    return block, True  # no line rather than another chunk


def people_lines(card: Card, authors: Mapping[int, Author]) -> list[str]:
    """The People line, full first, then shorter and shorter.

    Each person once, with the number of their first message in the card;
    the number points into the Sources line, which already links every
    message (a link per person would cost a card about as much again).
    The author of the anchor (who asked, or reported) comes first and is
    marked as such; the others follow in the order of their first message.
    Every stored message has an author; were the anchor's missing, the line
    would start with the next person, unmarked. The shorter lines leave the
    last people out as "+N more", down to the first person alone.

    A merged card names who asked (or reported) each of the cards it was
    merged from, newest first, each with the anchor of their card.
    """
    askers = list(reversed(card.merged_from))
    first: dict[str, tuple[int, Author]] = {}
    for message_id in askers or [card.anchor_id, *card.message_ids]:
        author = authors.get(message_id)
        if author is not None and author.key not in first:
            first[author.key] = (message_id, author)
    people = []
    for message_id, author in first.values():
        name = _MARKUP.sub(r"\\\1", _one_line(author.name or "") or "deleted account")
        role = f"{_ROLE[card.kind]}, " if askers or message_id == card.anchor_id else ""
        people.append(f"{name} ({role}{message_id})")
    if not people:
        return ["People: unknown"]
    lines = []
    for shown in range(len(people), 0, -1):
        rest = len(people) - shown
        lines.append("People: " + ", ".join(people[:shown]) + (f", +{rest} more" if rest else ""))
    return lines


def sources_line(card: Card, config: ChatConfig) -> str:
    """Every message id of the card; links for the anchor and the next few.

    A link costs about 20 tokens, so a card relying on many messages would
    spend most of its chunk on them: the anchor and the LINKED_SOURCES - 1
    messages after it (or before, when fewer follow) are links, the others
    plain numbers.
    """
    ids = card.message_ids
    at = ids.index(card.anchor_id)
    after = ids[at + 1 : at + LINKED_SOURCES]
    before = ids[max(0, at - (LINKED_SOURCES - 1 - len(after))) : at]
    linked = {*before, card.anchor_id, *after}
    links = ", ".join(f"[{i}]({config.chat.message_link(i)})" for i in ids if i in linked)
    plain = ", ".join(str(i) for i in ids if i not in linked)
    return f"Sources: {links}" + (f"; also {plain}" if plain else "")


def merged_sources_lines(card: Card, config: ChatConfig) -> list[str]:
    """Sources lines of a merged card, fullest first: the anchors of its cards.

    Newest first: every anchor as a link; then fewer links and the rest as
    plain numbers; as a last resort the newest link, as many plain numbers
    as there are, and "+N more" for the rest. Every message id stays in
    storage; only the anchors are listed, one per merged card.
    """
    anchors = list(reversed(card.merged_from))
    link = {i: f"[{i}]({config.chat.message_link(i)})" for i in anchors}
    lines = []
    for linked in range(len(anchors), 0, -1):
        plain = anchors[linked:]
        text = "Sources: " + ", ".join(link[i] for i in anchors[:linked])
        lines.append(text + (f"; also {', '.join(str(i) for i in plain)}" if plain else ""))
    for shown in range(len(anchors) - 2, -1, -1):
        plain = anchors[1 : 1 + shown]
        rest = len(anchors) - 1 - shown
        text = f"Sources: {link[anchors[0]]}"
        if plain:
            text += f"; also {', '.join(str(i) for i in plain)}"
        lines.append(f"{text}, +{rest} more")
    return lines


def _first_fitting(head: str, options: list[str], count: TokenCounter) -> str:
    """`head` with the first option line that keeps it one chunk, or the last one."""
    for line in options:
        block = f"{head}\n{line}"
        if count(block) <= CARD_TOKEN_LIMIT:
            return block
    return f"{head}\n{options[-1]}"


def _sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?", "…")) else f"{text}."


def escape_headings(text: str) -> str:
    """Escape every line that would start a heading or a code fence.

    A heading would split the card; an open fence would hide the headings of
    all following cards from the splitter, merging them into one chunk.
    """
    return "\n".join(_HEADING_LIKE.sub(r"\1\\\2", line) for line in text.strip().splitlines())


def _one_line(text: str) -> str:
    return " ".join(text.split())


def order_cards(cards: Sequence[Card]) -> list[Card]:
    """Newest first, with similar questions next to each other.

    Cards whose questions share enough word stems form a group (transitively);
    groups go newest first by their newest card, cards within a group too.
    """
    stems = [_stems(card.question) for card in cards]
    parent = list(range(len(cards)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(cards)):
        for j in range(i + 1, len(cards)):
            if _similar(stems[i], stems[j]):
                parent[root(j)] = root(i)
    groups: dict[int, list[Card]] = {}
    for i, card in enumerate(cards):
        groups.setdefault(root(i), []).append(card)
    ordered = [sorted(group, key=_newest, reverse=True) for group in groups.values()]
    ordered.sort(key=lambda group: _newest(group[0]), reverse=True)
    return [card for group in ordered for card in group]


def _newest(card: Card) -> tuple[dt.date, int]:
    return card.date_from, card.anchor_id


def _stems(text: str) -> frozenset[str]:
    words = _WORD.findall(text.casefold())
    return frozenset(w[:STEM_LENGTH] for w in words if len(w) >= MIN_WORD_LENGTH)


def _similar(first: frozenset[str], second: frozenset[str]) -> bool:
    union = first | second
    return bool(union) and len(first & second) / len(union) >= SIMILAR_QUESTIONS
