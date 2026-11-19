"""`sarafan topics`: propose a topic list from a sample of windows.

The sample of windows is spread evenly over time and processed in portions; one more
request merges the portions' proposals into a list without duplicates. When
sarafan.toml already has topics, only additions and merges are proposed, so
titles stay stable between runs. The command never edits sarafan.toml: it
prints the list and writes it to a file next to it for the owner to copy.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import tomlkit
from pydantic import BaseModel, ConfigDict, Field

from sarafan.config import TopicSpec, topics_array
from sarafan.errors import SarafanError
from sarafan.llm.client import LLMClient, Progress
from sarafan.llm.types import LLMError, Request, Turn
from sarafan.models import StoredMessage, Window
from sarafan.prefilter import FEW_WORDS
from sarafan.storage import Store

PORTION_PROMPT_VERSION = "topics-portion-v2"  # v2: windows instead of episodes
MERGE_PROMPT_VERSION = "topics-merge-v2"
PROPOSAL_FILE_NAME = "topics_proposal.toml"

DEFAULT_SAMPLE = 60  # windows; about as many messages as 300 episodes
DEFAULT_MIN_TOPICS = 15
DEFAULT_MAX_TOPICS = 25
PORTION_WINDOWS = 10
WINDOW_CHARS = 4000  # per window in a prompt; longer ones are shortened
DRY_RUN_PROPOSALS_PER_PORTION = 30
PORTION_OUTPUT_TOKENS = 4000
MERGE_OUTPUT_TOKENS = 8000

MIN_MERGED = 2

# Never proposed: the catch-all topic always exists implicitly.
RESERVED_TITLES = frozenset({"other", "misc"})


class TopicProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="Short topic title in the language of the chat.")
    description: str = Field(description="One line: what the topic covers.")


class PortionAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topics: list[TopicProposal]


class TopicMerge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    merged_titles: list[str] = Field(description="Existing topic titles to combine.")
    into: TopicProposal


class MergeAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    additions: list[TopicProposal]
    merges: list[TopicMerge]


# Sample


def select_sample(windows: list[Window], size: int) -> list[Window]:
    """Up to `size` windows spread evenly over time (message ids grow with time)."""
    ordered = sorted(windows, key=lambda w: (w.first_id, w.last_id))
    if len(ordered) <= size:
        return ordered
    step = len(ordered) / size
    return [ordered[int(i * step)] for i in range(size)]


def render_window(window: Window, messages: dict[int, StoredMessage]) -> str:
    """Window text with pseudonymous authors, shortened to WINDOW_CHARS.

    Messages of a few words say little about a topic and are left out.
    """
    lines = [
        f"{messages[i].author}: {messages[i].text}"
        for i in window.message_ids
        if len(messages[i].text.split()) > FEW_WORDS
    ]
    text = "\n".join(lines)
    if len(text) > WINDOW_CHARS:
        text = text[:WINDOW_CHARS].rstrip() + " [...]"
    return text


# Prompts


def _chat_context(description: str, forum_titles: list[str]) -> str:
    parts = []
    if description:
        parts.append(f"The chat is about: {description}")
    if forum_titles:
        parts.append(
            "The chat is a forum with these sections (a hint about its subjects, "
            "not the topic list itself): " + "; ".join(forum_titles)
        )
    return "\n".join(parts)


def _existing_block(existing: list[TopicSpec]) -> str:
    if not existing:
        return "There is no topic list yet."
    lines = "\n".join(f"- {t.title}: {t.description}".rstrip(": ") for t in existing)
    return f"The current topic list (keep these titles unchanged):\n{lines}"


def _in_language(language: str, fallback: str) -> str:
    """Where titles and descriptions are to be written: the set language, or `fallback`."""
    return f"in {language}" if language else fallback


def portion_request(
    portion: list[str],
    description: str,
    forum_titles: list[str],
    existing: list[TopicSpec],
    language: str = "",
) -> Request:
    instructions = "\n\n".join(
        part
        for part in (
            "You help organise the knowledge of a group chat into topics. Below are "
            "excerpts of consecutive messages from the chat. Propose topics that "
            "would group the practical questions and experiences discussed. A topic "
            "is a short title and a one-line description. Write titles and "
            f"descriptions {_in_language(language, 'in the language of the messages')}. "
            "Do not propose a "
            "catch-all topic such as 'other': it always exists. Prefer topics that "
            "many discussions would fall into.",
            _chat_context(description, forum_titles),
            _existing_block(existing)
            + ("\nPropose only topics that are missing from it." if existing else ""),
        )
        if part
    )
    body = "\n\n".join(f"Excerpt {n}:\n{text}" for n, text in enumerate(portion, start=1))
    return Request(
        instructions=instructions,
        turns=(Turn("user", body),),
        schema=PortionAnswer.model_json_schema(),
        schema_name="topic_proposals",
        max_output_tokens=PORTION_OUTPUT_TOKENS,
    )


def merge_request(  # noqa: PLR0913 - every argument shapes the prompt
    proposals: list[TopicProposal],
    *,
    description: str,
    forum_titles: list[str],
    existing: list[TopicSpec],
    min_topics: int,
    max_topics: int,
    language: str = "",
) -> Request:
    if existing:
        task = (
            f"Propose additions to the current list and merges of current topics that "
            f"overlap, so that the whole list has {min_topics} to {max_topics} topics. "
            "Never rename a current topic except by merging it. In merges, list the "
            "current titles exactly as written."
        )
    else:
        task = (
            f"Merge them into one list of {min_topics} to {max_topics} topics without "
            "duplicates, returned as additions; merges stay empty."
        )
    instructions = "\n\n".join(
        part
        for part in (
            "You help organise the knowledge of a group chat into topics. Several "
            "readers each proposed topics from part of the chat. " + task + " Write "
            f"titles and descriptions {_in_language(language, 'in the language of the proposals')}"
            ". Do not include a "
            "catch-all topic such as 'other': it always exists.",
            _chat_context(description, forum_titles),
            _existing_block(existing),
        )
        if part
    )
    body = json.dumps([p.model_dump() for p in proposals], ensure_ascii=False, indent=1)
    return Request(
        instructions=instructions,
        turns=(Turn("user", f"Proposed topics:\n{body}"),),
        schema=MergeAnswer.model_json_schema(),
        schema_name="topic_list",
        max_output_tokens=MERGE_OUTPUT_TOKENS,
    )


# Stage


@dataclass(frozen=True)
class TopicsResult:
    topics: list[TopicSpec]  # the full proposed list
    added: list[str]
    merged: list[tuple[list[str], str]]  # (current titles, new title)
    sample: int
    portions: int
    estimated_cost: float | None = None  # dry run only


def _hash(*parts: object) -> str:
    data = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _reserved(title: str, misc_title: str) -> bool:
    folded = title.strip().casefold()
    return folded in RESERVED_TITLES or folded == misc_title.casefold()


def propose_topics(  # noqa: PLR0913 - settings of one stage run
    store: Store,
    client: LLMClient,
    *,
    description: str,
    existing: list[TopicSpec],
    misc_title: str,
    language: str = "",
    sample_size: int = DEFAULT_SAMPLE,
    min_topics: int = DEFAULT_MIN_TOPICS,
    max_topics: int = DEFAULT_MAX_TOPICS,
    dry_run: bool = False,
    progress: Progress | None = None,
) -> TopicsResult:
    """Topic proposals from a sample of windows, merged into one list.

    Portions are sent `[llm] concurrency` at a time; their proposals are
    joined in portion order, so the merge request does not depend on which
    portion finished first.
    """
    windows = store.load_windows()
    if not windows:
        raise SarafanError("no windows stored; run `sarafan windows` first")
    messages = {m.message_id: m for m in store.load_messages()}
    forum_titles = [t.title for t in store.load_topics()]
    sample = select_sample(windows, sample_size)
    portions = [sample[i : i + PORTION_WINDOWS] for i in range(0, len(sample), PORTION_WINDOWS)]

    jobs = [
        (
            portion_request(
                [render_window(w, messages) for w in portion],
                description,
                forum_titles,
                existing,
                language,
            ),
            client.key(_hash([w.content_hash for w in portion]), PORTION_PROMPT_VERSION),
        )
        for portion in portions
    ]
    if dry_run:
        estimated = client.estimate_all(jobs)
        # The merge input is not known yet; price it with a generous number
        # of proposals per portion.
        filler = TopicProposal(title="x" * 20, description="x" * 80)
        guess = [filler] * (len(portions) * DRY_RUN_PROPOSALS_PER_PORTION)
        request = merge_request(
            guess,
            description=description,
            forum_titles=forum_titles,
            existing=existing,
            min_topics=min_topics,
            max_topics=max_topics,
            language=language,
        )
        estimated += client.estimate(request, client.key("dry-run", MERGE_PROMPT_VERSION))
        return TopicsResult(existing, [], [], len(sample), len(portions), estimated)

    answers: dict[int, PortionAnswer | LLMError] = {}
    for index, portion_answer in client.ask_all(jobs, PortionAnswer):
        answers[index] = portion_answer
        if progress is not None:
            progress(len(answers), len(jobs), client.summary.cost)
    proposals: list[TopicProposal] = []
    for index in range(len(jobs)):
        found = answers[index]
        if isinstance(found, LLMError):
            raise found  # every other portion is cached; a rerun sends only this one
        proposals += found.topics
    proposals = [p for p in proposals if p.title.strip() and not _reserved(p.title, misc_title)]
    request = merge_request(
        proposals,
        description=description,
        forum_titles=forum_titles,
        existing=existing,
        min_topics=min_topics,
        max_topics=max_topics,
        language=language,
    )
    answer = client.ask(
        request,
        MergeAnswer,
        client.key(_hash([p.model_dump() for p in proposals]), MERGE_PROMPT_VERSION),
    )
    return _apply(answer, existing, misc_title, len(sample), len(portions))


def _apply(
    answer: MergeAnswer, existing: list[TopicSpec], misc_title: str, sample: int, portions: int
) -> TopicsResult:
    """The full list: current topics (merges applied), then additions.

    Current titles are never changed except through a merge naming them
    exactly; reserved and duplicate titles are dropped.
    """
    current = {t.title.casefold(): t for t in existing}
    topics: list[TopicSpec] = []
    seen: set[str] = set()
    merged: list[tuple[list[str], str]] = []
    replaced: dict[str, TopicSpec] = {}

    def add(topic: TopicSpec) -> bool:
        folded = topic.title.strip().casefold()
        if not folded or folded in seen or _reserved(topic.title, misc_title):
            return False
        seen.add(folded)
        topics.append(topic)
        return True

    for merge in answer.merges if existing else []:
        names = [n for n in merge.merged_titles if n.casefold() in current]
        if len(names) < MIN_MERGED:  # fewer would be a rename, which is not allowed
            continue
        if not merge.into.title.strip() or _reserved(merge.into.title, misc_title):
            continue  # merging into the catch-all would drop current topics
        if any(n.casefold() in replaced for n in names):
            continue  # a title already merged once stays where the first merge put it
        into = TopicSpec(title=merge.into.title, description=merge.into.description)
        for name in names:
            replaced[name.casefold()] = into  # the first one keeps its place
        merged.append(([current[n.casefold()].title for n in names], into.title))
    for topic in existing:
        add(replaced.get(topic.title.casefold(), topic))
    added = [
        p.title
        for p in answer.additions
        if add(TopicSpec(title=p.title.strip(), description=p.description.strip()))
    ]
    return TopicsResult(topics, added, merged, sample, portions)


def write_proposal(path: Path, result: TopicsResult) -> None:
    """The proposed list in sarafan.toml syntax, for the owner to copy."""
    doc = tomlkit.document()
    doc.add(tomlkit.comment("Proposed by `sarafan topics`. Copy what you accept into the"))
    doc.add(tomlkit.comment("`topics` list of sarafan.toml; this file is not read by sarafan."))
    for titles, into in result.merged:
        doc.add(tomlkit.comment(f"Merge: {', '.join(titles)} -> {into}"))
    if result.added:
        doc.add(tomlkit.comment(f"New: {', '.join(result.added)}"))
    doc.add("topics", topics_array(result.topics))
    path.write_text(tomlkit.dumps(doc), encoding="utf-8")
