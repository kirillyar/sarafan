"""Deterministic synthetic Telegram export with planted knowledge.

The chat is about a fictional car. Known questions and answers (facts) are
hidden among noise: greetings, off-topic talk, arguments, unanswered
questions, stickers, photos, bot posts and service messages. Conversations
are interleaved, and some replies have no reply link. Hard cases: a second
question asked in the same conversation, an answer refuted much later, and
an experience report whose author answers a follow-up question (one qa card
expected), and a quiet stretch of off-topic talk with no fact in it (windows
over it should give no card). For card deduplication, some facts are asked
again in the second half of the chat with other words (repeats, a few with a
contradicting answer), and some ask something else about the same subject as
an earlier fact (near misses, never to be merged). No LLM is involved: text
comes from the templates in `templates_ru.toml`, so the same seed always gives
the same bytes. The format follows docs/telegram-export-format.md.
"""

import datetime as dt
import json
import random
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

CHAT_ID = 1000000001
LOCAL_OFFSET = dt.timedelta(hours=3)  # the "exporter" machine's time zone
START = dt.datetime(2024, 1, 10, 9, 0, tzinfo=dt.UTC)
MAX_ACTIVE_THREADS = 3

# Probabilities that shape the chat.
P_ANSWER_LINKED = 0.7  # an answer carries a reply link to its question
P_REACTION_LINKED = 0.5  # a confirmation or objection links to the answer
P_CHAT_LINKED = 0.6  # a message in an off-topic chat or argument links back
P_THANKS = 0.6  # the asker says thanks
P_MENTION = 0.2  # a reply starts with a mention of the person answered
P_LONG_PAUSE = 0.05  # hours pass before the next message
P_EDITED = 0.15  # a knowledge message was edited
P_REACTIONS = 0.7  # an answer got emoji reactions
P_GENERAL = 0.2  # forum mode: a fact is discussed in General, not its topic
LATE_OBJECTION_GAP = (40, 80)  # messages between an answer and its late refutation

Role = Literal[
    "question",
    "answer",
    "report",  # an experience report that a follow-up question asks about
    "confirmation",
    "objection",
    "thanks",
    "greeting",
    "offtopic",
    "argument",
    "sticker",
    "photo",
    "bot",
    "service",
    "unanswered",  # a question nobody answers, and its bump
]

# How a fact is planted; the evals report recall per case.
Case = Literal["plain", "second_question", "refuted_later", "follow_up"]


# Templates


class FactTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    topic: str
    kind: Literal["qa", "experience"]
    consensus: Literal["agreed", "disputed", "single"]
    question: list[str] = []
    answer: list[str]
    objections: list[str] = []
    dispute: str = ""
    confirmations: list[str] = []  # fact-specific; the generic list otherwise
    # Asked by the same person later in the conversation of that fact.
    follows: str = ""
    # The objections come much later, outside the conversation: the answer
    # is refuted after the talk has moved on.
    late_objections: bool = False
    # A "qa" fact that starts as an experience report: the reporter answers a
    # follow-up question about it. One qa card is expected, not two.
    report: list[str] = []
    # The same question as this earlier fact, asked again much later in
    # another conversation; `contradicts`: with an answer that contradicts it.
    repeats: str = ""
    contradicts: bool = False
    # The same subject as this earlier fact, but a different question.
    near: str = ""

    @property
    def case(self) -> Case:
        if self.follows:
            return "second_question"
        if self.late_objections:
            return "refuted_later"
        if self.report:
            return "follow_up"
        return "plain"

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if (self.kind == "qa") != bool(self.question):
            raise ValueError(f"{self.id}: a qa fact needs questions, an experience none")
        if self.report and self.kind != "qa":
            raise ValueError(f"{self.id}: a report with a follow-up question is a qa fact")
        if self.late_objections and not self.objections:
            raise ValueError(f"{self.id}: late_objections without objections")
        if self.contradicts and not self.repeats:
            raise ValueError(f"{self.id}: contradicts without repeats")
        if self.repeats and (self.near or self.follows):
            raise ValueError(f"{self.id}: a repeat is neither a near miss nor a follow-up")
        return self


class Templates(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chat_name: str
    bot_name: str
    first_names: list[str]
    last_names: list[str]
    confirmations: list[str]
    thanks: list[str]
    greetings: list[str]
    offtopic: list[list[str]]
    # Off-topic chains told together in one stretch, far from any fact.
    quiet: list[list[str]]
    arguments: list[list[str]]
    unanswered: list[list[str]]  # a question and maybe a bump, never answered
    facts: list[FactTemplate]
    shared_anchor_facts: tuple[FactTemplate, FactTemplate]
    # Forum mode: topic key (a fact topic, or "offtopic") -> topic title.
    forum_topics: dict[str, str]

    @model_validator(mode="after")
    def _check_forum_topics(self) -> Self:
        # A typo would silently move a fact to General in forum mode.
        missing = {f.topic for f in self.facts} - set(self.forum_topics)
        if missing or "offtopic" not in self.forum_topics:
            raise ValueError(f"forum_topics lacks {sorted(missing) or ['offtopic']}")
        earlier: dict[str, FactTemplate] = {}
        for fact in self.facts:
            base = earlier.get(fact.follows) if fact.follows else None
            if fact.follows and (base is None or base.kind != "qa" or base.case != "plain"):
                raise ValueError(f"{fact.id}: follows must name an earlier plain qa fact")
            for name in ("repeats", "near"):
                other = earlier.get(getattr(fact, name)) if getattr(fact, name) else None
                if getattr(fact, name) and (
                    other is None
                    or other.topic != fact.topic
                    or other.repeats
                    or other.follows
                    or (name == "repeats" and other.kind != fact.kind)
                ):
                    raise ValueError(
                        f"{fact.id}: {name} must name an earlier fact of the same topic that "
                        "is no repeat or follow-up"
                        + (" and of the same kind" if name == "repeats" else "")
                    )
            earlier[fact.id] = fact
        return self


def load_templates() -> Templates:
    text = resources.files("sarafan.synth").joinpath("templates_ru.toml").read_text("utf-8")
    return Templates.model_validate(tomllib.loads(text))


# Ground truth


class PlantedFact(BaseModel):
    """Where one fact landed in the generated chat."""

    fact_id: str
    topic: str
    kind: Literal["qa", "experience"]
    consensus: Literal["agreed", "disputed", "single"]
    case: Case = "plain"
    question: str | None
    answer: str
    dispute: str | None
    question_message_id: int | None
    answer_message_id: int
    report_message_id: int | None = None  # follow_up only
    confirmation_message_ids: list[int]
    objection_message_ids: list[int]
    message_ids: list[int] = []  # every message of the fact, thanks included
    repeat_of: str | None = None  # the fact this one asks again
    contradicts: bool = False  # a repeat whose answer contradicts the original
    near_of: str | None = None  # the fact this one is a near miss of

    @property
    def key_message_ids(self) -> set[int]:
        """The messages a card about this fact must rely on (one is enough).

        The answer, or the report itself; a card citing only the question
        does not find the fact.
        """
        ids = {self.answer_message_id, self.report_message_id}
        return {i for i in ids if i is not None}


class MessageRole(BaseModel):
    """One message: its role, its conversation and what it really answers.

    `thread_id` groups the messages of one conversation (a fact, an off-topic
    chat, an argument, or a single noise message). `reply_to` is the true
    parent whether or not the export carries the reply link; `reply_linked`
    says whether it does.
    """

    message_id: int
    role: Role
    fact_id: str | None = None
    thread_id: int
    reply_to: int | None = None
    reply_linked: bool
    topic_id: int | None = None  # forum mode only; None is General


class ForumTopic(BaseModel):
    topic_id: int  # id of the topic_created service message
    key: str
    title: str


class GroundTruth(BaseModel):
    """Planted facts and the role of every message.

    `topics` and `MessageRole.topic_id` exist only in forum mode; without it
    they are left out of the JSON, so the default output does not change.
    """

    seed: int
    chat_id: int
    facts: list[PlantedFact]
    messages: list[MessageRole]
    topics: list[ForumTopic] = []


# Generation


@dataclass(frozen=True)
class Person:
    user_id: int
    name: str | None  # None: deleted account

    @property
    def from_id(self) -> str:
        return f"user{self.user_id}"


@dataclass
class Planned:
    """A message before ids and dates are assigned."""

    role: Role
    author: Person
    text: str = ""
    fact_id: str | None = None
    reply_to: Planned | None = None
    reply_linked: bool = True
    extra: dict[str, Any] = field(default_factory=dict)
    message_id: int = 0
    thread_id: int = 0
    topic: Planned | None = None  # forum mode: its topic_created message


@dataclass
class Generator:
    seed: int
    templates: Templates
    forum: bool = False
    rng: random.Random = field(init=False)
    people: list[Person] = field(init=False)
    bot: Person = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.people = self._make_people(30)
        self.bot = Person(user_id=7000000001, name=self.templates.bot_name)

    def _make_people(self, count: int) -> list[Person]:
        names = [
            f"{first} {last}"
            for first in self.templates.first_names
            for last in self.templates.last_names
        ]
        chosen = self.rng.sample(names, count)
        ids = self.rng.sample(range(1_000_000_000, 2_000_000_000), count)
        people = [Person(user_id=i, name=n) for i, n in zip(ids, chosen, strict=True)]
        for index in self.rng.sample(range(count), 3):
            people[index] = Person(user_id=people[index].user_id, name=None)
        return people

    def _pick(self, options: list[str]) -> str:
        return self.rng.choice(options)

    def _others(self, *exclude: Person) -> list[Person]:
        return [p for p in self.people if p not in exclude]

    # Threads: each is a list of planned messages in their own order.

    def fact_thread(
        self, fact: FactTemplate, asker: Person | None = None
    ) -> tuple[list[Planned], Person, list[Planned]]:
        """The fact's conversation, its asker, and objections that come much later."""
        expert, chosen = self.rng.sample(self.people if asker is None else self._others(asker), 2)
        asker = asker or chosen
        thread: list[Planned] = []
        report = None
        if fact.report:
            report = Planned("report", expert, self._pick(fact.report), fact.id)
            thread.append(report)
        question = None
        if fact.kind == "qa":
            question = Planned(
                "question",
                asker,
                self._pick(fact.question),
                fact.id,
                reply_to=report,
                reply_linked=report is not None and self.rng.random() < P_ANSWER_LINKED,
            )
            thread.append(question)
        answer = Planned(
            "answer",
            expert,
            self._pick(fact.answer),
            fact.id,
            reply_to=question,
            reply_linked=question is not None and self.rng.random() < P_ANSWER_LINKED,
        )
        thread.append(answer)
        confirming = self.rng.randint(1, 3) if fact.consensus != "single" else 0
        # Different people confirm and object, never the expert or the asker.
        reactors = self.rng.sample(self._others(expert, asker), confirming + len(fact.objections))
        for person in reactors[:confirming]:
            thread.append(self._reply("confirmation", person, answer, fact))
        late: list[Planned] = []
        for person, text in zip(reactors[confirming:], fact.objections, strict=True):
            objection = self._reply("objection", person, answer, fact, text)
            if fact.late_objections:
                objection.reply_linked = True  # the only way to tell what it refutes
                late.append(objection)
            else:
                thread.append(objection)
        if question is not None and self.rng.random() < P_THANKS:
            thanks = Planned("thanks", asker, self._pick(self.templates.thanks), fact.id)
            thanks.reply_to, thanks.reply_linked = answer, False
            thread.append(thanks)
        return thread, asker, late

    def _reply(
        self,
        role: Role,
        person: Person,
        target: Planned,
        fact: FactTemplate,
        text: str | None = None,
    ) -> Planned:
        reply = Planned(
            role,
            person,
            text
            if text is not None
            else self._pick(fact.confirmations or self.templates.confirmations),
            fact.id,
            reply_to=target,
            reply_linked=self.rng.random() < P_REACTION_LINKED,
        )
        if target.author.name and self.rng.random() < P_MENTION:
            reply.extra["mention"] = target.author
        return reply

    def chain_thread(self, role: Role, lines: list[str]) -> list[Planned]:
        """Lines said in turn by two or three people, each replying to the last."""
        speakers = self.rng.sample(self.people, self.rng.randint(2, 3))
        thread: list[Planned] = []
        for index, text in enumerate(lines):
            previous = thread[-1] if thread else None
            thread.append(
                Planned(
                    role,
                    speakers[index % len(speakers)],
                    text,
                    reply_to=previous,
                    reply_linked=previous is not None and self.rng.random() < P_CHAT_LINKED,
                )
            )
        return thread

    def single_noise(self) -> list[Planned]:
        person = self.rng.choice(self.people)
        kind = self.rng.choice(["greeting", "sticker", "photo", "bot", "join"])
        if kind == "greeting":
            return [Planned("greeting", person, self._pick(self.templates.greetings))]
        if kind == "sticker":
            emoji = self.rng.choice(["👍", "😂", "🔥", "🤔"])
            return [Planned("sticker", person, extra={"sticker": emoji})]
        if kind == "photo":
            return [Planned("photo", person, extra={"photo": True})]
        if kind == "bot":
            return [Planned("bot", self.bot, "https://example.org/strizh", extra={"bot": True})]
        return [Planned("service", person, extra={"action": "join_group_by_link"})]

    def plan(self) -> list[Planned]:
        threads: list[list[Planned]] = []
        conversations: dict[str, tuple[list[Planned], Person]] = {}
        late: list[Planned] = []
        for fact in self.templates.facts:
            base = conversations.get(fact.follows) if fact.follows else None
            thread, asker, refutations = self.fact_thread(fact, base[1] if base else None)
            late += refutations
            if base is not None:
                base[0].extend(thread)  # the same asker goes on in the same conversation
            else:
                threads.append(thread)
                conversations[fact.id] = (thread, asker)
        threads += [self.chain_thread("offtopic", lines) for lines in self.templates.offtopic]
        threads += [self.chain_thread("argument", lines) for lines in self.templates.arguments]
        threads += [self.chain_thread("unanswered", lines) for lines in self.templates.unanswered]
        threads += [self.single_noise() for _ in range(len(self.templates.facts) * 5)]
        self.rng.shuffle(threads)
        threads = self._repeats_later(threads)
        quiet = [self.chain_thread("offtopic", lines) for lines in self.templates.quiet]
        self.rng.shuffle(quiet)
        for thread_id, thread in enumerate(threads + quiet):
            for message in thread:
                message.thread_id = thread_id
        if not self.forum:
            return self._interleave(threads, late, quiet)
        # Forum mode draws extra random numbers only here, after everything
        # the default mode draws, and puts the topics first.
        everything = threads + quiet
        topics = self._place_in_topics(everything, first_thread_id=len(everything) + 1)
        return topics + self._interleave(threads, late, quiet)

    def _repeats_later(self, threads: list[list[Planned]]) -> list[list[Planned]]:
        """Originals of repeated facts in the first half of the chat, repeats in the second.

        The halves are mixed apart (see _interleave), so a repeat always comes
        after its original, with the quiet stretch between them.
        """
        repeats = {f.id for f in self.templates.facts if f.repeats}
        originals = {f.repeats for f in self.templates.facts if f.repeats}
        first = [t for t in threads if t[0].fact_id in originals]
        second = [t for t in threads if t[0].fact_id in repeats]
        rest = [t for t in threads if t[0].fact_id not in originals | repeats]
        room = len(threads) // 2 - len(first)
        if room < 0:
            raise ValueError("too many repeated facts to keep their originals in the first half")
        first += rest[:room]
        second += rest[room:]
        self.rng.shuffle(first)
        self.rng.shuffle(second)
        return first + second

    def _place_in_topics(self, threads: list[list[Planned]], first_thread_id: int) -> list[Planned]:
        admin = self.people[0]
        topics: dict[str, Planned] = {}
        for offset, (key, title) in enumerate(self.templates.forum_topics.items()):
            created = Planned("service", admin, extra={"action": "topic_created", "title": title})
            created.thread_id = first_thread_id + offset
            created.extra["key"] = key
            topics[key] = created
        choices: list[Planned | None] = [*topics.values(), None]
        for thread in threads:
            first = thread[0]
            topic: Planned | None
            if first.role == "service":
                topic = None  # joins happen outside topics
            elif first.fact_id is not None:
                fact = next(f for f in self.templates.facts if f.id == first.fact_id)
                in_general = self.rng.random() < P_GENERAL
                topic = None if in_general else topics.get(fact.topic)
            elif first.role in ("offtopic", "argument"):
                topic = topics.get("offtopic")
            else:
                topic = self.rng.choice(choices)
            for message in thread:
                message.topic = topic
        return list(topics.values())

    def _interleave(
        self, threads: list[list[Planned]], late: list[Planned], quiet: list[list[Planned]]
    ) -> list[Planned]:
        # Two halves mixed apart, so the quiet stretch can go between them
        # without cutting a conversation in two.
        middle = len(threads) // 2
        result = self._mix(threads[:middle])
        second = self._mix(threads[middle:])
        result += second
        # Late refutations: well after their answer, in its conversation and topic.
        for objection in late:
            answer = objection.reply_to
            assert answer is not None
            objection.thread_id, objection.topic = answer.thread_id, answer.topic
            at = result.index(answer) + self.rng.randint(*LATE_OBJECTION_GAP)
            result.insert(min(at, len(result)), objection)
        # The quiet stretch, after the late refutations so none lands in it.
        at = result.index(second[0])
        result[at:at] = self._mix(quiet)
        # Pin one answer near the end, as admins do with useful messages.
        answers = [m for m in result if m.role == "answer"]
        admin = self.people[0]
        pinned = self.rng.choice(answers)
        pin = Planned("service", admin, extra={"action": "pin_message", "pin": pinned})
        pin.thread_id = len(threads) + len(quiet)
        result.append(pin)
        return result

    def _mix(self, threads: list[list[Planned]]) -> list[Planned]:
        """Threads interleaved, a few active at a time, each in its own order."""
        pending = list(threads)
        active: list[list[Planned]] = []
        result: list[Planned] = []
        while pending or active:
            while pending and len(active) < MAX_ACTIVE_THREADS:
                active.append(pending.pop())
            thread = self.rng.choice(active)
            result.append(thread.pop(0))
            if not thread:
                active.remove(thread)
        return result


# Rendering


def _local(moment: dt.datetime) -> str:
    return (moment + LOCAL_OFFSET).replace(tzinfo=None).isoformat()


def _unix(moment: dt.datetime) -> str:
    return str(int(moment.timestamp()))


def _text_fields(message: Planned) -> dict[str, Any]:
    """`text` and `text_entities` in the shapes Telegram writes."""
    parts: list[dict[str, Any]] = []
    mention = message.extra.get("mention")
    if isinstance(mention, Person) and mention.name:
        parts.append({"type": "mention_name", "text": mention.name, "user_id": mention.user_id})
        parts.append({"type": "plain", "text": ", "})
    if message.role == "bot":
        parts.append({"type": "link", "text": message.text})
    elif message.text:
        parts.append({"type": "plain", "text": message.text})
    if all(p["type"] == "plain" for p in parts):
        return {"text": "".join(p["text"] for p in parts), "text_entities": parts}
    text = [p["text"] if p["type"] == "plain" else p for p in parts]
    return {"text": text, "text_entities": parts}


def _reactions(rng: random.Random, people: list[Person], when: dt.datetime) -> list[Any]:
    count = rng.randint(1, 6)
    recent = [
        {"from": p.name, "from_id": p.from_id, "date": _local(when + dt.timedelta(minutes=5))}
        for p in rng.sample(people, min(count, 3))
    ]
    return [{"type": "emoji", "count": count, "emoji": "👍", "recent": recent}]


def render(generator: Generator, plan: list[Planned]) -> list[dict[str, Any]]:
    rng = generator.rng
    moment = START
    messages: list[dict[str, Any]] = []
    for index, planned in enumerate(plan, start=1):
        planned.message_id = index
        moment += dt.timedelta(minutes=rng.randint(1, 40))
        if rng.random() < P_LONG_PAUSE:
            moment += dt.timedelta(hours=rng.randint(6, 30))
        base: dict[str, Any] = {
            "id": index,
            "type": "service" if planned.role == "service" else "message",
            "date": _local(moment),
            "date_unixtime": _unix(moment),
        }
        if planned.role == "service":
            messages.append(base | _service_fields(planned))
            continue
        author = planned.author
        message = base | {"from": author.name, "from_id": author.from_id}
        if planned.reply_to is not None and planned.reply_linked:
            message["reply_to_message_id"] = planned.reply_to.message_id
        elif planned.topic is not None:
            # A post in a topic "replies" to the topic_created message.
            message["reply_to_message_id"] = planned.topic.message_id
        if "sticker" in planned.extra:
            message |= {
                "file": "(File not included. Change data exporting settings to download.)",
                "file_name": "sticker.webp",
                "file_size": 20480,
                "thumbnail": "(File not included. Change data exporting settings to download.)",
                "thumbnail_file_size": 4096,
                "media_type": "sticker",
                "sticker_emoji": planned.extra["sticker"],
                "mime_type": "image/webp",
                "width": 512,
                "height": 512,
            }
        if "photo" in planned.extra:
            message |= {
                "photo": "(File not included. Change data exporting settings to download.)",
                "photo_file_size": 102400,
                "width": 1280,
                "height": 960,
            }
        if "bot" in planned.extra:
            message["inline_bot_buttons"] = [[{"type": "url", "text": "Open", "data": "x"}]]
        message |= _text_fields(planned)
        if planned.role in ("question", "answer", "confirmation") and rng.random() < P_EDITED:
            edited = moment + dt.timedelta(minutes=rng.randint(1, 10))
            message |= {"edited": _local(edited), "edited_unixtime": _unix(edited)}
        if planned.role == "answer" and planned.fact_id and rng.random() < P_REACTIONS:
            message["reactions"] = _reactions(rng, generator.people, moment)
        messages.append(message)
    return messages


def _service_fields(planned: Planned) -> dict[str, Any]:
    action = planned.extra["action"]
    fields: dict[str, Any] = {
        "actor": planned.author.name,
        "actor_id": planned.author.from_id,
        "action": action,
    }
    if action == "join_group_by_link":
        fields["inviter"] = "Group"
    if action == "pin_message":
        fields["message_id"] = planned.extra["pin"].message_id
    if action == "topic_created":
        fields["title"] = planned.extra["title"]
    return fields | {"text": "", "text_entities": []}


def ground_truth(seed: int, plan: list[Planned], templates: Templates) -> GroundTruth:
    facts = []
    for template in templates.facts:
        mine = [m for m in plan if m.fact_id == template.id]
        answer = next(m for m in mine if m.role == "answer")
        question = answer.reply_to
        report = next((m for m in mine if m.role == "report"), None)
        facts.append(
            PlantedFact(
                fact_id=template.id,
                topic=template.topic,
                kind=template.kind,
                consensus=template.consensus,
                case=template.case,
                question=question.text if question else None,
                answer=answer.text,
                dispute=template.dispute or None,
                question_message_id=question.message_id if question else None,
                answer_message_id=answer.message_id,
                report_message_id=report.message_id if report else None,
                confirmation_message_ids=[m.message_id for m in mine if m.role == "confirmation"],
                objection_message_ids=[m.message_id for m in mine if m.role == "objection"],
                message_ids=sorted(
                    {m.message_id for m in mine} | ({question.message_id} if question else set())
                ),
                repeat_of=template.repeats or None,
                contradicts=template.contradicts,
                near_of=template.near or None,
            )
        )
    roles = [
        MessageRole(
            message_id=m.message_id,
            role=m.role,
            fact_id=m.fact_id,
            thread_id=m.thread_id,
            reply_to=m.reply_to.message_id if m.reply_to else None,
            reply_linked=m.reply_to is not None and m.reply_linked,
            topic_id=m.topic.message_id if m.topic else None,
        )
        for m in plan
    ]
    topics = [
        ForumTopic(topic_id=m.message_id, key=m.extra["key"], title=m.extra["title"])
        for m in plan
        if m.extra.get("action") == "topic_created"
    ]
    return GroundTruth(seed=seed, chat_id=CHAT_ID, facts=facts, messages=roles, topics=topics)


def generate(
    seed: int, *, forum: bool = False, shared_anchor: bool = False
) -> tuple[dict[str, Any], GroundTruth]:
    """The export as a JSON-ready dict and its ground truth.

    With `forum`, the chat is a forum: topics are created first, posts in a
    topic carry the topic marker, real replies keep their parent, and some
    messages stay in General.
    """
    templates = load_templates()
    generator = Generator(seed, templates, forum=forum)
    plan = generator.plan()
    if shared_anchor:
        first, second = templates.shared_anchor_facts
        asker, expert, other = generator.people[:3]
        thread = max(m.thread_id for m in plan) + 1
        question = Planned(
            "question",
            asker,
            f"{first.question[0]} {second.question[0]}",
            first.id,
            thread_id=thread,
        )
        plan += [
            question,
            Planned("answer", expert, first.answer[0], first.id, question, thread_id=thread),
            Planned("answer", other, second.answer[0], second.id, question, thread_id=thread),
        ]
        templates = templates.model_copy(update={"facts": [*templates.facts, first, second]})
    messages = render(generator, plan)
    export = {
        "name": templates.chat_name,
        "type": "private_supergroup",
        "id": CHAT_ID,
        "messages": messages,
    }
    return export, ground_truth(seed, plan, templates)


def write(
    seed: int, out: Path, *, forum: bool = False, shared_anchor: bool = False
) -> tuple[Path, Path]:
    """Write `result.json` and `ground_truth.json` into `out`."""
    export, truth = generate(seed, forum=forum, shared_anchor=shared_anchor)
    out.mkdir(parents=True, exist_ok=True)
    export_path = out / "result.json"
    truth_path = out / "ground_truth.json"
    export_path.write_text(json.dumps(export, ensure_ascii=False, indent=1) + "\n", "utf-8")
    # Without forum mode the topic fields are omitted, keeping the output stable.
    exclude: dict[str, Any] | None = (
        None if forum else {"topics": True, "messages": {"__all__": {"topic_id"}}}
    )
    truth_path.write_text(truth.model_dump_json(indent=2, exclude=exclude) + "\n", "utf-8")
    return export_path, truth_path
