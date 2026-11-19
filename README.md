# Sarafan

Sarafan turns a Telegram group chat export into short, searchable knowledge
cards and publishes them to [open-notebook](https://github.com/lfnovo/open-notebook),
so that years of advice buried in a busy chat can be found by asking a
question.

Large Telegram chats of owners of one car model, one house or one hobby keep
answering the same questions. The answers are there, but spread over
hundreds of thousands of messages, mixed with greetings and arguments, and
Telegram search finds words, not answers. Sarafan has an LLM read the chat in
overlapping windows and write down every question with a substantive answer
(and every standalone experience report) as a card: what was asked, what
people answered, under which conditions, whether others agreed, when, and
links back to the source messages. The cards go to open-notebook as one
document per topic, where they are searched and asked about.

Cards record opinions, not facts. A card says "one participant reported,
two confirmed, one objected" and keeps the dates, because in a chat the
answer of 2021 may be wrong in 2025.

The name comes from "sarafan radio", a Russian idiom for word of mouth.

## What a card looks like

A card has a question, an answer of 1-5 sentences, the conditions it holds
under, the consensus (`agreed`, `disputed` with what the dispute is about,
or `single`), the number of confirmations and objections, the period of the
messages it relies on, links to them, and a topic. In a document it is one
`##` section, short enough to be one search chunk in open-notebook.

An illustration written for this README (not pipeline output):

```markdown
## Which tyre pressure do you keep in summer?
*Example Roadster Club · Tyres and wheels*

2.3 bar at the front and 2.1 at the rear, as on the sticker in the door
frame; with a full load add 0.2 at the rear.

Conditions: summer tyres, factory 16-inch wheels

Agreed. +3/-0, 2024-05-12 — 2024-05-14.
Sources: [1830](https://t.me/c/1000000001/1830), [1834](https://t.me/c/1000000001/1834), [1841](https://t.me/c/1000000001/1841)
```

The quick start below writes real generated documents of the synthetic chat
to `demo/documents/`.

## Pipeline

```
 result.json (Telegram Desktop export)
     │
     ▼
 prefilter ─────► windows ───────────► cards ──────────────► dedup ──────────► publish ──────────► open-notebook
 drop service,    60 consecutive       LLM: question,         LLM: groups       one document per     one source per
 stickers, bots;  messages, overlap    answer, conditions,    cards asking      topic, one card =    topic, vector
 pseudonymise     20, reply threads    consensus, counts;     the same thing    one ## block;        search and ask
 authors          as context           our code adds dates    per topic, one    only changed ones
                                       and links              card per group    are re-uploaded
     │                 │                    │                     │                 │
     └─────────────────┴──────── .sarafan/state.sqlite (per chat) ┴─────────────────┘
```

Every stage runs on its own, stores its result and is idempotent: a rerun on
a newer export only processes what changed, and model answers are cached by
the content of the request, so a repeated run costs nothing. `topics` (the
model proposes a topic list) and the evals sit beside the main line.

## Quick start

No API key and no open-notebook needed. The public eval builds a synthetic
chat (826 messages in Telegram's export format, 80 planted questions and
answers among noise) with the eval settings, runs prefilter, windows, card
extraction and card deduplication with the model answers recorded in
`evals/public_cache.jsonl`, and scores the cards against the planted ground
truth. Publishing to a folder instead of open-notebook then gives the
documents on disk.

```sh
git clone https://github.com/kirillyar/sarafan.git && cd sarafan
uv sync
uv run sarafan eval run --keep demo
uv run sarafan publish demo/result.json --to-dir demo/documents
```

`demo/documents/` now holds five topic documents with 74 cards (88 before
repeated questions were merged), one
markdown file per topic. `demo/` is an ordinary chat folder, but its
`sarafan.toml` has the eval settings (smaller windows, a fixed topic list)
and its cards come from the committed model answers, not from a model.

Look inside, stage by stage (still no key needed):

```sh
uv run sarafan stats demo/result.json       # messages kept and dropped, windows, cards, cost
uv run sarafan windows demo/result.json --evaluate   # do replies land next to their questions?
uv run sarafan cards demo/result.json --replay evals/public_cache.jsonl   # answers from the recording
uv run sarafan review write demo/result.json cards   # a sample of cards with their messages to read
```

The commands of the next sections work on `demo/result.json` as well:
`topics` and `cards` without `--replay` need a key, `publish` without
`--to-dir` and the private eval need open-notebook.

## Requirements

- Python 3.15 and [uv](https://docs.astral.sh/uv/). This is all the quick
  start needs.
- For a real chat: an API key of the LLM provider, `ANTHROPIC_API_KEY`
  (default) or `OPENAI_API_KEY` (OpenAI or any OpenAI-compatible server);
  see `.env.example`.
- To publish: a running [open-notebook](https://github.com/lfnovo/open-notebook)
  (checked against v1.15.1) with a default **embedding model**; a chat model
  is needed for its "ask", not for search. Without it, `publish --to-dir`
  writes the documents to files.

## Results

### Public eval: the synthetic chat

Card extraction on the synthetic chat, scored against its ground truth
without an LLM judge. A card matches a planted fact when it relies on the
fact's answer message (for an experience report, the report itself); a card
citing only the question is noise. The model's answers vary from run to run,
so a prompt version is recorded with three live runs: mean, spread (max
minus min) in brackets. CI replays the first recording and fails on a cache
miss or on a metric worse than recorded.

| Metric (better) | v2 |
|---|---:|
| recall (higher) | 0.996 (0.013) |
| noise (lower) | 0.023 (0.023) |
| consensus_match (higher) | 0.870 (0.024) |
| topic_match (higher) | 0.828 (0.052) |
| merged_per_fact (lower) | 1.071 (0.037) |
| duplicates_in_unit (lower) | 0.000 (0.000) |
| kind_pairs (lower) | 0.000 (0.000) |
| cards_per_unit (lower) | 3.849 (0.032) |
| empty_share_with_facts (lower) | 0.000 (0.000) |
| carded_share_without_facts (lower) | 0.000 (0.000) |
| wrong_language (lower) | 0.000 (0.000) |

Prompt v2, `claude-haiku-5-5`, 3 runs, 80 facts, 31 windows (2 without a fact).

Card deduplication runs on the cards of the same runs and is recorded per
its own prompt version (`evals/dedup_results.json`). The chat plants ten
facts asked again later in other words (two with a contradicting answer, two
experience reports told twice, one question asked three times) and five near
misses that ask something else about the same subject. `repeats_merged`:
pairs of a fact and its repeat that ended in one merged card;
`wrong_merges`: merged cards joining cards of unrelated facts;
`near_merged`: near misses merged with their fact;
`contradictions_disputed`: merged contradicting repeats marked disputed.

| Metric (better) | v1 |
|---|---:|
| repeats_merged (higher) | 0.879 (0.091) |
| wrong_merges (lower) | 0.000 (0.000) |
| near_merged (lower) | 0.000 (0.000) |
| contradictions_disputed (higher) | 1.000 (0.000) |
| over_limit (lower) | 0.000 (0.000) |
| wrong_language (lower) | 0.000 (0.000) |

Dedup prompt v1, `claude-haiku-5-5`, 3 runs, portions of 6 cards (so the
small topics are grouped in pairs of portions); the replay run merged 88
cards into 74.

The synthetic chat is built from templates, so it is easier than a real one:
these numbers catch regressions, they do not promise quality on real chats.

### Private eval: real chats

Real chats never enter the repository and are not named: chat A is a plain
supergroup with 143k messages, chat B a forum with 231k. The owner wrote
questions with short expected answers, asked them of open-notebook vector
search over the chat's published cards and marked each of the top 5 results
by hand.

<!-- PLACEHOLDER (lead): private eval totals after the full run. -->

| Questions found within | Chat A | Chat B |
|---|---:|---:|
| top 1 | _TBD after the full run_ | _TBD_ |
| top 3 | _TBD_ | _TBD_ |
| top 5 | _TBD_ | _TBD_ |
| not found | _TBD_ | _TBD_ |
| questions | _TBD_ | _TBD_ |

### Processing cost

<!-- PLACEHOLDER (lead): numbers of the full run on both chats. -->

| | Chat A | Chat B |
|---|---:|---:|
| messages in the export | 143k | 231k |
| messages kept | _TBD_ | _TBD_ |
| windows | _TBD_ | _TBD_ |
| cards (after merging overlaps) | _TBD_ | _TBD_ |
| cost of card extraction | _TBD_ | _TBD_ |
| cost per thousand messages | _TBD_ | _TBD_ |

Model `claude-haiku-5-5` at low effort. Most of the bill is output tokens:
cards are long structured output, and output costs five times more than
input (see `docs/decisions.md`).

## Running it on a real chat

Export the chat with Telegram Desktop as JSON (text only is enough), put
`result.json` in its own folder and pass its path to every command. One
folder is one chat: `sarafan.toml` and the state in `.sarafan/` live next to
the export, so several chats can be processed in parallel. Every command
checks that the export is the chat `sarafan.toml` was made for.

```sh
uv run sarafan init chat/result.json                    # write chat/sarafan.toml
uv run sarafan prefilter chat/result.json
uv run sarafan stats chat/result.json                   # counts, bot candidates
uv run sarafan windows chat/result.json
uv run --env-file .env sarafan topics chat/result.json  # propose topics, copy them into sarafan.toml
uv run --env-file .env sarafan cards chat/result.json --sample 1%   # look at cost and quality first
uv run --env-file .env sarafan cards chat/result.json --budget 15
uv run --env-file .env sarafan dedup chat/result.json --sample 50   # read the merged cards first
uv run --env-file .env sarafan dedup chat/result.json --budget 3
uv run sarafan publish chat/result.json --limit 3        # a quick first try: the 3 smallest documents
uv run sarafan publish chat/result.json                  # the rest
uv run sarafan eval private run chat/result.json        # after writing chat/eval_questions.toml
```

### `init`

Writes `sarafan.toml`: chat name, id, type and the message link template come
from the export; notebook, description and topics are for you to edit.
`--notebook NAME`, `--description TEXT` set those fields (the notebook
defaults to the chat name); `--from other/sarafan.toml` copies topics,
notebook, description and Misc title from another chat. Message links are
`t.me/c/<id>/<message>` by default, which open only for members of the chat:
pass `--username NAME` for a public chat if readers who are not members
should open them too (a public channel needs it).

### `prefilter` and `stats`

`prefilter` stores the messages of the export and drops service messages,
stickers, GIFs, bot messages and media without text; short messages are
never dropped. Authors are replaced by pseudonyms (`user_17`) in everything
the model sees; the real names stay in the local database. A newer export of
the same chat only adds messages with new ids; edits and deletions of older
messages are ignored. The export has no bot flag: list bot sender ids
(`user123`) in `bots` and run `prefilter` again.

In a forum every message gets its topic. The export marks topics only
through replies, so a post in a topic (a "reply" to the topic itself) is
stored as a post, and a real reply inherits the topic of its parent.
Messages outside any topic are "no topic"; once the forum has started,
messages whose reply chain is broken are "unknown topic".

`stats` shows what every stage did: messages kept and dropped by reason, bot
candidates (display name ending in "bot"), messages per forum topic,
windows, cards, LLM requests, tokens and cost per stage. It is local output
and may show real names.

### `windows`

Cuts the kept messages of each stream (each forum topic is a stream,
everything else one more) into windows of 60 consecutive messages, a new one
every 40 (`window_size`, `window_step`). The reply thread around a window is
attached as context: the targets of its replies (up to two steps up the
chain) and the linked replies to its messages, however late, so a question
sees all its answers; at most 30 per window, nearest in time first. A window
above `window_max_tokens` (12,000) is halved. Windows sit at fixed positions,
so a newer export changes only the last window of a stream. `--evaluate`
stores nothing and reports how many replies find their target in the window
or its context, also with a seeded 10% of reply links hidden, the window
count, the tokens to send and the overlap factor.

`episodes` is the earlier unit, kept as a measured baseline: discussions
assembled by rules (reply chains, a time window, size cuts that keep reply
links together), with its own `--evaluate` and `--sample`; `unit =
"episodes"` in `sarafan.toml` makes `cards` read them. Why windows replaced
them is in `docs/decisions.md`.

### `topics`

The model proposes a topic list from 60 windows spread over time
(`--sample`), read in portions and merged into 15-25 topics (`--min-topics`,
`--max-topics`) in the language of the chat; forum sections are a hint. If
`sarafan.toml` already has topics, only additions and merges are proposed,
so titles stay stable. The command never edits `sarafan.toml`: it prints the
list and writes `topics_proposal.toml`; copy what you accept.

```toml
topics = [
    {title = "Engine", description = "Oil, filters, noises"},
    "Tyres",  # a bare title also works
]
```

A catch-all topic always exists (`misc_title`).

### `cards`

Sends each window to the model, which returns every card it finds or a short
reason why there is none: question, an answer of 1-5 sentences, conditions,
consensus (`agreed`, `disputed` with what the dispute is about, or `single`),
confirmations, objections, and a topic from the list (or `other` with a
suggested one). The model may only use what the messages say, never names
participants and writes in the chat's language; an answer breaking these
rules (a card field of 20 letters or more mostly in another script than
the whole chat, a pseudonym in the text, a field ending in JSON punctuation
left over from the answer, an invalid schema) is sent back
once or twice with the error. A field passes when it is mostly in the
script of the whole chat (counted over all its kept messages) or of its own
window: a window full of Latin model names in a Cyrillic chat still gets
Cyrillic cards, a chat in two languages keeps cards in both, and only a
third script is sent back. `language = "Russian"` in `sarafan.toml` (written
commented out by `init`) names the language in the card and topic prompts
and makes the check strict: only the chat's script passes. Changing it sends
every window again; leaving it empty keeps the prompts as they are. The
wrong-language counts of `cards --sample` and the eval are always against
the chat's script.

The model never writes dates or links: it names the messages it relies on, and Sarafan fills dates
and source links from them.

Every card is anchored at its question message (or the first message of a
report); a card anchored only in the context is dropped, since another
window holds it. When overlapping windows give a card for the same anchor,
the one relying on more messages wins; all candidates stay stored.

- `--sample 1%` takes a seeded random 1% of the windows and prints tokens,
  cost, windows without cards, cards over 400 tokens, cards per window,
  likely duplicates, invalid answers by kind and the projected cost of a
  full run; it writes each window with its cards to
  `.sarafan/cards_sample.txt` for reading (real chat text, local only).
- `--dry-run` estimates the cost without calling the model. `--budget 15` is
  a hard limit: a request starts only while the money spent plus the worst
  case of every request in flight stays within it.
- Requests go `[llm] concurrency` at a time (8), each result is stored as it
  arrives; after a stop (budget, rate limit, Ctrl-C) the same command
  continues, and nothing is paid twice.
- Changed topics, description, model or prompt version send every window
  again; otherwise only new or changed windows are sent.

### `dedup`

Merges cards that say the same thing (the same question asked again months
later, the same report told twice) into one card, so the documents carry
fewer and fuller cards. It works inside each topic, in two steps:

- **Grouping.** The model reads the questions of a topic's cards in date
  order and returns groups of cards asking the same question, in other words
  too; a shared subject is not enough. A topic of up to two portions
  (`[dedup] portion_size`, 400 cards) is one request; a larger one is a
  request per pair of portions, so every two cards of a topic meet once.
  Groups found in different requests are joined; a joined group that no
  single answer held whole, or one above eight cards, is grouped once more
  on its own cards, so two loose answers cannot chain unrelated cards. A
  joined group above 50 cards would be too long a list for that: it falls
  back to the groups the requests returned, and the run says how many did.
  If that second grouping fails, its cards stay as they are, with the
  reason stored, and the rest of the topic is merged; a failed recheck or
  merge is tried again by the next `sarafan dedup` run, and the run says
  how many groups are still failing.
- **Merging.** One request per group shows the full cards. The model writes
  one card per set of cards that really ask the same question and may keep
  any card apart. The answer keeps what the answers agree on and records
  what they disagree on; a later contradicting answer, or any disputed
  card, makes the merged card `disputed`. Sarafan adds up confirmations and
  objections, spans the period and keeps every message id; the merged card
  is a `qa` card if any of its cards is. Its Sources line lists the
  question of every merged card, newest first: as links while the card
  stays one chunk, then as plain message numbers, and `+N more` only as a
  last resort. Merged cards obey the card rules (no names, the chat's
  language) and must fit in one chunk, or they are sent back.

Original cards stay stored; `dedup --reset` forgets every merge and
`publish` uses the originals again. `--reset --topic T` does so for one
topic: `publish` uses its original cards, and keeps the merges of the other
topics, until the next `sarafan dedup` groups it again. A topic's merges are
current while its cards, the model, the portion size, the chat name and the
link template are those they were made from; `publish` uses them then and refuses while some topic's are
missing or out of date (`--partial` publishes those topics unmerged). A
merged card that mentions a participant is not published; its cards are,
each judged on its own.

- `--sample 50` groups every topic but merges only a seeded 50 groups and
  writes them with their cards to `.sarafan/dedup_sample.txt` (real chat
  text, local only); a later full run merges the rest.
- `--topic T` groups and merges only that topic and leaves the others as
  they are; a later run without it continues with the rest. With
  `--sample` it tries one topic for cents.
- `--dry-run`, `--budget`, `[llm] concurrency` and resuming work as in
  `cards`. The dry run prices grouping exactly and merging from the groups
  already known; for topics not grouped yet it assumes a fifth of the cards
  repeat. Rechecks are not in the estimate.
- The output gives per topic the cards before and after, the groups and
  how many cards were merged into how many, and what the merge step made of
  the groups (for the sample too): merged whole, split, kept apart, and how
  many grouped cards it left apart.
- `--compare 400,100 --topic T` groups one topic at two portion sizes and
  merges each size's groups, nothing stored but the answers. It prints, as
  counts only, the groups, grouped cards and card pairs of each size, the
  pairs each found that the other missed (how much recall a long list
  costs the model), the largest joined group grouped again in one request,
  the merge step's verdicts and the cards before and after for each, and
  how many merged pairs the two sizes share.

### Manual review

What the numbers cannot check, the owner checks by hand. `review write`
draws a seeded random sample (50 by default) and writes it to
`.sarafan/review_<kind>.txt`; write `y` or `n` after each `mark` line, then
`review totals` prints the counts.

```sh
uv run sarafan review write chat/result.json cards    # faithful? noise?
uv run sarafan review write chat/result.json losses   # windows without cards: anything lost?
uv run sarafan review write chat/result.json merges   # cards merged from overlapping windows: wrongly?
uv run sarafan review totals chat/result.json cards
```

### `publish`

Builds one markdown document per topic and uploads each as a text source to
open-notebook, into the notebook named in `sarafan.toml` (created if
missing; several chats may share one).

- A document is titled `<chat name> — <topic>`. Topics with fewer than
  `topic_min_cards` cards (10) and cards of `other` go into one
  `<chat name> — Misc`; a topic above `topic_max_cards` (300) is split by
  year.
- Each card is one `##` section under 400 tokens, which open-notebook keeps
  as one search chunk; it repeats the chat name and topic, because the
  document title reaches no chunk. Similar questions stand next to each
  other, newest first. A card ends with its consensus (`Agreed. +3/-0`:
  confirmations and objections), its period and its sources: the question
  and the next four messages as links, any others as plain message numbers.
  Whether a card fits in one chunk is counted exactly with open-notebook's
  own tokenizer (`o200k_base`, via `tiktoken`, which downloads it once on
  first use). If it cannot be loaded, an upper bound that is never below the
  real count takes over: cards are then trimmed far more than needed and
  most are reported over the limit, so run once with network access.
  `publish` and `stats` say which counter was used.
- What open-notebook gets starts with the first card: every search chunk is
  a card. Files written with `--to-dir` also have a YAML frontmatter
  (chat, topic, period, card count) and a `#` title.
- open-notebook cannot change a source's text, so a changed document is
  uploaded as a new source, and the old one is deleted only after the new
  one is embedded. Unchanged documents are left alone. Sarafan deletes only
  sources it recorded creating, never anything else in the notebook.
- A large chat gives a hundred documents or more, and embedding them may
  run into the embedding provider's daily quota. `--only TEXT` publishes
  only documents whose title contains the text (any case), `--limit N` at
  most N changed documents per run, smallest first;
  `[publish] documents_per_run` in `sarafan.toml` sets that limit for every
  run to open-notebook. Everything outside the selection stays exactly as
  it is, and the next run continues with what is left. Sources of documents
  that no longer exist are deleted only by a run after which every current
  document is published, so a renamed topic never vanishes before its new
  document is up.
- When open-notebook reports a failed embedding, or one takes longer than
  `[publish] embed_timeout` (900 seconds; `--timeout`), the run starts no
  further document, keeps what is published, and says how many documents
  are done and left; run the same command later. This is how a quota or
  rate limit shows, whichever the provider. A source still being embedded
  is left to open-notebook and its document is not uploaded again
  meanwhile; a later run takes it if it ended up fully embedded, and deletes
  it otherwise.
- `publish` refuses while some windows have no cards for the current topics
  and model (`--partial` publishes anyway): a partial set would shrink the
  documents and delete topics that look empty.
- After `sarafan dedup`, merged cards stand in for the cards they were
  merged from, in every topic whose merges are current; `publish` refuses
  while some topic's are missing or out of date (`--partial` publishes those
  topics unmerged). Without any dedup results it publishes the cards as
  they are and says so.
- Cards that mention a known participant (a username or a full display
  name) are left out and listed by id; `publish_mentions = true` publishes
  them.
- `publish_authors = true` adds to every card a line naming the people whose
  messages it relies on, each with the number of their first message in the
  card (linked in the Sources line), the one who asked (or reported) first:
  `People: Jane Doe (asked, 1830), John Roe (1834)`. When the line would
  take a card over one search chunk, the last names give way to `+N more`,
  and when not even the asker fits it is left out; `publish` reports how
  many lines were shortened or left out. A card already over the limit gets
  no line, so it grows no further.
  The names come from the local database at publish time; the model never
  sees them and nothing is extracted again. The export has display names
  only, no usernames.
- `publish_mentions` and `publish_authors` are off by default because the
  documents may be embedded or stored by third-party services (the
  embedding provider of open-notebook, for one).
- `--to-dir DIR` writes the documents to files instead; each chat keeps its
  own manifest there, and Sarafan never overwrites or deletes a file it did
  not write.
- open-notebook is at `http://localhost:5055` unless `--url` or
  `OPEN_NOTEBOOK_URL` says otherwise; a password goes in
  `OPEN_NOTEBOOK_PASSWORD`. `uv run sarafan notebook-check` checks the whole
  flow on a live instance with one invented document in a new notebook and
  deletes both.

### Private eval

Write questions with short expected answers to `eval_questions.toml` next to
the export (`--questions` for another file):

```toml
[[questions]]
question = "Which oil goes into the engine?"
expected = "5W-30, about four litres with the filter"
```

```sh
uv run sarafan eval private run chat/result.json      # search, write .sarafan/eval_private.txt
uv run sarafan eval private totals chat/result.json   # store and count the marks
```

`run` asks open-notebook vector search, in the chat's notebook only, for the
top 5 chunks of every question and writes them to `.sarafan/eval_private.txt`
(real chat text, local only). Write `y` or `n` after each `mark found:` line:
does this result give the expected answer? `totals` stores the marks in
`.sarafan/eval_private_marks.json` and prints how many questions were found
within the top 1, 3 and 5 results and how many were not found. A mark
belongs to the question, its expected answer and the text of the result, so
the next `run` fills it in wherever that result comes back and only new
results need marking. A question counts as found within top k when a result
among the k nearest is marked `y`; while an unmarked result could still
change that, it is counted as waiting for marks. No LLM judges the results.

### LLM settings

`topics` and `cards` use the `[llm]` table of `sarafan.toml`:

```toml
[llm]
provider = "anthropic"        # or "openai" (also any OpenAI-compatible server)
model = "claude-haiku-5-5"
# base_url = "http://localhost:8080/v1"   # openai provider only
effort = "low"                # Anthropic thinking depth
concurrency = 8               # requests in flight at once

[llm.prices]                  # USD per million tokens, for cost accounting
input = 0.1
output = 0.5
cache_read = 0.01
cache_write = 0.125
```

Keys come only from `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`; update the prices
when you change the model. Every answer is validated against a schema on our
side and cached in `.sarafan/` by the content of the request, prompt version
and model. Network errors and rate limits are retried with backoff; the
shared part of each prompt is sent for provider-side prompt caching.
`uv run sarafan llm-check` sends one tiny request twice (a fraction of a
cent) and shows whether prompt caching works.

## How the work was organised

The project was built by a [Claude Code](https://claude.com/claude-code)
agent team with a human owner. The lead agent agrees each task with the
owner and assigns it; `developer` implements it as small commits; `reviewer`
reviews the whole batch with a fresh context, runs the checks and sends
findings straight back to the developer until nothing blocking is left; only
then the lead pushes. Agent definitions are in
[`.claude/agents/`](.claude/agents/), project rules for all of them in
[`CLAUDE.md`](CLAUDE.md).

- [`TODO.md`](TODO.md) is the plan: every task with its state and the commit
  range it landed in.
- [`docs/decisions.md`](docs/decisions.md) is the journal of turns the
  project took, with the numbers behind each: why rule-based episodes gave
  way to model-read windows, why one eval recording is not a measurement,
  what the publishing review found.
- [`docs/open-notebook-api.md`](docs/open-notebook-api.md) and
  [`docs/telegram-export-format.md`](docs/telegram-export-format.md) are the
  references the code relies on, each fact marked as observed live or read
  from source code.

Real chats were used for measurements on the owner's machine only; their
text never entered the repository, tests or review messages. Tests, examples
and the public eval use the synthetic chat.

## Limitations

- **Repeated cards.** `dedup` merges questions asked again, but how many
  repeats it finds in a topic of a thousand cards is not measured by the
  synthetic eval, whose topics hold twenty; `dedup --compare` shows what
  smaller portions would find on a real topic.
- **Opinions with dates, not truth.** A card is what participants said;
  nothing marks an answer as outdated except its date.
- **Text only.** Photos, voice messages and files are not read; the model
  sees a marker such as `[photo]` and the message's text.
- **The synthetic eval is easy.** It is built from templates and catches
  regressions; quality on real chats is measured by the private eval and
  manual samples, which depend on the owner's marking.
- **Cost grows with output.** Every window is read in full and cards are
  long structured output; a chat of 150-250k messages is projected at about
  $9-11 with the default model (`docs/decisions.md`).
- **Tested on Russian chats.** The language check compares scripts, so it
  catches English in a Russian chat, not, say, French in a German one.
- **Names.** The model sees pseudonyms and cards naming a known participant
  are held back, but a participant mentioned by a nickname the export does
  not know can reach a card.
- **Whole documents.** open-notebook cannot change a source's text, so a
  document with one changed card is re-uploaded and re-embedded as a whole.
- Telegram Desktop JSON exports only; no Telegram API client, no channels,
  no schedule: runs are started by hand.

## Development

```sh
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
uv run sarafan eval run                    # public eval, replay, as in CI
```

The synthetic chat comes from a deterministic generator: a Telegram-format
export about a fictional car, with 80 planted facts hidden among greetings,
off-topic talk, arguments, unanswered questions, stickers, photos, bot posts
and service messages; conversations interleave and some replies have no
reply link. Hard cases: two questions by one person in one conversation, an
answer refuted much later, a report whose author answers a follow-up
question, a long stretch without any fact. For deduplication, some questions
are asked again later in other words (a few with a contradicting answer) and
some ask something else about the same subject. `--forum` makes it a forum.

```sh
uv run python -m sarafan.synth --seed 42 --out demo2
```

`ground_truth.json` lists every planted fact with the ids of its question,
answer, confirmation and objection messages, and the role of every message.
The chat text is Russian, like the target chats; it lives in
`src/sarafan/synth/templates_ru.toml`, which with the recorded model answers
(`evals/public_cache.jsonl`) are the only files allowed to contain Russian.

Recording a new prompt version and comparing versions:

```sh
uv run --env-file .env sarafan eval run --live --save   # three live runs, mean and spread
uv run sarafan eval diff 2 3               # a change within the spread is marked as noise
uv run sarafan eval table                  # the Markdown table above
uv run sarafan eval table --dedup          # the same for dedup prompt versions
```

A recording saves the card and the dedup results together, each under its
own prompt version.

## License

[MIT](LICENSE)
