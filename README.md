# Sarafan

Sarafan turns a Telegram chat export (`result.json`) into short, searchable
knowledge documents and uploads them to
[open-notebook](https://github.com/lfnovo/open-notebook).

The name comes from "sarafan radio", a Russian idiom for word of mouth.

## Pipeline

```
result.json
    │
    ▼
prefilter ──► episode assembly ──► LLM card extraction ──► document build and publish
(drop noise)  (question + replies)  (opinions with dates,      (one source per topic
                                     links and counts)           in open-notebook)
```

Each stage runs on its own and is idempotent. Cards record opinions, not
facts: they keep dates, links to source messages, and how many people
confirmed or objected.

## Requirements

- Python 3.15 and [uv](https://docs.astral.sh/uv/).
- A running [open-notebook](https://github.com/lfnovo/open-notebook)
  instance. It is a required dependency: Sarafan uploads its documents
  there. open-notebook must have an **embedding model** and a **chat model**
  configured, otherwise uploaded documents are not searchable.
- An API key for the LLM provider used for card extraction (see
  `.env.example`).

## Usage

One chat is one folder: put the export (`result.json`) in its own folder and
run every command with its path.

```sh
uv sync
uv run sarafan init path/to/chat/result.json
```

`init` writes `sarafan.toml` next to the export: chat name, id, type and the
message link template are taken from the export; notebook, description and
topics are for you to edit. Options:

- `--notebook NAME`, `--description TEXT`: set those fields (the notebook
  defaults to the chat name);
- `--from other/sarafan.toml`: copy topics, notebook, description and Misc
  title from another chat;
- `--username NAME`: required for public chats, whose message links use the
  username.

Pipeline state lives in `.sarafan/` in the same folder, so several chats can
be processed in parallel. Every command checks that the export is the chat
`sarafan.toml` was made for.

```sh
uv run sarafan prefilter path/to/chat/result.json
uv run sarafan stats path/to/chat/result.json
```

`prefilter` stores the messages of the export and drops service messages,
stickers, GIFs, bot messages and media without text. Short messages are
never dropped. Message authors are replaced by pseudonyms (`user_17`); the
real names stay in the local database. Running it again on a newer export of
the same chat only adds messages with new ids; edits and deletions of older
messages are ignored. The export has no bot flag: list bot sender ids
(`user123`) in `bots` in `sarafan.toml` and run `prefilter` again.

In a forum chat every message is assigned its topic. The export only marks
topics through replies, so a post in a topic (a "reply" to the topic itself)
is stored as a post, not a reply, and a real reply inherits the topic of its
parent. Messages outside any topic (General, or history from before the
forum) are "no topic"; once the forum has started, messages whose reply
chain is broken are "unknown topic".

`stats` shows how many messages came in, were kept and were dropped, by
reason. It also lists bot candidates: senders whose display name ends in
"bot" and who are not in `bots` yet, with their ids, and the message counts
per forum topic. This output is local and may show real names and topic
titles. It also reports episodes: their count, size distribution and the
share of single-message episodes.

```sh
uv run sarafan episodes path/to/chat/result.json
uv run sarafan episodes path/to/chat/result.json --sample 50
```

`episodes` groups the kept messages into discussions without an LLM. A reply
joins the episode of the message it answers, however late (also through
dropped messages such as a sticker reply). A message without a reply link
joins the episode where its author wrote within the last
`episode_window_minutes` (30 by default), otherwise the most recently active
episode within that window, otherwise it starts a new one. Forum topics are
never mixed; messages with an unknown topic only follow their reply chain.
Episodes longer than `episode_max_messages` (40) are cut at their largest
pause that no reply link crosses, so a late reply stays with the message it
answers; only when every pause is crossed is the largest one cut anyway. Each run recomputes all episodes but writes only those that changed;
a changed episode gets a new content hash and loses its cards, so they are
extracted again.

Joining without a reply link can be bounded in `sarafan.toml`:
`episode_join_window_minutes` gives rule 3 (most recently active episode) a
shorter window than rule 2 (same author), and `episode_close_after_messages`
/ `episode_close_after_minutes` close an episode to unlinked messages once it
is that long; linked replies still join it. By default an episode closes
after 20 messages; the other two are off.
`--evaluate` measures the current settings without storing anything: it
hides the reply link of a seeded 10% of replies and reports how many of them
still land in their target's episode, how many visible replies a size cut
separated from their target, the episode count and sizes, and the largest
episode before the cut.

`--sample 50` writes 50 random episodes with their text to
`.sarafan/episodes_sample.txt` for review; the file holds real chat text and
stays local.

```sh
uv run sarafan windows path/to/chat/result.json
uv run sarafan windows path/to/chat/result.json --evaluate
```

`windows` cuts the kept messages into overlapping windows, the unit the
card model reads: 60 consecutive messages of a stream (each forum topic is a
stream, everything else is one more), a new window every 40 messages
(`window_size`, `window_step`). The reply thread around a window is attached
as context: the targets of its replies (up to two steps up the chain) and
the linked replies to its messages, however late, so a question sees all its
answers; at most 30 per window, nearest in time first. A window above `window_max_tokens` (12,000,
estimated) is halved. Windows sit at fixed positions, so a newer export
changes only the last window of a stream and adds new ones. Episodes stay
available as a measured baseline, but later stages read windows.
`--evaluate` stores nothing and reports how many replies find their target
in the window or its context, how many still have it inside the window when
their reply link is hidden, the window count, the tokens to send and the
overlap factor.

```sh
uv run sarafan topics path/to/chat/result.json --dry-run
uv run sarafan topics path/to/chat/result.json
```

`topics` asks the model to propose a topic list from 60 windows spread over
time (`--sample`), read in portions and then merged into 15-25 topics
(`--min-topics`, `--max-topics`), titled in the language of the chat. Forum
sections are given as a hint. If `sarafan.toml` already has topics, only
additions and merges are proposed, so titles stay stable. The command never
edits `sarafan.toml`: it prints the list and writes it to
`topics_proposal.toml` next to it; copy what you accept into `topics`. A
topic is a title with a one-line description:

```toml
topics = [
    {title = "Engine", description = "Oil, filters, noises"},
    "Tyres",  # a bare title also works
]
```

A catch-all topic is never proposed; it always exists (`misc_title`).
`--dry-run` estimates the cost without calling the model. `--budget 0.50` is
a hard limit: a request starts only while the money spent plus the worst
case of every request in flight (and of this one) stays within it, so the
run stops a little before the budget, keeping finished answers.

```sh
uv run sarafan cards path/to/chat/result.json --sample 1% --dry-run
uv run sarafan cards path/to/chat/result.json --sample 1%
uv run sarafan cards path/to/chat/result.json
```

`cards` sends each window (or each episode, with `unit = "episodes"` in
`sarafan.toml`) to the model, which returns every card it finds or a short
reason why there is none. A card is a question with a substantive answer, or
a standalone experience report: question, answer of 1-5 sentences,
conditions, consensus (`agreed`, `disputed` with what the dispute is about,
or `single`), confirmations and objections, and a topic from the list (or
`other` with a suggested new topic). The model may only use what the
messages say, never names participants, and writes in the chat's language:
a card field of 20 letters or more that is mostly in another script than the
messages is sent back to the model as invalid. Each piece of content gives
one card (a report with a follow-up question answered by its author is one
`qa` card).
It never writes dates or links: it names the messages it relies on, and
Sarafan fills dates and source links from them.

Every card is anchored at its question message (or the first message of an
experience report); a card whose anchor is only context is dropped, since
another window holds it. When overlapping windows give a card for the same
anchor, the one relying on more messages wins, ties going to the earlier
window; all candidates stay stored. Results are kept per window and prompt
version, so a rerun only sends new or changed windows (and retries failed
ones); a new prompt version starts afresh. Changed topics, chat description,
model or the way a window is rendered for the model also send every window
again, so after adding a topic to
`sarafan.toml` a rerun sorts the cards into it; until a window is sent
again, its old cards are left out of the merged set.

`--sample 1%` takes a seeded random 1% of the windows (`--seed`), prints
tokens, cost, the share of windows without cards, cards over 400 tokens,
cards per window, card fields still in another script, pairs of cards of one
window relying on mostly the same messages (likely duplicates), invalid
answers by kind and the projected cost of a full run, and writes each window with its cards or
reason to `.sarafan/cards_sample.txt` for review (real chat text, local
only). Rerunning the same sample sends nothing new and reports and writes
the stored results again. Windows are sent `[llm] concurrency` at a time (8 by default),
each result is stored as it arrives, and a progress line goes to stderr;
after a stop (budget, a rate limit that outlasts the SDK's retries, Ctrl-C)
the same command continues where it stopped. A stop waits for the requests
already sent and keeps their answers, so nothing is paid twice; a second
Ctrl-C quits without waiting. `stats` shows the card totals.

Manual samples check what the numbers cannot: `review write` draws a seeded
random sample (50 by default, `--size`, `--seed`) of the current cards and
writes it to `.sarafan/review_<kind>.txt` (real chat text, local only). Each
item ends with `mark` lines; write `y` or `n` after each colon, then
`review totals` prints the counts. An existing sample is replaced only with
`--force`, since it may hold marks.

```sh
uv run sarafan review write path/to/chat/result.json cards    # faithful? noise?
uv run sarafan review write path/to/chat/result.json losses   # windows without cards: anything lost?
uv run sarafan review write path/to/chat/result.json merges   # cards merged from overlapping windows: wrongly?
uv run sarafan review totals path/to/chat/result.json cards
```

`publish` turns the current cards into one markdown document per topic and
uploads each as a text source to open-notebook, into the notebook named in
`sarafan.toml` (created if missing; several chats may share one).

```sh
uv run sarafan publish path/to/chat/result.json                  # to open-notebook
uv run sarafan publish path/to/chat/result.json --to-dir docs/   # to files instead
```

- A document is titled `<chat name> — <topic>`. Topics with fewer than
  `topic_min_cards` cards (10) and cards of `other` go into one
  `<chat name> — Misc` document (`misc_title`); a topic above
  `topic_max_cards` (300) is split by year.
- Each card is one `##` section under 400 tokens, which open-notebook keeps
  as one search chunk; it repeats the chat name and topic, and links its
  source messages with the current `link_template`. Similar questions stand
  next to each other, newest first.
- Only documents whose content changed are uploaded again. A new source
  replaces the old one only after open-notebook has embedded it; sources of
  documents that no longer exist are deleted. `sarafan` deletes only sources
  it created itself (their ids are kept in `.sarafan/`), never anything else
  in the notebook.
- With `--to-dir`, several chats can share one folder: each keeps its own
  manifest (`.sarafan-documents-<chat id>.json`), and `sarafan` never
  overwrites or deletes a file it did not write for that chat.
- open-notebook is at `http://localhost:5055` unless `--url` or
  `OPEN_NOTEBOOK_URL` says otherwise; a password goes in
  `OPEN_NOTEBOOK_PASSWORD`. Publishing stops if open-notebook has no
  embedding model and warns if it has no chat model.
- `publish` refuses to run while some windows have no cards for the current
  topics, model and messages (run `cards` first): publishing a subset would
  shrink the documents and delete topics left empty. `--partial` publishes
  anyway. Windows whose extraction failed are only a warning.
- Cards whose text mentions a known participant (a username, with or
  without `@`, or a display name of two or more words) are left out of the
  documents and listed by id in a warning and in `stats`, to check by hand;
  `publish_mentions = true` in `sarafan.toml` publishes them.

The private eval checks what a reader of a real chat finds: write questions
with short expected answers to `eval_questions.toml` next to the export
(`--questions` for another file), publish, then:

```toml
[[questions]]
question = "Which oil goes into the engine?"
expected = "5W-30, about four litres with the filter"
```

```sh
uv run sarafan eval private run path/to/chat/result.json      # search, write .sarafan/eval_private.txt
uv run sarafan eval private totals path/to/chat/result.json   # count the marks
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
change that, the question is counted as waiting for marks. No LLM judges the
results.

`uv run sarafan notebook-check` checks the whole flow against a live
open-notebook: it uploads one tiny invented document to a new notebook,
waits for its embeddings, and deletes both.

## LLM settings

The LLM stages (`topics`, `cards`) use the `[llm]` table of `sarafan.toml`:

```toml
[llm]
provider = "anthropic"        # or "openai" (also any OpenAI-compatible server)
model = "claude-haiku-5-5"
# base_url = "http://localhost:8080/v1"   # openai provider only
effort = "low"                # Anthropic thinking depth
concurrency = 8               # requests in flight at once (1 sends one at a time)

[llm.prices]                  # USD per million tokens, for cost accounting
input = 0.1
output = 0.5
cache_read = 0.01
cache_write = 0.125
```

Keys come only from `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`. Update the prices
when you change the model. Every answer is validated against a schema on our
side (an invalid one is retried twice with the error in the prompt) and cached
in `.sarafan/` by content hash, prompt version and model, so a repeated run
costs nothing. Network errors and rate limits are retried with backoff. The
shared part of each prompt is sent for provider-side prompt caching. `sarafan
stats` shows requests, tokens (including cache reads and writes) and cost per
stage, and the invalid answers per stage by the kind of the validation error.

To check the settings and the key against the real provider, run
`uv run sarafan llm-check [path/to/result.json]`: it sends one tiny request
twice (a fraction of a cent) and prints the tokens, cache reads and cost of
each call. A cache read on the second call shows prompt caching works.

## Development

```sh
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

### Synthetic demo chat

Real chats never go into the repository. For tests, demos and evals, a
generator builds a Telegram-format export about a fictional car, with known
questions and answers (65 facts) hidden among greetings, off-topic talk,
arguments, unanswered questions, stickers, photos, bot posts and service
messages; conversations interleave and some replies have no reply link.
Hard cases: a second question by the same person in the same conversation,
an answer refuted much later, an experience report whose author answers
a follow-up question (one card expected), and a long stretch of off-topic
talk without any fact (no card expected from windows over it). It uses
templates, not an LLM, so the same seed always gives the same files:

```sh
uv run python -m sarafan.synth --seed 42 --out demo
uv run sarafan init demo/result.json
uv run sarafan prefilter demo/result.json
```

`demo/ground_truth.json` lists every planted fact (topic, kind, consensus,
hard case) with the ids of its question, answer, report, confirmation and
objection messages,
and the role of every message (its conversation and the message it really
answers, linked or not). The tests measure episode assembly on this chat:
how often a question and its answer share an episode, and how many episodes
mix conversations. With `--forum` the chat is a forum: topics
are created first, posts in a topic carry the topic marker, real replies
keep their parent, some messages stay in General, and the ground truth adds
the topic of every message. The chat text is Russian, like the target
chats; it lives in `src/sarafan/synth/templates_ru.toml`. That file and the
recorded model answers on this chat (`evals/public_cache.jsonl`) are the
only files in the repository allowed to contain Russian.

### Evals

`sarafan eval run` builds the synthetic chat (seed 42) in a temporary
folder with smaller windows (24 messages, step 16), extracts cards and
scores them against the ground truth; no LLM judges the cards. A card
matches a fact when it relies on the fact's answer message (for an
experience report, the report itself); a card citing only the question is
noise. The model answers come from `evals/public_cache.jsonl`, so the run
is free and needs no key; CI runs it and fails on a missing answer or on a
metric worse than the one recorded for the current prompt version in
`evals/public_results.json`.

The model answers differ from run to run, so recording a prompt version
(`--live --save`) takes three live runs (`--runs`): the first is committed
for replay and is the bar CI checks, and all of them give each metric's mean
and spread (max minus min). `eval diff` compares means and marks a change no
larger than the spread of either version as `within spread`: noise, not a
difference between the prompts. A metric missing from some of the runs (a
share of nothing there) gets no mean and is shown as incomplete.

```sh
uv run sarafan eval run                    # replay and check against the record
uv run --env-file .env sarafan eval run --live --save   # after a prompt change: record three runs
uv run sarafan eval diff 2 3               # mean metrics of two prompt versions side by side
uv run sarafan eval table                  # all versions as the Markdown table below
```

Metrics: recall (facts that got a card; per hard case in the results
file), noise (cards matching no fact; per message role in the results
file), consensus and topic match (of the first card per found fact),
merged cards per found fact, duplicates within a window (extra cards on a
fact already matched there) and qa/experience pairs on one fact, cards per
window, the share of windows holding a fact's answer (or report) that gave
no card and of windows without one that gave a card, and card fields in another script
than their window. A share of nothing (no cards, no found fact, no quiet
window) is left out rather than read as perfect, and a check against a
record that has it fails.

Mean over the recorded runs, spread in brackets:

| Metric (better) | v2 |
|---|---:|
| recall (higher) | 0.995 (0.015) |
| noise (lower) | 0.090 (0.014) |
| consensus_match (higher) | 0.845 (0.031) |
| topic_match (higher) | 0.820 (0.062) |
| merged_per_fact (lower) | 1.036 (0.015) |
| duplicates_in_unit (lower) | 0.004 (0.011) |
| kind_pairs (lower) | 0.000 (0.000) |
| cards_per_unit (lower) | 3.568 (0.148) |
| empty_share_with_facts (lower) | 0.000 (0.000) |
| carded_share_without_facts (lower) | 0.000 (0.000) |
| wrong_language (lower) | 0.000 (0.000) |

Prompt v2, `claude-haiku-5-5`, 3 runs, 65 facts, 27 windows (2 without a fact).
