# TODO

The plan of the project and its state. Each task is one batch of commits and
one review; the commit range of a finished task is given next to it.

How the work is organised: a Claude Code agent team. The lead agrees each
task with the owner and assigns it; `developer` implements it; `reviewer`
checks the whole batch, runs the checks and sends findings straight back to
the developer until nothing blocking is left. Agent definitions are in
[`.claude/agents/`](.claude/agents/). Why the plan changed along the way is in
[`docs/decisions.md`](docs/decisions.md).

Real chats used for testing never enter the repository. They are referred to
as chat A (plain supergroup, 143k messages) and chat B (forum, 231k messages).

## Done

- [x] **1. Telegram export format reference** — `docs/telegram-export-format.md`,
  written from a streaming pass over a real export; examples invented.
  `08bd279`, `366de12`, `486a012`
- [x] **2. open-notebook API reference** — `docs/open-notebook-api.md`: upload,
  chunking, search, re-publishing, verified against a live instance.
  `2d1d890`, `6fe3fd5`
- [x] **3. Project scaffold** — `uv`, Python 3.15, Typer CLI, ruff, mypy
  `--strict`, pytest with coverage, GitHub Actions. `cb723c0..163b168`
- [x] **4. Workspace and storage** — `sarafan init`, `sarafan.toml` next to the
  export, SQLite state with `user_version` migrations. `486a012..e2dfcb1`
- [x] **5. Streaming parser and text normalisation** — `ijson`, flat text,
  media markers, pseudonyms for authors and mentions, bank cards masked.
  `545d3c7..2dc7dfd`
- [x] **6. Prefilter, statistics, incremental runs** — drops service messages,
  stickers, GIFs, bots, media without text; atomic batches; `sarafan stats`.
  `2dc7dfd..bbcb2de`
- [x] **7. Synthetic chat generator** — deterministic Telegram-format export
  with planted facts, noise and a machine-readable ground truth.
  `a317134..85e2bee`
- [x] **Forum topics** (unplanned) — research of a forum export, then topic
  resolution for every message through reply chains, `rich_message` text.
  `7abc9fe..8b9c87e`, `85e2bee..46f2a3e`
- [x] **8. Episode assembly** — reply chains, time window, forum topic as a
  hard boundary, size cut that keeps reply links together. `d4395c2..b5e200b`
- [x] **Episode tuning** (unplanned) — hold-out metric on hidden reply links,
  settings that bound unlinked joining, defaults chosen from a grid on real
  exports. `b5e200b..7064163`
- [x] **9. LLM layer** — one interface, `anthropic` and `openai` adapters,
  schema validation with retries, prompt caching, response cache, cost
  accounting, budget, dry run, replay mode, `sarafan llm-check`.
  `ce0fd1b..6019762`

## Change of approach: windows instead of episodes

Episode assembly guesses conversation boundaries with rules. On a busy chat
without topics the guess is poor: a reply without a link finds its question
in 55% of cases, and the owner's review of a 50-episode sample showed piles
of unrelated questions in one episode. The measured cost of the model is low
(the whole text of a chat is a few million tokens), so the model now gets
overlapping windows of consecutive messages and sorts out who answers whom
itself. Episodes stay in the code as the measured baseline.

## To do

### 10. `sarafan topics`

- [x] The model proposes a topic list (short title and a one-line description
  each) from a sample of episodes. The list is printed and written to a file
  next to `sarafan.toml`; the command never edits `sarafan.toml`, the owner
  copies what they accept.
- [x] Sample: 300 episodes by default (option), spread evenly over time;
  single-message episodes of a few words are left out; texts carry
  pseudonyms.
- [x] The sample is processed in portions, then one request merges the
  proposals into a list without duplicates. Target count is an option,
  default 15-25. `other` is never proposed, it always exists implicitly.
- [x] If `sarafan.toml` already has topics, the model gets them and proposes
  only additions and merges, so titles stay stable between runs.
- [x] Forum topic titles are passed to the model as a hint about the chat's
  sections; they are not used as the list itself.
- [x] Topic titles are in the language of the chat.

### 10a. Windows

- [x] `sarafan windows` cuts kept messages into overlapping windows and stores
  them; no LLM. Windows are built per stream: each forum topic is a stream,
  messages without a topic (and with an unknown one) form one more.
- [x] A window is 60 consecutive messages of a stream, the next one starts 40
  messages later (overlap 20); both values in `sarafan.toml`. Windows are
  anchored at fixed positions from the start of the stream, so a newer export
  changes only the last window of a stream and adds new ones.
- [x] Context is the reply thread in both directions. For a window message
  whose reply target lies outside the window, the target is attached
  (following the chain up to two steps). Linked replies to window messages
  that lie outside the window are attached too, however late, so a question
  sees all its linked answers. At most 30 context messages per window,
  nearest in time first; dropped messages are skipped; context messages are
  marked as such.
- [x] A window over the token limit (setting, default 12,000 input tokens) is
  split in half, recursively.
- [x] Stored per window: stream, first and last message id, message ids,
  context message ids, content hash (texts, reply links, context) as the LLM
  cache key.
- [x] `sarafan windows --evaluate` (counts only, stores nothing): share of
  linked replies whose target is in the same window or its context; the same
  with the links of a seeded 10% of replies hidden (target must be inside the
  window itself); window count, total tokens to send, overlap factor. On the
  synthetic chat: share of facts whose question and answer share a window.
- [x] `sarafan topics` samples windows instead of episodes.
- [x] `sarafan stats` shows window counts; the episodes stage stays available
  but is no longer required by later stages.
- [x] Report the `--evaluate` numbers for both real chats next to the episode
  numbers.

### 11. Card prompt and 1% sample

- [x] The unit the model reads is a setting in `sarafan.toml`:
  `unit = "windows"` (default) or `"episodes"`. Both are an ordered list of
  messages with optional context and a content hash. The 1% sample was run
  with both units on both real chats; the owner chose windows for both.
- [x] `sarafan cards`: the model gets one window and returns every card it
  finds in it, or an empty list with a short reason. Useful content is a
  question with a substantive answer, or a standalone experience report.
  Empty results are stored with their reason.
- [x] Every card has an anchor: the message with the question (or the first
  message of an experience report). The model emits a card only when its
  anchor is a window message, not a context message.
- [x] Cards from overlapping windows with the same anchor are merged into
  one: the card relying on more messages wins, ties go to the earlier
  window. The choice is deterministic and both candidates stay in the
  database for review.
- [x] Hard rules of the prompt: only what is said in the window, no model
  knowledge; disagreements are recorded, not smoothed over; no names or
  pseudonyms in a card ("one participant reported", "two confirmed"); text
  in the language of the chat; answer of 1-5 sentences, whole card under 400
  tokens (one card = one search chunk in open-notebook).
- [x] Topic is chosen from the config list, or `other` with a suggested new
  topic.
- [x] Card fields: `card_id` (chat + anchor message id), `kind` (`qa` / `experience`), `question`, `answer`, `conditions`,
  `consensus` (`agreed` / `disputed` / `single` + what the dispute is about),
  `confirmations`, `objections`, `date_from`, `date_to`, `message_ids`,
  `source_links`, `topic`.
- [x] The model never writes dates, ids or links: it names the window
  message numbers it relies on, and our code fills dates and links from them.
- [x] Cards over 400 tokens are not cut; they are counted in stats and the
  prompt is tuned if they exceed a few percent.
- [x] Prompt version is a number in code; a new version does not reuse the
  cache of the old one.
- [x] `sarafan cards --sample 1%`: seeded random 1% of windows; prints
  windows, input and output tokens, cost, `skip` share, cards over 400
  tokens and the projected cost of a full run. Writes "window -> cards or
  reason" pairs to a file in `.sarafan/` for the owner; real text,
  local only.

### 11a. Card prompt fix (after task 19, from the real 1% samples)

- [x] Answers in the wrong language (a tenth to a fifth of cards had a
  mostly Latin `answer` in a non-Latin chat): fix the prompt (no English
  phrasing examples) and add a validation check like the one for names. A
  text field whose dominant script differs from the unit's script fails
  validation and is retried; a field counts only with at least 20 letters,
  more than half of them in the other script (brand names and codes stay
  allowed). The eval uses the same function.
- [x] The kind of a validation failure (language, names, dispute, schema) is
  recorded with the `invalid` call: migration v10, existing rows kept.
- [x] `cards --sample` also prints wrong-language cards per field, cards per
  window, and pairs of cards from one unit whose message sets overlap by
  Jaccard >= 0.5.
- [x] One window gave the same content as both `experience` and `qa`; volume
  was 8.5 cards per window with no empty window. Owner's review of the
  prompt v2 sample: the volume is fine as it is, the card definition stays.
  Repeated cards are handled later by a separate stage (15. Card
  deduplication).
- [x] After the full run on chat B (630 `card_language` retries, one window
  in eight): the language check and hint use the dominant script of the
  whole chat, not of the window, so a window full of Latin model names and
  codes cannot make a card in the chat's language invalid. Windows whose
  own script differed from the chat's are sent again once. A field mostly
  in the window's own script passes too (chats in two languages); only a
  third script fails. An optional `language` setting names the language in
  the prompt and makes the check strict against the chat's script.

### 12. Evals

Part A, after card extraction:

- [x] Extend the synthetic generator to 60-80 facts with hard cases: two
  questions in one conversation, an answer refuted later, a question without
  an answer (no card expected).
- [x] Public set: the whole pipeline on the synthetic chat. Metrics against
  the ground truth: recall (facts that got a card), noise (cards matching no
  fact), consensus match, topic match. A card matches a fact when it relies
  on the fact's messages; no LLM judge for now.
- [x] Runs in CI in replay mode from the committed cache; CI fails on a cache
  miss and when metrics drop below the values recorded in the repo.
- [x] Results table in README. Results are stored per prompt version and a
  command prints the difference between two versions.
- [x] Card metrics, stored per prompt version, in `synth/evaluate.py`:
  wrong-language cards (per field); duplicates within a unit (extra cards
  matching an already matched fact, qa/experience pairs counted apart) and
  merged cards per matched fact; cards per window, empty share, empty share
  on windows without any fact message, noise cards by the role of the
  messages they rely on.
- [x] Evals run with a smaller window size in their config, so the synthetic
  chat has enough windows for per-window numbers. Facts were spread so
  evenly that no window missed all of them, so the chat also has a quiet
  off-topic stretch: 2 of its 27 windows have no fact message.
- [x] Generator hard case: an experience report with a follow-up question
  answered by the reporter (expected: exactly one `qa` card).
- [x] ~~"No card expected" threads per category of the owner's card
  definition.~~ Dropped with the card-definition decision (the definition
  stays, so there are no categories). Leaks are reported instead as noise
  cards by the ground-truth role of the messages they rely on (unanswered,
  off-topic, argument, greeting, thanks...), in `eval run` and the results
  file.
- [x] A card matches a fact only by its answer message (or the report
  itself); a question-only card is noise. A share of nothing is left out,
  not read as perfect. Recording a prompt version takes three live runs:
  the first is the committed replay, all give per-metric mean and spread,
  and `eval diff` marks changes within the spread.
- [x] Manual samples: 50 cards (faithfulness, noise), 50 windows without cards
  (losses), 50 merged duplicates (wrong merges). A command writes each
  sample to `.sarafan/`, the owner marks it, the command prints the totals.

Part B, after publishing:

- [x] Private set: 20-30 questions on a real chat with short expected
  answers, written by the owner and kept next to the export. A command runs
  them through open-notebook search over the published documents and shows
  the top results; the owner marks each as found or not, marks are stored
  and reused while the results are unchanged. Only final numbers go to
  README. (`sarafan eval private run` / `totals`; a mark is kept per
  question, expected answer and result text.)
- [ ] The owner writes the questions for both real chats.

### 13. open-notebook client, documents, publishing

- [x] `httpx` client; tests on recorded responses with `respx`; a live check
  is a separate local command, not part of CI (`sarafan notebook-check`).
- [x] Preflight in `sarafan publish`: stop with a clear message if
  open-notebook is unreachable or has no embedding model; warn if no chat
  model.
- [x] One notebook per subject. Notebook names are not unique in
  open-notebook and there is no lookup by name: list all notebooks, match by
  name on the client, create only if absent, fail if several match.
- [x] Upload with `POST /api/sources/json` (`type: "text"`, `notebooks: [id]`,
  `async_processing: true`); embedding must be requested explicitly. A
  source is ready only when `GET /api/sources/{id}` shows
  `embedded_chunks > 0`. Upload with `embed: false` and start embedding with
  `POST /api/embed` (returns a command id, so embedding failure is
  detectable); verified live, no fallback needed: embedding waits for
  processing, and a permanent failure completes with `success: false`.
- [x] One source per topic, titled `<chat name> — <topic>`; markdown with
  YAML frontmatter (source, chat, topic, period, cards, generated_at);
  newest first. Uploads to open-notebook carry only the cards (the
  frontmatter was a search chunk of its own); files keep the frontmatter.
- [x] Chunking rules of open-notebook (see `docs/open-notebook-api.md`): one
  card is exactly one `##` block; no `###` and no line starting with `# `
  inside a card (escape or strip); each card repeats chat name and topic in
  one short line, because the document title reaches only the first chunk.
- [x] Source links in documents are rebuilt from the cards' `message_ids`
  and the current `link_template`: stored card candidates keep the links of
  extraction time, and a changed template does not extract them again.
- [x] Similar questions are placed next to each other, each keeping its own
  `##` block.
- [x] Topics with fewer than 10 cards go into one merged document; a topic
  above 300 cards is split by year. Both values are in `sarafan.toml`.
- [x] Re-publishing creates the new source, waits for its embeddings, and
  only then deletes the old one by the stored `source_id`. Only documents
  whose content hash changed are re-published.
- [x] Sources of documents that no longer exist (renamed topic, topic moved
  to the merged document) are deleted, but only those created by `sarafan`
  according to the stored ids. Other sources in the notebook are never
  touched.
- [x] A file publisher (documents to disk) behind the same interface; it
  deletes only files listed in its own manifest.
- [x] Published sources are stored by id with their notebook and state
  (schema v11): a source is recorded as pending before sarafan waits for
  it, so an interrupted run's source is deleted by the next run. Cards
  naming a participant (`user_N`) are left out of documents.
- [x] After the full run on chat B (104 documents, 21 MB, an embedding
  provider with a daily quota): `publish --only TEXT` and `--limit N`
  (smallest first; `[publish] documents_per_run`) publish part of the
  documents and leave everything else as it is; a failed or stalled
  embedding stops the run, keeps what is done and says what is left
  (`[publish] embed_timeout`).
- [x] `publish_authors` (off by default): every card names the people it
  relies on, linked to their messages, resolved locally at publish time.

### 14. Full run and README

- [x] Private evals (task 12, part B).
- [ ] Both real chats in full: dry-run estimate, the owner confirms the
  projected cost and the budget limit, then the run, publishing, private
  evals and manual samples.
- [ ] README: what the project does and why, pipeline diagram; one-command
  quick start on the synthetic chat (replay mode, documents on disk, no API
  key, no open-notebook); requirements; public evals table; final numbers of
  private evals; processing cost (messages, episodes, cards, price per chat
  and per thousand messages); limitations. Written; the private eval and
  cost tables hold marked placeholders until the full runs.
- [x] MIT license file.
- [ ] Optional, last: a short terminal recording of the demo.

### 15. Card deduplication

Moved ahead of the full upload: the owner's embedding quota makes the card
count the cost of publishing.

- [x] `sarafan dedup`, a stage between `cards` and `publish`, finds cards
  saying the same thing (the same question asked again months later, the
  same report told twice) and merges each group into one card:
  confirmations and objections add up, the period covers all of them, every
  message id is kept, a later contradicting answer turns the card into
  `disputed`. Sources list every merged card's question, newest first, as
  links while the card fits one chunk, then as numbers, then `+N more`.
- [x] Grouping inside one topic by the model, not by lexical similarity:
  portions of `[dedup] portion_size` cards (400), one request per pair of
  portions; joined groups no answer held whole, or above eight cards, are
  grouped again. One request per group confirms it and writes the merged
  card. The originals stay in the database; `dedup --reset` undoes the
  merges (schema v12, new tables only).
- [x] `publish` uses merged cards where they are current and refuses while
  some topic's are stale (`--partial` publishes those unmerged).
- [x] Run controls as in `cards` (cache, `--dry-run`, `--budget`,
  concurrency, resume, `--sample N` to `.sarafan/dedup_sample.txt`), and
  `--compare A,B --topic T`: counts of what two portion sizes find on one
  topic.
- [x] Public eval: planted repeats and near misses; repeats merged, wrong
  merges, near misses merged, contradictions disputed, cards before and
  after; recorded three times, CI replays one (`evals/dedup_results.json`).
- [ ] Chat B: `dedup --compare 400,100` on a large topic to choose the
  default portion size, then the full run; groups, cards merged, and cards
  before and after per topic (numbers only) for the decision record.
- [ ] Measured before and after on the private eval set (found answers);
  recorded in `docs/decisions.md`.

## Out of scope for v1

Telegram client API, own UI or search or vector store, media content,
channels, automatic staleness marking, batch mode of the LLM provider (a full
chat costs about $10 and takes minutes with concurrent requests).
