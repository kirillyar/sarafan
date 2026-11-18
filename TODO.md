# TODO

The plan of the project and its state. Each task is one batch of commits and
one review; the commit range of a finished task is given next to it.

How the work is organised: a Claude Code agent team. The lead agrees each
task with the owner and assigns it; `developer` implements it; `reviewer`
checks the whole batch, runs the checks and sends findings straight back to
the developer until nothing blocking is left. Agent definitions are in
[`.claude/agents/`](.claude/agents/).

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

## Open question

Episode assembly on a busy chat without topics still mixes many unrelated
questions into one episode (owner's review of a 50-episode sample). The way
the model receives chat text is being reconsidered before task 11.

## To do

### 10. `sarafan topics`

- [ ] The model proposes a topic list (short title and a one-line description
  each) from a sample of episodes. The list is printed and written to a file
  next to `sarafan.toml`; the command never edits `sarafan.toml`, the owner
  copies what they accept.
- [ ] Sample: 300 episodes by default (option), spread evenly over time;
  single-message episodes of a few words are left out; texts carry
  pseudonyms.
- [ ] The sample is processed in portions, then one request merges the
  proposals into a list without duplicates. Target count is an option,
  default 15-25. `other` is never proposed, it always exists implicitly.
- [ ] If `sarafan.toml` already has topics, the model gets them and proposes
  only additions and merges, so titles stay stable between runs.
- [ ] Forum topic titles are passed to the model as a hint about the chat's
  sections; they are not used as the list itself.
- [ ] Topic titles are in the language of the chat.

### 11. Card prompt and 1% sample

- [ ] `sarafan cards`: the model gets one episode and returns either `skip`
  with a short reason or up to three cards. Useful content is a question
  with a substantive answer, or a standalone experience report. Skips are
  stored with their reason.
- [ ] Hard rules of the prompt: only what is said in the episode, no model
  knowledge; disagreements are recorded, not smoothed over; no names or
  pseudonyms in a card ("one participant reported", "two confirmed"); text
  in the language of the chat; answer of 1-5 sentences, whole card under 400
  tokens (one card = one search chunk in open-notebook).
- [ ] Topic is chosen from the config list, or `other` with a suggested new
  topic.
- [ ] Card fields: `card_id` (chat + first message id of the episode + card
  number), `kind` (`qa` / `experience`), `question`, `answer`, `conditions`,
  `consensus` (`agreed` / `disputed` / `single` + what the dispute is about),
  `confirmations`, `objections`, `date_from`, `date_to`, `message_ids`,
  `source_links`, `topic`.
- [ ] The model never writes dates, ids or links: it names the episode
  message numbers it relies on, and our code fills dates and links from them.
- [ ] Cards over 400 tokens are not cut; they are counted in stats and the
  prompt is tuned if they exceed a few percent.
- [ ] Prompt version is a number in code; a new version does not reuse the
  cache of the old one.
- [ ] `sarafan cards --sample 1%`: seeded random 1% of episodes; prints
  episodes, input and output tokens, cost, `skip` share, cards over 400
  tokens and the projected cost of a full run. Writes "episode -> cards or
  skip reason" pairs to a file in `.sarafan/` for the owner; real text,
  local only.

### 12. Evals

Part A, after card extraction:

- [ ] Extend the synthetic generator to 60-80 facts with hard cases: two
  questions in one conversation, an answer refuted later, a question without
  an answer (no card expected).
- [ ] Public set: the whole pipeline on the synthetic chat. Metrics against
  the ground truth: recall (facts that got a card), noise (cards matching no
  fact), consensus match, topic match. A card matches a fact when it relies
  on the fact's messages; no LLM judge for now.
- [ ] Runs in CI in replay mode from the committed cache; CI fails on a cache
  miss and when metrics drop below the values recorded in the repo.
- [ ] Results table in README. Results are stored per prompt version and a
  command prints the difference between two versions.
- [ ] Manual samples: 50 cards (faithfulness, noise), 50 skipped episodes
  (losses), 50 episodes (merged or cut boundaries). A command writes each
  sample to `.sarafan/`, the owner marks it, the command prints the totals.

Part B, after publishing:

- [ ] Private set: 20-30 questions on a real chat with short expected
  answers, written by the owner and kept next to the export. A command runs
  them through open-notebook search over the published documents and shows
  the top results; the owner marks each as found or not, marks are stored
  and reused while the results are unchanged. Only final numbers go to
  README.

### 13. open-notebook client, documents, publishing

- [ ] `httpx` client; tests on recorded responses with `respx`; a live check
  is a separate local command, not part of CI.
- [ ] Preflight in `sarafan publish`: stop with a clear message if
  open-notebook is unreachable or has no embedding model; warn if no chat
  model.
- [ ] One notebook per subject. Notebook names are not unique in
  open-notebook and there is no lookup by name: list all notebooks, match by
  name on the client, create only if absent, fail if several match.
- [ ] Upload with `POST /api/sources/json` (`type: "text"`, `notebooks: [id]`,
  `async_processing: true`); embedding must be requested explicitly. A
  source is ready only when `GET /api/sources/{id}` shows
  `embedded_chunks > 0`. Upload with `embed: false` and start embedding with
  `POST /api/embed` (returns a command id, so embedding failure is
  detectable); verify this live at the start of the task and fall back to
  `embed: true` with a wait timeout if it does not work.
- [ ] One source per topic, titled `<chat name> — <topic>`; markdown with
  YAML frontmatter (source, chat, topic, period, cards, generated_at);
  newest first.
- [ ] Chunking rules of open-notebook (see `docs/open-notebook-api.md`): one
  card is exactly one `##` block; no `###` and no line starting with `# `
  inside a card (escape or strip); each card repeats chat name and topic in
  one short line, because the document title reaches only the first chunk.
- [ ] Similar questions are placed next to each other, each keeping its own
  `##` block.
- [ ] Topics with fewer than 10 cards go into one merged document; a topic
  above 300 cards is split by year. Both values are in `sarafan.toml`.
- [ ] Re-publishing creates the new source, waits for its embeddings, and
  only then deletes the old one by the stored `source_id`. Only documents
  whose content hash changed are re-published.
- [ ] Sources of documents that no longer exist (renamed topic, topic moved
  to the merged document) are deleted, but only those created by `sarafan`
  according to the stored ids. Other sources in the notebook are never
  touched.
- [ ] A file publisher (documents to disk) behind the same interface.

### 14. Full run and README

- [ ] Batch mode in the LLM layer (half price, result within a day).
- [ ] Private evals (task 12, part B).
- [ ] Both real chats in full: dry-run estimate, the owner confirms the
  projected cost and the budget limit, then the run, publishing, private
  evals and manual samples.
- [ ] README: what the project does and why, pipeline diagram; one-command
  quick start on the synthetic chat (replay mode, documents on disk, no API
  key, no open-notebook); requirements; public evals table; final numbers of
  private evals; processing cost (messages, episodes, cards, price per chat
  and per thousand messages); limitations.
- [ ] MIT license file.
- [ ] Optional, last: a short terminal recording of the demo.

## Out of scope for v1

Telegram client API, own UI or search or vector store, media content,
channels, automatic deduplication of cards in the database, automatic
staleness marking.
