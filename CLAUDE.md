# Sarafan

CLI pipeline that turns a Telegram chat export (`result.json`) into short,
searchable knowledge documents and uploads them to
[open-notebook](https://github.com/lfnovo/open-notebook).

Stages, each runnable on its own and idempotent:
prefilter → windows → LLM card extraction → document build and publish.
`sarafan dedup` (merging repeated cards) is experimental and off by default.

The model reads overlapping windows of consecutive messages with their reply
threads as context (`docs/decisions.md` says why). Cards keep dates, source
links and confirmation or objection counts for the participants' opinions.

## Workspace and CLI

- One chat = one folder. `sarafan init result.json` writes `sarafan.toml` next
  to the export (chat name, id and link template taken from the export;
  `--from other/sarafan.toml` copies card topics, notebook, description, Misc
  title, language and LLM settings). State lives in `.sarafan/` in the same
  folder, so chats run in parallel.
- Chat commands take the same export path and read `sarafan.toml`.
- `sarafan topics` proposes a topic list from a sample of windows; the owner
  edits it into `sarafan.toml`. Topics are per chat.

## Documents

- One notebook per subject; several chats may publish into the same notebook
  (looked up by name, created if missing).
- One source per topic, titled `<chat name> — <topic>`. Topics below a card
  threshold are merged into `<chat name> — Misc`; a topic above the size limit
  is split by year.
- Each card is a `##` block intended to fit under 400 tokens. Re-publishing
  creates the new source, waits for embeddings, then deletes the old one.
  See `docs/open-notebook-api.md`.

## Stack

- Python 3.15, `uv`, src layout
- Typer (CLI), `ijson` (streaming parse), stdlib `sqlite3` (state), pydantic v2
- LLM: thin provider interface with two adapters, official `anthropic` SDK
  (default) and official `openai` SDK (OpenAI and any OpenAI-compatible
  endpoint via `base_url`); provider and model are set in config
- `httpx` for open-notebook, `tiktoken` for chunk sizing, `tomlkit` for config
- pytest + pytest-cov + `respx`, ruff, mypy `--strict`, GitHub Actions

## Rules

- `/data/` holds real chats. Its contents never go into code, tests, fixtures,
  commits, or review messages. Tests and examples use synthetic data only.
- Secrets come from environment variables.
- Commit straight to `master`; history must stay meaningful.
- Agent team: the lead pushes only approved ranges and restarts `reviewer`
  after every approved task and `developer` before a large one.
- Before review, run `ruff check`, `ruff format --check`, `mypy`, `pytest`
  and `sarafan eval run` through `uv run`.
