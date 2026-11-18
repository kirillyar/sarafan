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

```sh
uv sync
uv run sarafan --help
```

The commands are stubs for now.

## Development

```sh
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```
