# Sarafan

Sarafan turns a Telegram Desktop group chat export into short, searchable
cards. It reads overlapping message windows with their reply threads,
extracts answered questions and experience reports, then groups the cards
into topic documents for [open-notebook](https://github.com/lfnovo/open-notebook)
or local Markdown files.

Cards keep the conditions, dates, agreement counts and links back to the
messages. Each card is formatted to fit one open-notebook search chunk. The name comes
from "sarafan radio", a Russian idiom for word of mouth.

## Example card

```markdown
## Which tyre pressure do you keep in summer?
*Example Roadster Club · Tyres and wheels*

Owners reported 2.3 bar at the front and 2.1 at the rear. With a full load,
they add 0.2 at the rear.

Conditions: summer tyres, factory 16-inch wheels

Agreed. +3/-0, 2024-05-12 — 2024-05-14.
Sources: [1830](https://t.me/c/1000000001/1830), [1834](https://t.me/c/1000000001/1834)
```

## Quick start

Replay the committed model answers on a synthetic chat. This demo needs
only Python 3.15 and [uv](https://docs.astral.sh/uv/). Use an empty or new
`demo/` directory.

```sh
git clone https://github.com/kirillyar/sarafan.git
cd sarafan
uv sync --locked
uv run sarafan eval run --keep demo
uv run sarafan publish demo/result.json --to-dir demo/documents
uv run sarafan stats demo/result.json
```

Open `demo/documents/` to read five topic documents with 88 cards.
Experimental dedup is off in the demo's publication settings.

For your own export, start with
`uv run sarafan init 'data/<chat>/result.json'`, then use
`uv run sarafan run 'data/<chat>/result.json'`. It runs the local stages,
then pauses for a card-topic list or a model budget. The
[command reference](docs/usage.md) covers setup, budgets, publishing and review.

## Requirements

- For live extraction, set `ANTHROPIC_API_KEY` (the default provider) or
  `OPENAI_API_KEY`. OpenAI-compatible endpoints can set `[llm].base_url`.
  See [the example environment file](.env.example).
- For search, run open-notebook with a default embedding model. Its ask
  feature also needs a chat model. Local Markdown publication uses
  `--to-dir` and works without open-notebook.

## Results

The committed synthetic replay recovers all 80 planted facts across 31
windows. Experimental dedup takes the replay from 88 to 74 cards and
joins 10 of 11 planted repeat pairs. CI replays a fixed snapshot to detect
post-processing regressions. Prompt quality and model variance are
measured with separate live recordings.
Run `uv run sarafan eval diff 2 2` to see the comparison format with the
one committed card prompt version.

On one owner-run chat of about 231,000 messages, 5,236 windows produced
22,857 cards after overlap merging. Ten windows failed. The run took
63 minutes and cost $9.04. On one real topic with 1,956 cards, experimental
dedup reduced the count by 9–15%, depending on portion size. See the
[decision journal](docs/decisions.md) for the measurements and tradeoffs.

## How it was built

A human owner worked with a [Claude Code](https://claude.com/claude-code)
agent team. A lead scoped each task, a developer implemented it in small
commits, and a reviewer checked the batch with fresh context. The
[history](HISTORY.md), [plan](NEXT.md),
[decision journal](docs/decisions.md) and
[agent definitions](.claude/agents/) record the process. The repository
uses synthetic chat text in tests and examples.

## Limitations

- Cards capture what participants said at the time. Check the dates and
  source messages before relying on advice.
- Telegram Desktop JSON exports and message text are supported. Media
  contents are outside the pipeline. Prefilter ingests new message IDs and
  skips edits and deletions of already stored messages.
- A question repeated far apart can produce several cards. Experimental
  dedup is opt-in. Review its results before publishing them.
- Language checks distinguish scripts. Quality on a real chat takes
  local review or private evaluation.
- Known participant names are masked or held back by default. Names
  absent from the export can still appear in cards.
- A changed document is uploaded and embedded as a whole.

[MIT license](LICENSE).
