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

### Your Telegram export to Markdown

Export a group as JSON from Telegram Desktop into its own folder.

```sh
sarafan_export='data/<chat>/result.json'
uv run sarafan init "$sarafan_export"
uv run sarafan run "$sarafan_export"
```

`init` writes `sarafan.toml` beside the export. The first `run` filters
messages and builds windows locally, then pauses for topics or a budget.
Edit `topics` in `sarafan.toml` to choose the card labels.

Live extraction sends message windows, reply context and configured chat
description and topics to the model provider. Topic suggestions send
sampled excerpts and can include forum section titles. Prefilter
pseudonymizes authors and Telegram-tagged mentions (except bot handles)
and masks tagged bank card numbers. Plain-text names, phone numbers and
email addresses can still reach the provider. A separate publication
filter holds back cards matching known participant names or usernames by
default.

Export `ANTHROPIC_API_KEY` in your shell for the default provider, or
`OPENAI_API_KEY` for OpenAI and compatible endpoints.

For topic suggestions, run `uv run sarafan topics "$sarafan_export" --sample 60 --budget 1`
and edit the proposal into `sarafan.toml`. With topics set, extract the
cards and write Markdown to `./documents`.

```sh
uv run sarafan run "$sarafan_export" --budget 1 --to-dir ./documents
```

`--budget 1` caps estimated model spend at $1 per invocation. If
extraction stops at the cap, rerun the command with a fresh budget.
Completed work is saved and unchanged answers are reused. If some
windows fail during extraction, `run` stops before publishing. Rerun it to
retry them, or run the `sarafan publish ... --partial` command it prints to
publish the cards you have to the same `--to-dir`. See the
[command reference](docs/usage.md) for details.

## Requirements

- OpenAI-compatible endpoints can set `[llm].base_url`. See
  [the example environment file](.env.example).
- For search, run open-notebook with a default embedding model. Its ask
  feature also needs a chat model. Local Markdown publication uses
  `--to-dir` and works without open-notebook.

## Results

The committed synthetic replay matches 80 of 80 planted facts across 31
windows by checking which cards cite the planted answer or experience
messages. The match counts source citations only and leaves the wording
and accuracy of the card text unscored. The first matching card for
each fact has the expected consensus label 86.25% of the time
(`consensus_match`) and the expected topic 83.75% of the time
(`topic_match`). Experimental dedup takes the replay from 88 to 74 cards and
joins 10 of 11 planted repeat pairs. CI replays a fixed snapshot to detect
post-processing regressions. Prompt quality and model variance are
measured with separate live recordings.
Run `uv run sarafan eval diff 2 2` to see the comparison format with the
one committed card prompt version.

On one owner-run chat of about 231,000 messages, 5,236 windows produced
22,857 cards after overlap merging. Ten windows failed. The run took
63 minutes and cost $9.04. Recomputing overlap merges from the saved
answers produced 22,949 cards with zero new model requests. Retrying the
ten failed windows cost $0.03 and brought the total to 22,983 cards in
105 open-notebook sources. On one real
topic with 1,956 cards, experimental dedup reduced the count by 9–15%,
depending on portion size. See the
[decision journal](docs/decisions.md) for the measurements and tradeoffs.

The chat owner wrote 20 questions with expected answers and marked the
search results by hand (`sarafan eval private`). For the 19 questions the
chat answers, open-notebook vector search over the published cards returned
a correct card first for 13 (68%), within the top 3 for 18 (95%) and within
the top 5 for all 19. For the one question the chat does not answer, no
result was marked as an answer. One owner's 20 questions are a small sample,
not a benchmark.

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
- A changed document is uploaded and embedded as a whole.

[MIT license](LICENSE).
