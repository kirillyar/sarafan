# Sarafan command reference

## Set up a chat

Export a group from Telegram Desktop as JSON and give it its own folder.
Replace `<chat>` in these examples with that folder name.

```sh
sarafan_export='data/<chat>/result.json'
uv run sarafan init "$sarafan_export"
uv run sarafan run "$sarafan_export"
```

`init` writes `sarafan.toml` beside the export and creates state under
`.sarafan/`. Use `--notebook NAME` or `--description TEXT` to override
defaults. `--from PATH` copies card topics, notebook, description, Misc
title, language and LLM settings. Supergroup links open for members by
default. For links anyone can open in a public chat, pass its
`--username NAME`.

`run` runs prefilter and windows first. When the card topic list is empty,
edit `topics` in the config or run `sarafan topics` to get a proposal.
With topics and `--budget USD`, `run` extracts and publishes cards.
Pass `--to-dir DIR` to write local documents. Experimental dedup runs
separately. If any window failed, `run` stops before publishing. Rerun it
to retry the failed windows, or use the printed `sarafan publish ...
--partial` command, which keeps the same export and `--to-dir`, to publish
the available cards.

## Prefilter and windows

```sh
uv run sarafan prefilter "$sarafan_export"
uv run sarafan windows "$sarafan_export"
uv run sarafan windows "$sarafan_export" --evaluate
uv run sarafan stats "$sarafan_export"
```

`prefilter` ingests new message IDs, pseudonymizes participants and drops
service messages, stickers, bots and media without text. Edit `bots` in
the config and rerun to apply that list across stored messages.

`windows` builds one stream per forum topic, plus a stream for General
and unknown topics. Defaults are 60 messages per window, a step of 40
and a 12,000 input-token limit. It attaches replies and reply targets
as context. Appending messages can replace a partial tail window and
change older windows when a late reply adds context. `--evaluate`
measures reply coverage without storing new windows.

`stats` reports kept and dropped messages, forum topics, windows, card
results, any experimental dedup results and recorded model costs. Stages
check their upstream inputs and name the command to rerun when inputs
have changed. An older database can record these checks by rerunning
`prefilter`, `windows` and `cards` in order. Unchanged paid answers are reused.
Stage fingerprints cover those three stages. Experimental dedup checks each
topic's `cards_hash` and `request_hash`.

## Topics and cards

```sh
uv run sarafan topics "$sarafan_export" --sample 60 --budget 1
uv run sarafan cards "$sarafan_export" --sample-percent 1% --dry-run
uv run sarafan cards "$sarafan_export" --budget 15
```

`topics` reads a sample of windows and writes a proposed list next to
`sarafan.toml` for you to edit into the config. Forum topics are hints.
Card topics are the labels used to group extracted knowledge. The
`other` fallback is implicit.

`cards` extracts answers and experience reports. On overlapping windows
it merges repeats and reports how many overlap candidates were dropped.
Several distinct questions in one message can give several cards.
`--sample-percent` writes the sampled windows and cards to
`.sarafan/cards_sample.txt` locally. `--seed` selects a reproducible sample.

`--dry-run` prices requests locally. `--replay PATH` looks up answers in
a cache file and fails on a miss. Both work without provider keys.
`--budget USD` limits the current invocation's estimated model spend
using the configured prices and worst-case cost of requests in flight.
Each invocation has its own budget. Embedding costs are separate.
If an OpenAI-compatible provider omits token usage, Sarafan charges that
attempt's full reserved estimate to the budget. The cost total includes
the estimate. `stats` shows how many requests used this fallback, and
its token counts include only usage the provider reported.

Set the provider, model and concurrency under `[llm]`. For an
OpenAI-compatible endpoint use `provider = "openai"` and `base_url`.
Model keys come from the environment. Update `[llm.prices]` when changing
models. Changing topics, description, language, model or effort can
require paying for fresh answers for every window. After an interruption,
rerun the command to continue from stored work.

`uv run sarafan llm-check` sends two small live requests to check
structured output and provider prompt caching. Pass an export path to
use that chat's `[llm]` settings.

## Experimental dedup

```sh
uv run sarafan dedup run "$sarafan_export" --budget 2
uv run sarafan dedup sample "$sarafan_export" --count 10 --budget 1
uv run sarafan dedup compare "$sarafan_export" --topic Engine --sizes 400,100 --budget 2
uv run sarafan dedup reset "$sarafan_export" --topic Engine
```

Dedup groups repeated questions within each card topic and asks the
model to merge confirmed repeats. Original cards remain available.
Shared-anchor cards stay outside experimental dedup because its stored
groups address anchors. `--topic` scopes a run, sample or reset to an
exact card-topic title. `sample` writes a local review file. `compare`
caches its answers and reports counts for two portion sizes without
changing which merges publish.

Set `use_dedup = true` under `[publish]` to use current merges. Resetting
a topic makes its originals publish until a later dedup run. Without a
topic, reset clears all merge results.

## Publish

```sh
uv run sarafan publish "$sarafan_export" --to-dir ./documents
uv run sarafan publish "$sarafan_export" --only Engine --limit 3
```

`[publish]` contains the notebook name, Misc title, card count thresholds,
embedding timeout and visibility options. Small card topics go into Misc
and large topics are split by year. Change `[labels]` to localize headings
and status words inside cards. Local output uses a per-chat manifest to
track files. If local publication is interrupted, rerun `publish`. Sarafan
reconciles the last file operation with the manifest before applying the
current documents and selection. Choose an output filesystem that supports
hard links so Sarafan can install new files atomically without overwriting
existing paths.

In open-notebook, a replacement source is created and verified embedded
before the old source is deleted. Sarafan deletes only its own recorded
sources. A source that might still be embedding remains pending for the
next run to check. `--only TEXT` selects document titles and `--limit N`
uploads up to N changed documents, smallest first. Set default per-run
limits with `[publish].documents_per_run` and wait time with
`[publish].embed_timeout`. The `--timeout` option overrides that wait.

An upstream stage fingerprint must be current. If any window failed during
card extraction, `publish` stops before changing files or notebook sources.
Rerun `sarafan cards` to retry failed windows. To publish the available
cards from an unfinished or partly failed extraction, pass `--partial`.
The refusal prints that command with the same export and target.
This also allows original cards for topics with stale dedup results.
A partial publication can shrink documents or remove sources that become empty.

By default, cards mentioning known participants are held back.
`[publish].publish_mentions` allows those cards, and
`[publish].publish_authors` adds locally resolved names to the People line.
Review that output before enabling either option. The publisher uses the
current link template when building citations.

Set `OPEN_NOTEBOOK_URL` or give `--url` to use another server.
Set `OPEN_NOTEBOOK_PASSWORD` if the server requires it.
`uv run sarafan notebook-check` tests a live server by publishing a small
invented document and removing it.

## Review and evals

```sh
uv run sarafan review write "$sarafan_export" cards
uv run sarafan review totals "$sarafan_export" cards
uv run sarafan eval run
uv run sarafan eval diff 2 2
```

`review write` also accepts `losses` (windows without cards) and `merges`
(overlap merges). The sample lives under `.sarafan/`. Enter `y` or `n`
after each mark and use `review totals` to count the answers.

`eval run` replays the committed synthetic snapshot from the repository
root, or use `--dir` to specify the recording. `eval table` prints recorded
means and spreads, and `eval diff` compares prompt versions. The example
compares v2 to itself because it is the only committed card version.
`--dedup` selects dedup results for `table` and `diff`.

`eval run --live --save` records three live passes by default. Recording
costs money. Use `--budget` to cap the recording invocation, or add
`--shared-anchor` to use a separate fixture with two questions in one
message. CI replays both committed snapshots.

Every `eval run` also checks hand-authored responses using the same card
conversion, source matching and overlap merge as the synthetic replay.
One controlled torque-limit example checks the number, unit and upper-limit
wording in the answer. Its unchanged citations still match the source when
the number or negation changes. This check covers the fixture's wording.
The overlap example reports how many facts survive when two windows each
return one card about a different question at the same anchor. The current
merge keeps one of two facts. Keeping both window outputs would recover
both here, and would leave an extra card in the separate paraphrase control.
The checks allow an improvement in coverage and reject additional cards
in the paraphrase case.

For a private search eval, put a list like this in `eval_questions.toml`
next to the export.

```toml
[[questions]]
question = "Which oil goes into the engine?"
expected = "5W-30, about four litres with the filter"
```

Run `uv run sarafan eval private run "$sarafan_export"` against the
published notebook. Mark the returned chunks in `.sarafan/eval_private.txt`,
then run `uv run sarafan eval private totals "$sarafan_export"` for top-1,
top-3 and top-5 results. Marks persist for unchanged questions and hits.

## Prune state

`uv run sarafan prune "$sarafan_export"` previews retired extraction
results and unreachable cache entries. Add `--apply` to delete them.
Current prompt answers and the cost log stay available.
