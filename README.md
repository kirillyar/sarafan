# Sarafan

Sarafan turns a Telegram group chat export into clean Markdown documents of
short question-and-answer cards and uploads them as sources to
[open-notebook](https://github.com/lfnovo/open-notebook), so you can search
what the chat already answered. It can also write the Markdown files to a
folder; you can add those as sources to
[NotebookLM](https://notebooklm.google.com/) by hand.

An LLM reads the chat in overlapping windows, keeps answered questions and
experience reports, and drops the chatter. Each card keeps the conditions,
dates, how many people agreed or objected, and links back to the messages.

## Install

You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.15 itself).

```sh
git clone https://github.com/kirillyar/sarafan.git
cd sarafan
uv sync --locked
```

Try it on the built-in synthetic chat, with no API key and no cost:

```sh
uv run sarafan eval run --keep demo
uv run sarafan publish demo/result.json --to-dir demo/documents
```

## Use

1. In Telegram Desktop, export the group as JSON (text only is enough) into
   its own folder, for example `data/mychat/`.
2. Set your model key: `export ANTHROPIC_API_KEY=...` (or `OPENAI_API_KEY`
   for OpenAI and compatible endpoints, see [`.env.example`](.env.example)).
3. Create the chat config and list the topics for the cards:

   ```sh
   uv run sarafan init data/mychat/result.json
   uv run sarafan topics data/mychat/result.json --sample 60 --budget 1
   ```

   `topics` proposes a topic list; edit it into `topics` in
   `data/mychat/sarafan.toml`.
4. Extract the cards and publish them:

   ```sh
   # to open-notebook (OPEN_NOTEBOOK_URL, default http://localhost:5055)
   uv run sarafan run data/mychat/result.json --budget 5
   # or to local Markdown files
   uv run sarafan run data/mychat/result.json --budget 5 --to-dir ./documents
   ```

Everything is saved as it goes. Rerun the same command to continue after a
budget stop or an error; finished work is not paid for again. All commands
and options are in the [command reference](docs/usage.md).

## Result

One document per topic, titled `<chat name> — <topic>`. Each card is one
search chunk:

```markdown
## Which tyre pressure do you keep in summer?
*Example Roadster Club · Tyres and wheels*

Owners reported 2.3 bar at the front and 2.1 at the rear. With a full load,
they add 0.2 at the rear.

Conditions: summer tyres, factory 16-inch wheels

Agreed. +3/-0, 2024-05-12 — 2024-05-14.
Sources: [1830](https://t.me/c/1000000001/1830), [1834](https://t.me/c/1000000001/1834)
```

## Cost

- **Model.** With the default `claude-haiku-5-5`, a chat of 231,000
  messages cost $9 and took about an hour, roughly $4 per 100,000 messages.
  `--budget USD` caps the spend of each command; the run stops at the cap
  and continues from there next time.
- **Embeddings.** open-notebook embeds about one chunk per card; that chat
  gave 23,000 cards. On a free embedding tier with a daily limit, upload in
  parts: set `[publish].documents_per_run` or use `sarafan publish --limit N`.

## Privacy

Message text goes to the model provider. Authors and tagged mentions are
replaced by pseudonyms first, but names, phones and emails written in plain
text are not. Cards that mention known participants are held back from
publishing by default. Details are in the [command reference](docs/usage.md).

## More

- [Command reference](docs/usage.md)
- [Decision journal](docs/decisions.md): measurements, search quality and
  tradeoffs
- [History](HISTORY.md) and [plan](NEXT.md)
- Built by the owner with a [Claude Code](https://claude.com/claude-code)
  agent team; see the [agent definitions](.claude/agents/).

[MIT license](LICENSE).
