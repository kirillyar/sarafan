# Sarafan command reference

Every chat command takes the export path, e.g. `data/mychat/result.json`,
and reads `sarafan.toml` next to it. Run commands with `uv run sarafan ...`;
`--help` on any command lists all its options.

## Commands

| Command | What it does | Useful options |
| --- | --- | --- |
| `init` | Create `sarafan.toml` next to the export. | `--from PATH` copy settings from another chat, `--username NAME` public links |
| `run` | Prefilter, windows, cards and publish in one go. Stops for topics or a budget. | `--budget USD`, `--to-dir DIR` |
| `topics` | Propose card topics from a sample of windows. Never edits the config. | `--sample N`, `--budget USD` |
| `prefilter` | Store new messages, pseudonymize authors, drop service messages, stickers, bots and media without text. | |
| `windows` | Cut kept messages into overlapping windows with reply context. | `--evaluate` |
| `cards` | Extract cards from windows with the LLM. | `--budget USD`, `--dry-run`, `--sample-percent P` |
| `publish` | Build one document per topic and upload it to open-notebook, or write files. | `--to-dir DIR`, `--url URL`, `--limit N`, `--only TEXT`, `--partial` |
| `stats` | Counts and costs for each stage. | |
| `prune` | Show obsolete results and cache entries. | `--apply` to delete them |
| `llm-check` | Two tiny live requests to check the model provider. | |
| `notebook-check` | Publish and delete a tiny test document in open-notebook. | `--url URL` |
| `review write` / `review totals` | Write a sample of `cards`, `losses` (windows without cards) or `merges` for marking by hand; count the marks. | |
| `eval private run` / `eval private totals` | Ask your own questions of the published notebook; count your marks. | |
| `eval run` / `eval diff` / `eval table` | Development: replay and compare prompt versions on the synthetic chat. | `--live --save` records new answers (paid) |
| `dedup run` / `sample` / `compare` / `reset` | Experimental: merge repeated cards. Off unless `[publish].use_dedup = true`. | `--topic NAME`, `--budget USD` |

## Things worth knowing

- **Rerun to continue.** All stages save their work. After a budget stop,
  an error or a crash, rerun the same command; paid answers are reused.
  If you change topics, description, language or model, every window is
  paid for again.
- **Budget.** `--budget USD` caps the estimated model spend of one command.
  `cards --dry-run` prices the run without calling the model.
- **Failed windows.** If some windows failed, `run` and `publish` stop
  before publishing. Rerun to retry them, or publish what you have with the
  printed `sarafan publish ... --partial` command.
- **Model.** Set `[llm]` in `sarafan.toml`: `provider` (`anthropic` or
  `openai`), `model`, `base_url` for OpenAI-compatible endpoints, and
  `[llm.prices]` when you change the model. Keys come from
  `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.
- **open-notebook.** Set `OPEN_NOTEBOOK_URL` (default
  `http://localhost:5055`) and `OPEN_NOTEBOOK_PASSWORD` if needed. A changed
  document is uploaded as a new source, and the old one is deleted only
  after the new one is embedded. Sarafan deletes only sources it created.
- **Documents.** Small topics go into one `Misc` document, large topics are
  split by year. `[publish].documents_per_run` limits uploads per run, for
  embedding providers with a daily quota. `[labels]` translates the words
  inside cards.
- **Privacy.** Cards that mention known participants are held back unless
  `[publish].publish_mentions = true`; `publish_authors = true` adds names
  to the People line. Check the output before turning either on.
- **Private eval.** Put your questions in `eval_questions.toml` next to the
  export:

  ```toml
  [[questions]]
  question = "Which oil goes into the engine?"
  expected = "5W-30, about four litres with the filter"
  ```

  Then run `eval private run`, mark the results in
  `.sarafan/eval_private.txt` and run `eval private totals`.
