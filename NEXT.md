# Next

What is planned or under consideration. What has been built is in
[`HISTORY.md`](HISTORY.md); reasons for past turns are in
[`docs/decisions.md`](docs/decisions.md).

## Finish v1

- [ ] Upgrade chat B's state to the current schema and re-publish the
  documents the shared-anchor merge rule changed.
- [ ] Full run and publishing of chat A (set `language` first; upload over
  two days to stay within the embedding provider's daily quota).
- [ ] The owner writes 20-30 private eval questions for each real chat; run
  `sarafan eval private run` and put the totals into README.
- [ ] Manual samples with the owner: 50 cards, 50 windows without cards, 50
  merged duplicates.
- [ ] Make the repository public.
- [ ] Optional, last: a short terminal recording of the demo.

## Ideas

### Finish the deduplication experiment

Model grouping finds different repeats on every run (see
`docs/decisions.md`). Try candidates from embeddings instead: nearest
neighbours within a topic, judged by the existing merge step. Deterministic,
about $0.02 of embeddings for 23,000 cards, but it needs an embedding
endpoint. Decide on measured numbers whether dedup joins the standard
pipeline.

### Media

Today media is a marker in the text and media without text is dropped.

- Transcribe voice messages and video (video notes and clips) into text, so
  answers given by voice become cards.
- Describe images with a vision model (screenshots, photos of parts,
  documents), so a question answered with a picture is not lost.
- Needs exports with media files, a cost estimate per chat and a cache like
  the one for cards.

### Emotions and reactions

- Count message reactions as confirmations or objections of an answer.
- Read the tone of replies: sarcasm or irony must not count as agreement, an
  angry reaction may mark a disputed answer.

### More publishing targets

- Google NotebookLM (Gemini notebooks): check whether there is a public API
  for adding sources; if not, the file publisher's output can be uploaded by
  hand.
- Other targets behind the same publisher interface.

### Other

- Batch mode of the LLM provider (cheaper, slower) for full runs.
- Telegram client API instead of manual exports: fetch new messages and
  process only them.
- Channels in addition to groups.
- Verify the `t.me/<username>/<id>` link form for public chats (only the
  id form is verified).
- Explain why open-notebook made 22,877 chunks out of 22,857 cards when the
  counter predicted 3 oversized cards.
