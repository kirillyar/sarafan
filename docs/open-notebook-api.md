# open-notebook API reference

Reference for the parts of the open-notebook REST API that Sarafan uses to
publish topic documents as sources.

**Scope and provenance.** Checked against open-notebook v1.15.1 (Docker image
`lfnovo/open_notebook:v1-latest`) at `http://localhost:5055`, auth disabled.
All paths are under `/api`; the schema is at `/openapi.json`. Each statement is
tagged:

- **live** — observed on the running instance with a throwaway notebook and
  invented documents (deleted afterwards);
- **code** — read from the server source inside the container
  (`/app/api/routers/*.py`, `/app/open_notebook/utils/chunking.py`,
  `/app/commands/*.py`, SurrealDB migrations), not exercised live;
- **unverified** — inferred only; do not rely on it without a test.

Embedding model on this instance: `@cf/baai/bge-m3` via an OpenAI-compatible
provider; chat models are Anthropic. Embedding and `ask` calls spend the
owner's credits.

## Summary for Sarafan

1. Upload a document with `POST /api/sources/json`, `type: "text"`,
   `embed: false`, `notebooks: [<id>]`, `async_processing: true`; when
   processing is done, start embedding with `POST /api/embed` and follow its
   command id. The `default_embedding_option` setting is ignored by the API
   (`embed` defaults to `false`). **live + code**
2. Chunks are at most 400 tokens (`o200k_base`). Markdown documents are split
   at every `#`, `##` and `###` heading first, so a `##` card shorter than
   400 tokens becomes exactly one chunk. A card longer than 400 tokens is cut
   into pieces; with a multi-paragraph body the first piece keeps the
   heading, with one long paragraph the heading becomes a chunk of its own
   (and is dropped if under 5 tokens). Any body line starting with `# `,
   `## ` or `### ` also splits a card. **live + code**
3. `PUT /api/sources/{id}` changes only `title` and `topics`. It cannot change
   the text and does not re-embed. To update a document, delete the source and
   create a new one. **live**
4. Markdown links inside a chunk survive into vector search results (`matches`)
   and into `ask` answers. Text search returns no snippets at all. **live**
5. Notebook names are not unique; there is no lookup by name. List all
   notebooks and filter client-side. **live**

## Models and readiness

`GET /api/models/defaults` **live**

```json
{
  "default_chat_model": "model:...",
  "default_transformation_model": null,
  "large_context_model": null,
  "default_text_to_speech_model": null,
  "default_speech_to_text_model": null,
  "default_embedding_model": "model:...",
  "default_tools_model": null
}
```

Treat the instance as ready for publishing when `default_embedding_model` is
non-null. `GET /api/models` lists models with `id`, `name`, `provider`, `type`
(`language`, `embedding`, ...), so the id can be resolved to a name.
`POST /api/search` with `type: "vector"` fails with 400 if no embedding model
is configured. **code**

`GET /api/settings` returns `default_embedding_option`
(`"ask" | "always" | "never"`, `"ask"` here). It is only used by the web UI;
the API never reads it. **code**

## Notebooks

| Call | Notes |
|------|-------|
| `GET /api/notebooks` | Returns all notebooks, no pagination. Query: `archived` (bool), `order_by` (default `"updated desc"`). Item: `id`, `name`, `description`, `archived`, `created`, `updated`, `source_count`, `note_count`. **live** |
| `POST /api/notebooks` | Body `{"name": ..., "description": ""}`. Creates a new notebook even if one with the same name exists. **live** |
| `GET /api/notebooks/{id}/delete-preview` | Counts of notes and exclusive/shared sources. **live** |
| `DELETE /api/notebooks/{id}?delete_exclusive_sources=true` | Deletes the notebook and its notes; with the flag, also sources linked only to this notebook (their embeddings go too). Without the flag sources are only unlinked. **live** |

Finding a notebook by name: `GET /api/notebooks`, filter by exact `name`.
If several match, Sarafan must pick deterministically or fail; the server
does not prevent duplicates. **live**

## Creating a source

Two equivalent endpoints; `/sources/json` is a thin wrapper that calls the
multipart handler. **code**

### `POST /api/sources/json` (recommended)

```json
{
  "type": "text",
  "notebooks": ["notebook:..."],
  "title": "Example Chat — Maintenance",
  "content": "# Example Chat — Maintenance\n\n## Question ...\n...",
  "embed": true,
  "async_processing": true
}
```

Other fields: `transformations` (ids, default none), `delete_source`,
`url`/`file_path` for other types, `notebook_id` (deprecated). All notebooks
are checked first; an unknown id returns 404. Text is stored verbatim as
`full_text` (byte-identical to the input apart from trailing newlines,
which the test client stripped). **live**

### `POST /api/sources` (multipart)

Same fields as form fields. Booleans are strings (`"true"`), `notebooks` and
`transformations` are **JSON strings** (`notebooks=["notebook:..."]`). Also
accepts `file` for `type=upload`. **live** for `type=text`.

### Sync vs async, and when embedding is done

Processing (`process_source` command) and embedding (`embed_source` command)
are separate jobs. In both modes embedding is queued fire-and-forget after
processing, so the create response never reports embedded chunks. **live + code**

- `async_processing: true`: returns immediately with `status: "new"`,
  `command_id: "command:..."`, `embedded_chunks: 0`.
- `async_processing: false` (default): blocks until processing finishes
  (server timeout 300 s), returns `command_id: null`, `embedded: false`; a
  later `GET /status` still shows the command. A processing failure returns
  500 and the source record is deleted.

Observed timings: processing ~0.2 s; the one-chunk document was embedded
when first checked, about 3 s after the create call. The 12-chunk document
was not checked until ~20 s later, so its embedding time is unknown. **live**

Polling:

- `GET /api/sources/{id}/status` → `{status, message, processing_info, command_id}`.
  `status` is `queued | running | completed | failed | unknown`, or `null`
  for legacy sources without a command. It reflects **processing only**:
  it says `completed` while `embedded_chunks` is still 0. **live**
- `GET /api/commands/jobs/{command_id}` → `{job_id, status, result, error_message, created, updated, progress}`
  for the processing command; `result.embedded_chunks` is always 0 there.
  **live**. `GET /api/commands/jobs` (list) returned `[]` here even right after
  jobs ran, including with `command_filter=embed_source`. **live**
- With `embed: true` on create, the embedding job id is not exposed. The
  completion signal is `GET /api/sources/{id}` returning `embedded: true` and
  `embedded_chunks > 0`. **live**. Chunks are inserted in one bulk call, so
  this never sees a half-embedded source. **code**. Do not use the list
  endpoint for that: `GET /api/sources` always returns `embedded_chunks: 0`
  (only `embedded` is computed). **live + code**

In that flow, if embedding fails there is no status to read; the source
simply stays at `embedded_chunks: 0`. **unverified** (not provoked).

Flow with a trackable job (the one Sarafan uses): create with
`embed: false`, wait until processing is done, then `POST /api/embed` with
`{"item_id": "source:...", "item_type": "source"}`. **live**

- The response is `{"success": true, "message": "Source embedding job
  submitted", "item_id": ..., "item_type": "source", "command_id":
  "command:..."}`. **live**
- `POST /api/embed` before processing has finished answers 500 `"Error
  embedding content: Source ... has no text to vectorize"`: the text is not
  stored yet. Wait for `GET /api/sources/{id}/status` to say `completed`
  first. **live**
- `GET /api/commands/jobs/{command_id}` then reports the embedding job:
  `{"status": "completed", "result": {"success": true, "chunks_created": 1,
  "source_id": ..., ...}, "error_message": ""}`; the one-chunk document took
  0.8 s. After that `GET /api/sources/{id}` shows `embedded_chunks: 1`.
  **live**
- A permanent failure (source missing or without text, no chunks, count
  mismatch) does **not** end in `status: "failed"`: the command catches it
  and completes with `result.success: false` and `result.error_message`.
  Transient errors are retried up to 5 times (exponential backoff 1-60 s)
  and only then end as `failed`. **code** (`_embed_record` in
  `/app/commands/embedding_commands.py`), not provoked live.
- An unknown job id answers 500 `{"detail": "Failed to fetch job status"}`.
  **live**
- Deleting the source while its embedding job runs does not stop the job;
  it completed and inserted its chunk, which may then be left without a
  source. So a source is deleted only after its job has finished. **live**

### Retry

`POST /api/sources/{id}/retry` does **not** work for text sources created via
the API: text sources get `asset: {"file_path": null, "url": null}`, and retry
answers 400 `"Source asset has no file_path or url"`. **live**. Recovery for
Sarafan is delete and recreate. `POST /api/embed` with
`{"item_id": "source:...", "item_type": "source"}` re-embeds an existing
source (it deletes old chunks first, so it is idempotent). **code**; the
call itself is **live** (see above), a second call on one source was not
tried.

## Source response

`GET /api/sources/{id}` **live**

```json
{
  "id": "source:...",
  "title": "Example Chat — Maintenance",
  "topics": [],
  "asset": {"file_path": null, "url": null},
  "full_text": "...",
  "embedded": true,
  "embedded_chunks": 12,
  "file_available": null,
  "created": "2026-01-01 10:00:00.000000+00:00",
  "updated": "2026-01-01 10:00:00.000000+00:00",
  "command_id": "command:...",
  "status": "completed",
  "processing_info": {"status": "completed", "result": {...}},
  "notebooks": ["notebook:..."]
}
```

`GET /api/sources?notebook_id=...&limit=...&offset=...` lists sources of a
notebook (`limit` max 100, `sort_by` one of `type|title|created|updated|insights_count|embedded`);
it has no `full_text`. **live**

## Updating and deleting

- `PUT /api/sources/{id}` accepts only `{"title": ..., "topics": [...]}`.
  Unknown fields (e.g. `content`) are silently ignored with 200. The embeddings
  are untouched: same chunks, same similarity scores before and after a title
  change. **live**
- There is no endpoint that replaces `full_text`. Updating a document means
  `DELETE` then `POST` (new id). **live + code**
- `DELETE /api/sources/{id}` → `{"message": "Source deleted successfully"}`;
  embeddings are removed too (the source no longer appears in vector or text
  search). Unknown id → 404. **live**
- Source titles appear in text search (`title` has a full-text index) but are
  not part of any chunk, so renaming does not affect vector search. **live + code**

## Chunking

Implemented in `open_notebook/utils/chunking.py` and called by
`embed_source_command`. **code**, behaviour confirmed **live** with a
1,400-token test document (12 chunks, contents as described below).

- Token counter: tiktoken `o200k_base`.
- Settings (environment of the open-notebook container, none set here):
  `OPEN_NOTEBOOK_CHUNK_SIZE` = 400 tokens, `OPEN_NOTEBOOK_CHUNK_OVERLAP`
  = 15 % = 60 tokens, `OPEN_NOTEBOOK_MIN_CHUNK_SIZE` = 5 tokens (smaller
  chunks are dropped when there are others).
- A whole document of ≤ 400 tokens is one chunk, regardless of headings.
- Content type: text sources have no file path, so it is detected by
  heuristics over the first 5,000 characters. Markdown wins when its score
  > 0.3; three or more headings alone score 0.35, so a Sarafan topic document
  with several `##` cards is detected as markdown without relying on links.
  Otherwise the text is split as plain text without regard for headings.
- Markdown splitting: langchain `MarkdownHeaderTextSplitter` on `#`, `##`,
  `###` with `strip_headers=False`, i.e. **every** `#`/`##`/`###` heading
  starts a new chunk. Small sections are never merged. Each section whose
  text exceeds 400 tokens is re-split by `RecursiveCharacterTextSplitter`
  (separators `\n\n`, `\n`, `. `, `, `, ` `) with 60-token overlap.

Observed on the live instance:

- A `##` card under 400 tokens became exactly one chunk with its heading,
  answer and link line. Cards are not cut and are not merged.
- The `#` document title has no body of its own and was glued to the front of
  the first card's chunk. Other chunks contain no document title and no
  parent heading (header metadata is discarded).
- Blank lines inside a section are collapsed; lines are joined with
  `"  \n"` (two spaces plus newline).
- `###` sub-headings inside a card split the card into separate chunks (the
  `##` part, then each `###` part). The same happens for any body line that
  starts with `# `, `## ` or `### `, e.g. text copied from a chat message:
  the part after it becomes a chunk without the card heading. Lines inside a
  fenced code block and `#tag` without a space do not split. **code**, checked
  by the reviewer with the container's `chunk_text` offline.
- A card of ~950 tokens of body text became: the heading alone as a
  tiny chunk (`"## Battery drains ..."`, 8 tokens), three body chunks without
  the heading (cut at `. `, so they start with `". "`), and the final
  paragraph plus link line as its own chunk. The heading line ended up
  separated from all of the body because the body was one long paragraph.

Implications for Sarafan's document layout:

- Keep each card well under 400 tokens including its link line (a card with a
  three-link `Sources:` line was ~100 tokens).
- Use `##` for cards and do not use `#`/`###` inside a card; use bold text or
  lists instead.
- Escape or strip a leading `#` followed by a space (up to three `#`) on any
  body line derived from chat text, so quoted messages cannot split a card.
- Make each card self-contained: since chunks lose the document title, repeat
  the topic or subject in the card heading or text if retrieval needs it.

## Search

### `POST /api/search`

Request: `{"query": ..., "type": "text" | "vector", "limit": 100,
"search_sources": true, "search_notes": true, "minimum_score": 0.2,
"notebook_id": ... | "notebook_ids": [...]}`. Scoping by notebook works. **live**

Vector response, grouped by source **live**:

```json
{
  "results": [
    {
      "id": "source:...",
      "parent_id": "source:...",
      "title": "Example Chat — Maintenance",
      "similarity": 0.72,
      "matches": [
        "## Door rattle at low speed  \nUsually the lock striker ...  \nSources: [msg 333](https://t.me/c/1000000001/333), ..."
      ]
    }
  ],
  "total_count": 1,
  "search_type": "vector"
}
```

- `matches` are full chunk texts, markdown links intact.
- `similarity` is the best chunk's cosine similarity; there is no per-match
  score. `results` (sources) are sorted by descending similarity in Python
  (`vector_search` in `open_notebook/domain/notebook.py`). **code**. Matches
  inside one result came back in descending similarity order, but the
  SurrealDB grouping does not guarantee it. **live**, ordering **unverified**.
- `limit` caps the number of **chunks** before grouping (`limit: 3` gave one
  source with 3 matches). **live + code**. Chunks are ordered by similarity
  before the cut (`ORDER BY similarity DESC LIMIT $match_count` in
  `fn::vector_search`, migration 24), so a search with `limit: k` returns
  exactly the k nearest chunks; insights are cut separately and could add up
  to k more. **code**
- The YAML frontmatter of a document is a chunk of its own and comes back in
  search results like a card. **live**. Sarafan therefore uploads documents
  without frontmatter or title: 5 synthetic documents with 73 cards gave
  exactly 73 chunks, and search returned only cards. **live**
- Insights and notes appear in the same list (notes have `id: "note:..."`).
  **code**

Text search response **live**:

```json
{"results": [{"id": "source:...", "parent_id": "source:...", "title": "...", "relevance": 7.94}],
 "total_count": 1, "search_type": "text"}
```

No content or highlight is returned, only the source id, title and BM25
relevance. It searches source titles, `full_text`, chunks, insights and
notes. **live + code**

### `POST /api/search/ask/simple` and `/api/search/ask`

Request: `{"question": ..., "strategy_model": "model:...",
"answer_model": "model:...", "final_answer_model": "model:...",
"notebook_id" | "notebook_ids"}`; all three model ids are required.

- `/ask/simple` returns `{"answer": "...", "question": "..."}`. With one
  notebook in scope and a Haiku model for all three roles it took ~10 s; the
  answer cited `[source:...]` ids and reproduced the Telegram message links
  from the chunk as markdown links. **live** (one call)
- `/ask` streams Server-Sent Events: `data: {"type": "strategy", ...}`,
  `{"type": "answer", "content": ...}`, `{"type": "final_answer", "content": ...}`,
  `{"type": "complete", "final_answer": ...}` or `{"type": "error", "message": ...}`.
  **code**, not called.

## Notes for the Sarafan client

- Create with `embed: false`; poll `GET /api/sources/{id}/status` until
  `completed` (`failed` is a failure); then `POST /api/embed` and poll
  `GET /api/commands/jobs/{command_id}` until `completed` with
  `result.success: true` (`failed`, `canceled`, or `success: false` is a
  failure); confirm with `GET /api/sources/{id}` showing
  `embedded_chunks > 0`. All with a timeout.
- Republishing a topic is create, wait, then delete the old source; store
  the new source id as soon as it exists.
- If the create call itself is cut off (timeout, dropped connection) after
  the server stored the source, the client never learns its id: the API
  has no idempotency key. **unverified**. Sarafan then lists the notebook's
  sources (`GET /api/sources?notebook_id=...`, pages of 100) and takes the
  one source it has not recorded whose title matches and whose `full_text`,
  once processed, equals exactly the text it uploaded; with several it
  stops and touches none. `full_text` keeps the upload byte for byte,
  trailing newline included. **live**
- Errors come as `{"detail": "..."}` with 400/404/500; request validation
  errors are FastAPI 422 with `detail` as a list.
