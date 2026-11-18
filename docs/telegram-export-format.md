# Telegram export format (`result.json`)

Reference for the JSON produced by Telegram Desktop's "Export chat history"
in machine-readable (JSON) mode, as Sarafan consumes it.

**Scope and provenance.** Everything below was derived from a single export of
a single chat: a private supergroup (`"type": "private_supergroup"`) with
over a hundred thousand messages spanning several years, exported without
media files.
Counts are given as rough orientation for that chat only. Statements marked
**unverified** were not observed in that export and come from general
knowledge of the format; code must not rely on them without a fixture that
confirms them. All example values in this document are invented.

## Top level

```json
{
  "name": "Example Chat",
  "type": "private_supergroup",
  "id": 1234567890,
  "messages": [ ... ]
}
```

| Field      | Type   | Notes |
|------------|--------|-------|
| `name`     | string | Chat title at export time. |
| `type`     | string | Only `private_supergroup` observed. Other values (`public_supergroup`, `private_group`, `personal_chat`, channels, ...) are **unverified**. |
| `id`       | int    | Chat id. The same number appears in `from_id`/`actor_id` as `channel<id>` when the chat itself is the sender. It is the bare id without the Bot API `-100` prefix: message links for a private supergroup are `https://t.me/c/<id>/<message id>` with this `id` used as is (verified manually by the chat owner for a private supergroup). Links for public chats (`https://t.me/<username>/<message id>`) are **unverified**. |
| `messages` | array  | All messages, ordered by `id`. |

The file is a single JSON object, so it must be parsed with a streaming
parser (`ijson`, path `messages.item`) rather than loaded whole.

## Message objects

Every element of `messages` has `type`, which is either `"message"`
(about 99%) or `"service"` (about 1%).

### Fields common to both types

| Field            | Type   | Presence | Notes |
|------------------|--------|----------|-------|
| `id`             | int    | always   | Strictly increasing through the array. Gaps exist (deleted messages). |
| `type`           | string | always   | `message` or `service`. |
| `date`           | string | always   | `YYYY-MM-DDTHH:MM:SS`, no offset. See [Dates and time zone](#dates-and-time-zone). |
| `date_unixtime`  | string | always   | Unix seconds as a **string** of digits, not a number. |
| `text`           | string or array | always | See [Text](#text-and-text_entities). |
| `text_entities`  | array  | always   | Possibly empty. |

Dates are non-decreasing in `id` order in this export.

### Regular messages (`"type": "message"`)

| Field                  | Type          | Share of messages | Notes |
|------------------------|---------------|-------------------|-------|
| `from`                 | string / null | always present    | Display name of the sender at export time. `null` for deleted accounts (about 6.5%). |
| `from_id`              | string        | always            | `user<digits>` or `channel<digits>`. |
| `reply_to_message_id`  | int           | ~65%              | See [Replies](#replies). |
| `reply_to_peer_id`     | string        | very rare         | Present only when the reply target lives in another chat. |
| `edited`               | string        | ~39%              | Same format as `date`. |
| `edited_unixtime`      | string        | with `edited`     | Same format as `date_unixtime`. |
| `reactions`            | array         | ~29%              | See [Reactions](#reactions). |
| `forwarded_from`       | string / null | <1%               | See [Forwards](#forwards). |
| `forwarded_from_id`    | string        | most forwards     | `user<digits>` or `channel<digits>`. |
| `saved_from`           | string        | some forwards     | Name of an intermediate chat the forward came through. |
| `author`               | string        | rare              | Post signature; seen only on messages sent as the chat itself. |
| `inline_bot_buttons`   | array         | rare              | Array of rows, each row an array of `{type, text, data}`; only `type: "url"` seen. |
| media fields           | various       | <1%               | See [Media](#media). |

Fields are **omitted** when they do not apply; they are not present with a
`null` value. The two exceptions observed are `from` (null for deleted
accounts) and `forwarded_from` (see [Forwards](#forwards)).

`via_bot` (message sent through an inline bot) is **unverified**: it did not
occur in this export.

### Sender identity

- `from_id` is the stable key; `from` is a display name. Within this export
  every `from_id` has exactly one `from` value (the name at export time).
  Whether the name differs between two exports of the same chat is
  **unverified** but expected; key people by `from_id`.
- `from_id = "user<digits>"`: an ordinary account (or a bot, see Pitfalls).
- `from_id = "channel<chat id>"`: the message was posted as the group itself
  (anonymous admin). `from` then equals the top-level `name`, and `author` may carry
  an admin signature.
- `from_id = "channel<other id>"`: the message was posted by another
  channel, either "send as" a channel or an automatic post from a linked
  channel (which of the two is **unverified**).

## Text and `text_entities`

`text` has two shapes:

1. **String** (about 90% of messages, including every service message).
   Plain text without formatting. Empty string `""` for media-only messages
   and all service messages.
2. **Array** (about 10%) whenever the text has at least one non-plain
   entity. Elements are either plain strings or objects
   `{"type": ..., "text": ..., ...}`.

```json
"text": [
  "Try the service at ",
  {"type": "link", "text": "https://example.org/parts"},
  ", ask ",
  {"type": "mention", "text": "@example_user"}
]
```

`text_entities` is always an array of objects that cover the whole text in
order. Plain runs appear as `{"type": "plain", "text": ...}`. In every
message of this export, concatenating `text_entities[].text` gives exactly
the flattened `text`, so **`text_entities` alone is sufficient** to rebuild
the text and should be preferred over `text`. A string `text` has only
`plain` entities (or none when the text is empty).

### Entity types observed

| `type`           | Extra keys                 | Meaning |
|------------------|----------------------------|---------|
| `plain`          |                            | Unformatted run. |
| `link`           |                            | Bare URL; the URL is the `text`. |
| `text_link`      | `href`                     | Link text with a hidden URL in `href`. |
| `mention`        |                            | `@username`. |
| `mention_name`   | `user_id` (int)            | Mention of a user without a username; `text` is the display name. |
| `hashtag`        |                            | `#tag`. |
| `cashtag`        |                            | `$TAG`. |
| `bot_command`    |                            | `/command`. |
| `email`          |                            | E-mail address. |
| `phone`          |                            | Phone number. |
| `bank_card`      |                            | Card number auto-detected by the client. |
| `bold`, `italic`, `underline`, `strikethrough`, `spoiler` | | Formatting. |
| `code`           |                            | Inline code. |
| `pre`            | `language` (string)        | Code block. `language` was empty in every occurrence; non-empty values are **unverified**. |
| `blockquote`     | `collapsed` (bool)         | Quote block. |
| `custom_emoji`   | `document_id` (string)     | Premium custom emoji; `text` is the fallback emoji. `document_id` was an empty string in this export (media not exported). |

Entities do not nest: nested formatting is flattened into consecutive runs.
Other entity types that Telegram defines are **unverified**; unknown types
should be treated as plain text.

## Links between messages

### Replies

- `reply_to_message_id` (int) is the `id` of the replied-to message in the
  same chat.
- The target always has a smaller `id` than the reply.
- About 7% of replies point to an `id` that is **not in the export**
  (deleted message, or older than the history available to the exporter).
  Treat a missing target as "reply to unknown", not as an error.
- No reply pointed at a service message in this export.
- When `reply_to_peer_id` (`channel<digits>`) is present, the
  `reply_to_message_id` refers to a message in **that other chat**, and must
  not be resolved inside this export.

Replies are only what the client recorded: many answers in a discussion are
sent without a reply link.

### Forwards

- `forwarded_from`: display name of the original author or channel. It can
  be `null`; in this export every such forward still had a
  `forwarded_from_id` (likely a deleted account, **unverified**).
- `forwarded_from_id`: present for most forwards. It is absent when the
  original sender hides their account in forwards; then `forwarded_from`
  holds only a name string, and the sender cannot be linked to an id.
- `saved_from`: optional; usually equal to `forwarded_from`, sometimes
  different (the chat the message was forwarded through).
- No original date or original message id of a forwarded message is
  exported.
- A forward may have empty text (media forward).

### Edits

- `edited` / `edited_unixtime` record only the time of the **last** edit.
- Only the final text is exported; earlier versions are not available.
- `edited` is never earlier than `date`.

## Reactions

```json
"reactions": [
  {
    "type": "emoji",
    "count": 5,
    "emoji": "👍",
    "recent": [
      {"from": "Example Person", "from_id": "user1000000001", "date": "2024-05-01T10:00:00"},
      {"from": null, "from_id": "user1000000002", "date": "2024-05-01T10:05:00"}
    ]
  }
]
```

- One element per distinct reaction, with an exact total in `count`.
- Only `"type": "emoji"` was observed; `emoji` holds the emoji string, which
  can be several code points long. Custom-emoji and paid reactions are
  **unverified**.
- `recent` lists at most 3 reactors with name, id and date. It is often
  shorter than `count` and is sometimes missing entirely, so it cannot be
  used to count reactors. `from` in `recent` is `null` for deleted accounts.
  Reactors can be `channel<digits>` too.
- Reactions are counts of emoji, not a sentiment; mapping an emoji to
  "agree"/"disagree" is the consumer's decision.

## Stickers and emoji

- A sticker is a message with `media_type: "sticker"`, `sticker_emoji` (the
  emoji associated with the sticker), the usual file fields and `mime_type`
  such as `application/x-tgsticker` (animated) or `image/webp` (static).
  Its `text` is empty.
- Plain emoji inside text are ordinary characters in `text`; premium custom
  emoji are `custom_emoji` entities.
- Emoji reactions are described above.

## Forum topics

**Not present in this export.** No message carries a topic field and there
are no `topic_created` / `topic_edit` service actions, because the chat is
not a forum.

**Unverified:** in exports of forum supergroups, messages in a topic are
believed to reference the topic's creation service message through
`reply_to_message_id`, and the creation message has `action:
"topic_created"` with a `title`. If so, a "reply" to a `topic_created`
message means "posted in that topic", not a real reply. Sarafan must treat
topic support as optional and verify it on a real forum export first.

## Service messages (`"type": "service"`)

Service messages have `actor`, `actor_id`, `action`, an empty `text` and
empty `text_entities`. They carry no discussion content.

| `action`              | Extra fields          | Meaning |
|-----------------------|-----------------------|---------|
| `join_group_by_link`  | `inviter` (string)    | User joined via an invite link. |
| `invite_members`      | `members` (array of string or null) | Members added. |
| `remove_members`      | `members`             | Members removed. |
| `pin_message`         | `message_id` (int)    | Message pinned; `message_id` is the pinned message. About 11% point to an id absent from the export. |
| `edit_group_title`    | `title`               | Chat renamed. |
| `migrate_from_group`  | `title`               | Basic group upgraded to a supergroup (first message of the history). |

- `null` entries in `members` are deleted accounts; they occur in both
  `invite_members` and `remove_members`.
- `actor` is `null` for deleted accounts; `actor_id` is always present
  (`user<digits>` or `channel<digits>`).
- Other actions (`create_group`, `topic_created`, `phone_call`, ...) are
  **unverified**; unknown actions should be skipped.

## Media

The export was made without media files, so every file path is replaced by
the placeholder string
`"(File not included. Change data exporting settings to download.)"`.
Code must not assume that `photo`, `file` or `thumbnail` is a usable path.

| Kind | How to recognise it | Fields |
|------|---------------------|--------|
| Photo | `photo` present, no `media_type` | `photo`, `photo_file_size`, `width`, `height` |
| Video | `media_type: "video_file"` | `file`, `file_name` (may be absent), `file_size`, `mime_type`, `duration_seconds`, `width`, `height`, `thumbnail`, `thumbnail_file_size` |
| Animation (GIF) | `media_type: "animation"` | same as video |
| Sticker | `media_type: "sticker"` | `file`, `file_name`, `file_size`, `mime_type`, `sticker_emoji`, `width`, `height`, `thumbnail`, `thumbnail_file_size` |
| Document | `file` present, no `media_type` | `file`, `file_name`, `file_size`, `mime_type`; optionally `thumbnail`, `thumbnail_file_size`, `width`, `height` |
| Contact | `contact_information` object | object keys `first_name`, `last_name`, `phone_number`; optionally the message-level siblings `contact_vcard` (file placeholder) and `contact_vcard_file_size` |
| Location | `location_information` object | `latitude`, `longitude` (numbers) |
| Poll | `poll` object | `question`, `closed` (bool), `total_voters` (int), `answers[]` of `{text, voters, chosen}` |

- Media messages may have a caption in `text`, or an empty `text`.
- Voice messages, round videos, audio files, venues, dice, games and
  invoices did not occur and are **unverified** (expected `media_type`
  values: `voice_message`, `video_message`, `audio_file`).
- Contacts carry real phone numbers and must never be copied into documents.

## Dates and time zone

- `date` and `edited` are **local time of the machine that made the export**,
  with no offset marker. In this export `date` equals `date_unixtime`
  shifted by the same whole-hour offset for every message, i.e. the offset
  is a property of the exporter, not of the chat.
- A different export of the same chat made on another machine (or across a
  DST change on the same machine) can shift every `date` string. **Use
  `date_unixtime` / `edited_unixtime` as the source of truth** and convert
  explicitly.
- `reactions[].recent[].date` has the same local format and has no unixtime
  counterpart.

## Pitfalls

- **Deleted accounts:** `from: null` with an ordinary `from_id`
  (`user<digits>`); the text is kept. The literal string `"Deleted Account"`
  did not occur in `from`, `actor`, `members[]`, `forwarded_from` or
  `saved_from`. Messages of one deleted account still share a `from_id`.
  The same `null` appears in `actor`, `members[]` and
  `reactions[].recent[].from`; in `recent[].from` the string
  `"Deleted Account"` also occurred once (cause **unverified**: a
  client-rendered label or a user-chosen name). Do not rely on either form
  alone to detect deleted accounts.
- **Empty `from` is not "no sender":** every regular message has `from_id`.
- **Group as sender:** messages with `from_id = channel<chat id>` are posted
  anonymously by admins; they are not from a channel subscriber.
- **Bots:** the export has no bot flag. Bot messages look like user messages
  (`from_id: user<digits>`); the only hints are `inline_bot_buttons`, a
  display name, or knowledge of the bot's id. Unverified beyond that.
- **Numbers as strings:** `date_unixtime` and `edited_unixtime` are strings;
  `id`, `reply_to_message_id`, `message_id`, `user_id` and sizes are ints;
  `custom_emoji.document_id` is a string.
- **Missing reply targets:** handle replies to ids absent from the export.
- **Text shape:** always read `text_entities`; `text` switches between
  string and array.
- **Edited history is lost:** only the latest version of a message exists.
- **Display names are not keys:** key people by `from_id`, never by
  `from`; a name may differ between exports (**unverified**).
- **Personal data** appears in `from`, `mention_name`, `phone`, `email`,
  `bank_card`, contact and location fields.
