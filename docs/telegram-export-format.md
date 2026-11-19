# Telegram export format (`result.json`)

Reference for the JSON produced by Telegram Desktop's "Export chat history"
in machine-readable (JSON) mode, as Sarafan consumes it.

**Scope and provenance.** Everything below was derived from two exports,
both made without media files: export A, a private supergroup
(`"type": "private_supergroup"`) with over a hundred thousand messages
spanning several years, and export B, a public supergroup with forum topics
(`"type": "public_supergroup"`) with about 230 thousand messages spanning
several years. Unless stated otherwise, counts and shares refer to export A;
export B confirmed the structure except where noted.
Counts are given as rough orientation for those chats only. Statements marked
**unverified** were not observed in either export and come from general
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
| `type`     | string | `private_supergroup` and `public_supergroup` observed. Other values (`private_group`, `personal_chat`, channels, ...) are **unverified**. A forum is not marked here: a forum export has the same type and only differs by topic service messages. |
| `id`       | int    | Chat id. The same number appears in `from_id`/`actor_id` as `channel<id>` when the chat itself is the sender. It is the bare id without the Bot API `-100` prefix: message links are `https://t.me/c/<id>/<message id>` with this `id` used as is, and they open for members of the chat: verified manually by the chat owner for a private supergroup and for a public forum supergroup, where `https://t.me/c/<id>/<topic id>/<message id>` opens the message too. The top level has no username, even for a public chat, so username links cannot be built from the export alone. Username links (`https://t.me/<username>/<message id>`, and `https://t.me/<username>/<topic id>/<message id>` in a forum) are **unverified**: one try on a public forum supergroup did not open, possibly with a wrong username. |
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
| `text`           | string or array | always except [`rich_message`](#text-and-text_entities) | See [Text](#text-and-text_entities). |
| `text_entities`  | array  | always except `rich_message` | Possibly empty. |

Dates are non-decreasing in `id` order in both exports.

### Regular messages (`"type": "message"`)

| Field                  | Type          | Share of messages | Notes |
|------------------------|---------------|-------------------|-------|
| `from`                 | string / null | always present    | Display name of the sender at export time. `null` for deleted accounts (about 6.5%). |
| `from_id`              | string        | always            | `user<digits>` or `channel<digits>`. |
| `reply_to_message_id`  | int           | ~65%              | See [Replies](#replies). |
| `reply_to_peer_id`     | string        | very rare         | Present only when the reply target lives in another chat. |
| `via_bot`              | string        | very rare         | Message sent through an inline bot (export B only, 13 messages); never together with `inline_bot_buttons` there. |
| `edited`               | string        | ~39%              | Same format as `date`. |
| `edited_unixtime`      | string        | with `edited`     | Same format as `date_unixtime`. |
| `reactions`            | array         | ~29%              | See [Reactions](#reactions). |
| `forwarded_from`       | string / null | <1%               | See [Forwards](#forwards). |
| `forwarded_from_id`    | string        | most forwards     | `user<digits>` or `channel<digits>`. |
| `saved_from`           | string        | some forwards     | Name of an intermediate chat the forward came through. |
| `author`               | string        | rare              | Post signature; seen only on messages sent as the chat itself. |
| `inline_bot_buttons`   | array         | rare              | Array of rows, each row an array of `{type, text, data}`; only `type: "url"` seen. |
| `rich_message`         | object        | one message       | Export B only. Replaces `text` and `text_entities`, which are then **absent**. See [Text](#text-and-text_entities). |
| media fields           | various       | <1%               | See [Media](#media). |

Fields are **omitted** when they do not apply; they are not present with a
`null` value. The two exceptions observed are `from` (null for deleted
accounts) and `forwarded_from` (see [Forwards](#forwards)).

### Sender identity

- `from_id` is the stable key; `from` is a display name. Within export A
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

Exception: one message of export B had neither `text` nor `text_entities`
but a `rich_message` object instead:

```json
"rich_message": {
  "rtl": false,
  "part": false,
  "blocks": [{"type": "paragraph", "text": {"type": "plain", "text": "Example text"}}]
}
```

Only `paragraph` blocks with `plain` text were seen; other block and text
types are **unverified**.

`text_entities` is always an array of objects that cover the whole text in
order. Plain runs appear as `{"type": "plain", "text": ...}`. In every
message of export A, concatenating `text_entities[].text` gives exactly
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
| `custom_emoji`   | `document_id` (string)     | Premium custom emoji; `text` is the fallback emoji. `document_id` was an empty string in export A (media not exported). |

Entities do not nest: nested formatting is flattened into consecutive runs.
Other entity types that Telegram defines are **unverified**; unknown types
should be treated as plain text.

## Links between messages

### Replies

- `reply_to_message_id` (int) is the `id` of the replied-to message in the
  same chat.
- The target always has a smaller `id` than the reply.
- About 7% of replies point to an `id` that is **not in the export**
  (deleted message, or older than the history available to the exporter);
  under 1% in export B. Treat a missing target as "reply to unknown", not as
  an error.
- In a non-forum chat no reply pointed at a service message. In a forum the
  only service targets are `topic_created` messages, and such a "reply"
  means "posted in that topic" (see [Forum topics](#forum-topics)).
- When `reply_to_peer_id` (`channel<digits>`) is present, the
  `reply_to_message_id` refers to a message in **that other chat**, and must
  not be resolved inside this export. In export B every such id also existed
  as an unrelated message of the export, so resolving it locally would link
  the wrong message.

Replies are only what the client recorded: many answers in a discussion are
sent without a reply link.

### Forwards

- `forwarded_from`: display name of the original author or channel. It can
  be `null`; in export A every such forward still had a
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

Verified on export B. Export A (not a forum) has no topic data at all.

**No message carries a topic field.** The topic is implied only by the reply
link:

- A topic starts with a `topic_created` service message (see
  [Service messages](#service-messages-type-service)); its `id` is the topic
  id and its `title` the topic name.
- A message posted in a topic without replying to anyone has
  `reply_to_message_id` equal to the `topic_created` id (about 46% of all
  messages in export B). This is not a real reply.
- A real reply inside a topic points at the replied message only; the topic
  id is **not exported**. The topic is recovered by walking the reply chain
  up to a `topic_created` message (chains were up to 30 links deep).
- In export B this resolved about 85% of messages to a topic. About 1% were
  lost because the chain hit an id absent from the export, and under 0.1%
  ended in a reply to another chat (`reply_to_peer_id`).
- The remaining ~14% have a chain that ends at a message without
  `reply_to_message_id`: the **General** topic, or history from before the
  chat became a forum. There is no marker for either: no topic with id 1,
  no reply to id 1, no service action for enabling forum mode. The first
  `topic_created` is the only hint of when the forum started (several topics
  were created at that moment). In export B, messages without a reply field
  occur in roughly equal numbers before and after it, and stop entirely
  some months later, while traffic continues in the other topics (cause,
  such as General being hidden, is **unverified**).
- Whether a reply can cross topics cannot be seen in the export: a reply
  quoting a message of another topic would be attributed to the quoted
  message's topic by the chain walk (**unverified** whether Telegram allows
  it). Some replies after the forum start point at pre-forum messages; their
  topic cannot be recovered.
- `topic_created` ids never collide with ordinary messages: they are ids of
  service messages, and no other kind of service message was a reply or pin
  target. A real reply to the topic's first message cannot be told apart
  from a plain post in the topic.

Closed, reopened, hidden or deleted topics left no trace (no such actions);
every topic in export B had messages. Whether a deleted topic's messages
remain in the export is **unverified**.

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
| `migrate_from_group`  | `title`               | Basic group upgraded to a supergroup (first message of the history in both exports). |
| `topic_created`       | `title`               | Forum topic created. Its `id` is the topic id. No reply field, no icon field. |
| `topic_edit`          | `new_icon_emoji_id` (int) | Topic icon changed. Has **no** reply field and no `title`, so it cannot be linked to its topic. A rename (`topic_edit` with `title`) did not occur and is **unverified**. |
| `proximity_reached`   | `from`, `from_id`, `to`, `to_id`, `distance` (int) | Live-location proximity alert. Has **no** `actor` / `actor_id`. |

- `null` entries in `members` are deleted accounts; they occur in both
  `invite_members` and `remove_members`.
- `actor` is `null` for deleted accounts; `actor_id` is present on every
  action except `proximity_reached` (`user<digits>` or `channel<digits>`).
- `title` is carried by `edit_group_title`, `migrate_from_group`,
  `topic_created`, and also by regular audio messages (track title).
- Whether `topic_created.title` is the name at creation or at export time is
  **unverified**; a topic may have been renamed since.
- Other actions (`create_group`, `topic_closed`, `phone_call`, ...) are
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
| Location | `location_information` object | `latitude`, `longitude` (numbers); live locations also have the message-level sibling `live_location_period_seconds` |
| Voice message | `media_type: "voice_message"` | export B only; file fields, `duration_seconds` |
| Round video | `media_type: "video_message"` | export B only; same as video |
| Audio file | `media_type: "audio_file"` | export B only; file fields, `duration_seconds`, `performer`, `title` |
| Poll | `poll` object | `question`, `closed` (bool), `total_voters` (int), `answers[]` of `{text, voters, chosen}` |

- Media messages may have a caption in `text`, or an empty `text`.
- Venues, dice, games and invoices did not occur and are **unverified**.
- Contacts carry real phone numbers and must never be copied into documents.

## Dates and time zone

- `date` and `edited` are **local time of the machine that made the export**,
  with no offset marker. In export A `date` equals `date_unixtime`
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
- **Forum "replies":** in a forum, a reply to a `topic_created` id is a
  plain post in that topic; the topic of a real reply needs a chain walk.
- **Text may be absent:** a `rich_message` message has no `text` and no
  `text_entities`.
- **Text shape:** always read `text_entities`; `text` switches between
  string and array.
- **Edited history is lost:** only the latest version of a message exists.
- **Display names are not keys:** key people by `from_id`, never by
  `from`; a name may differ between exports (**unverified**).
- **Personal data** appears in `from`, `mention_name`, `phone`, `email`,
  `bank_card`, contact and location fields, `audio_file` `performer`, and
  the `from`, `to` and `to_id` of `proximity_reached` service messages.
