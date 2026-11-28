# Decisions

A journal of the turns this project took: what was tried, what the numbers
said, what changed. Entries are added when a decision is made; `Result` is
filled in only after it has been measured. Failed attempts stay in.

Numbers come from two real chat exports that never enter the repository:
chat A (plain supergroup, 143k messages) and chat B (forum, 231k messages).
"Synthetic" is the generated chat from `sarafan.synth`.

## 2026-11-18. The prefilter is not where the savings are

Expected: dropping service messages, stickers, bots and media without text
would cut a noticeable share of the chat before any model call.
Measured: chat A kept 142,911 messages and dropped 1,732 (1.2%). The rule
"a few words, no reply" would drop another 2,125 (1.5%).
Decision: the prefilter stays a cheap hygiene step. The number of model
calls is decided by how messages are grouped, not by filtering.

## 2026-11-18. In a forum, half of the "replies" are not replies

Tried: treating `reply_to_message_id` as a reply everywhere.
Measured on chat B: 45.8% of messages "reply" to the service message that
created a topic; this is how the export marks a post in a topic. The topic
of a real reply is found only by walking the reply chain: 85.4% of messages
resolve to a topic, 13.6% have none (General or pre-forum history), 1.0%
are lost to a deleted message in the chain.
Changed to: a topic id on every message, resolved at ingest; a post in a
topic is stored without a reply. Without this, a rule "a reply joins its
target's episode" would have glued a 36,000-message topic into one episode.

## 2026-11-18. Cutting long episodes broke the link the rules protect

Tried: episodes built by rules (a linked reply joins its target; an unlinked
message joins the most recently active episode within 30 minutes), then any
episode over 40 messages cut at its largest pause.
Measured: a late reply creates the largest pause itself, so the cut removed
it from its question. Chat A: 16,489 of 86,840 linked replies separated from
their target; the longest uncut chain was 13,124 messages.
Changed to: cut at the largest pause that no reply link crosses.
Result: separated replies 16,489 -> 13,742 on chat A and 8,728 -> 4,992 on
chat B, but single-message episodes rose from 19.8% to 28.3% on chat A. The
fix moved the damage from linked replies to unlinked ones.

## 2026-11-18. Tuning the rules trades one error for another

Tried: a metric that needs no labels (hide the link of a seeded 10% of
replies and check whether each still lands in its target's episode) and a
grid over the rule settings on both chats.

| Setting (chat A / chat B)            | Hidden reply found | Linked reply separated | Episodes        |
|--------------------------------------|--------------------|------------------------|-----------------|
| Rules as first written               | 66% / 66%          | 15.5% / 4.9%           | 15,029 / 26,152 |
| Close an episode after 20 messages   | 55% / 59%          | 0.9% / 0.1%            | 10,344 / 24,236 |
| Also a 10-minute window for joining  | 53% / 51%          | 0.9% / 0.1%            | 15,150 / 31,296 |

A longer window scores best on the hidden-reply metric (68-70%) only by
merging everything: on the synthetic chat 75% of its episodes mix
conversations.
Decision: close after 20 messages became the default. No setting gets an
unlinked reply to its question in more than about two thirds of cases; that
is the ceiling of rules that never read the text.

## 2026-11-18. Windows instead of guessed boundaries

Owner's review of 50 random episodes per chat: chat A shows piles of
unrelated questions in one episode (many questions, few answers); chat B,
where topics split the stream and replies are mostly linked, reads well.
Also measured: the whole text of a chat is a few million tokens, well under
a dollar per pass on the default model, so saving model calls no longer
justifies poor boundaries.
Changed to: the model reads overlapping windows of 60 consecutive messages
(overlap 20) per topic, with the reply thread of every window message
attached as context in both directions, and decides itself who answers
whom. Cards are anchored at the question message and merged across
overlapping windows.
Kept: episodes remain a selectable unit, because on chat B they worked. The
1% sample runs with both units on both chats.
Result, placement only (no model involved yet):

| Chat A / chat B                         | Episodes      | Windows         |
|-----------------------------------------|---------------|-----------------|
| Hidden reply in the same unit as target | 55% / 59%     | 88.5% / 95.4%   |
| Linked reply separated from its target  | 0.9% / 0.1%   | 0 / 0           |
| Units to send to the model              | 10,344 / 24,236 | 3,573 / 5,236 |
| Synthetic: question and answer together | 80%           | 100%            |

Text to send: 15.4M and 12.6M tokens with reply threads attached, about \$1.5 and
\$1.3 of input on the default model.
Caveat: for windows this is an upper bound. A window puts the answer next
to the question; whether the model pairs them correctly is measured by the
1% sample and the evals, not by this table.

## 2026-11-18. The cache key must contain the request, not only its subject

Tried: caching model answers by episode hash, prompt version and model.
Found in review: the topic list is part of the instructions but not of the
key, so after the owner edits the topics every card would silently come
back from the cache with the old ones.
Changed to: the LLM layer itself adds a hash of the instructions, the
response schema and the provider options to the key, so no stage can forget.
Cost: editing the topic list re-extracts every card of the chat.

## 2026-11-18. The first real sample: output decides the cost, and speed the schedule

Tried: `sarafan cards --sample 1%` on windows, both real chats, default
model at low effort.

| 1% of windows              | Chat A  | Chat B  |
|----------------------------|---------|---------|
| Windows sent               | 36      | 52      |
| Cards                      | 307     | 275     |
| Cards per window           | 8.5     | 5.3     |
| Windows without cards      | 0       | 2       |
| Cards over 400 tokens      | 3       | 4       |
| Input / output tokens      | 333k / 137k | 354k / 98k |
| Cost of the sample         | \$0.093  | \$0.070  |
| Projected full run         | \$9.22   | \$7.08   |

Found: the earlier estimate of \$1.5 per chat counted input only. Cards are
long structured output, output tokens cost five times more, so output is
most of the bill. The number of cards is therefore the main cost lever, and
8.5 cards per window with no empty window on chat A may mean the prompt is
too generous; the owner's review of the sample decides.
Found: requests went one at a time, about 17 seconds per window, which is
about 17 hours for one chat.
Changed to: requests are sent concurrently (setting `[llm] concurrency`).
Result: 103 requests in 60 seconds and 230 in 89 seconds at concurrency 8,
against about 17 seconds per request before.

## 2026-11-18. Answers in the wrong language: fix the prompt, keep a check

Found by reading the first sample: the question of a card was in the chat's
language and the answer in English in 30 of 307 cards on chat A and 54 of
276 on chat B (windows; about the same share on episodes). The prompt
contained English phrasing examples and the model copied them.
Changed to: prompt v2 without the English examples, plus a check in code: a
card field with 20 or more letters, most of them in another script than the
messages, is invalid and the request is repeated.

| Same 1% of windows, chat A / chat B | Prompt v1  | Prompt v2  |
|--------------------------------------|------------|------------|
| Answers in the wrong language        | 30 / 54    | 0 / 0      |
| Requests repeated by the check       | none       | 2 / 6      |
| Cards per window                     | 8.5 / 5.3  | 9.0 / 5.4  |
| Projected full run                   | \$9.22 / \$7.08 | \$10.92 / \$9.12 |

Result: the prompt change did almost all of the work; the check caught the
remaining 8 answers at the price of 8 extra requests. Volume did not go
down: what deserves a card is a separate question, still open.

## 2026-11-19. Windows for both chats; duplicates are a later stage

Owner's review of the prompt v2 samples: cards from windows read much better
than cards from episodes on both chats, including chat B where episodes had
looked good. Episodes left half of chat B's units without any card (49%;
24% on chat A), windows almost none.
Decision: `unit = "windows"` for both chats. The volume (9.0 and 5.4 cards
per window) is accepted and the card definition stays as it is.
Known weakness: some cards repeat each other. Merging inside a window and
across overlapping windows exists; the same question asked again elsewhere
in the chat is not merged. A deduplication stage is planned after the full
run, so that its effect on search can be measured rather than assumed.

## 2026-11-19. One recording of an eval is not a measurement

These figures describe the earlier 65-fact synthetic fixture. The current
committed snapshot uses 80 facts and has its own recorded metrics.

Tried: public evals on the synthetic chat (65 planted facts) with one
recorded run per prompt version; CI replays it and fails on a metric drop.
Found when the cache had to be recorded again for the same prompt: recall
0.969 -> 1.000 and noise 0.030 -> 0.069. Nothing had changed but the run;
this is the model's own variance, as large as the difference a prompt
change would be judged by.
Changed to: a prompt version is recorded three times, the mean and spread
of every metric are stored, and `sarafan eval diff` compares means and
marks a difference that lies inside the spread. CI still replays one
committed recording, which is deterministic.
Also tightened on the way: a card counts for a planted fact only if it
relies on an answer message (a card built on the question alone is noise),
and the check fails when a count it divides by falls to zero, so a metric
cannot pass while measuring nothing.
Result for prompt v2, three runs: recall 0.995 (spread 0.015), noise 0.090
(0.014), topic match 0.820 (0.062).

## 2026-11-19. Publishing: every finding was about deleting too much

`sarafan publish` is the first stage that changes something outside the
machine, and open-notebook cannot update a source in place: re-publishing
is create, wait for embeddings, delete the old one. Tests passed at every
step; review found six ways to damage the notebook, each reproduced before
it was fixed.

- A code fence inside a card stopped open-notebook from splitting by
  headings until the end of the document: 5 cards became 2 search chunks.
  Checked with the splitting function from the open-notebook container.
- A source left by an interrupted run was deleted while its embedding job
  was still writing chunks, leaving chunks in search that belong to no
  source and that nothing can find again.
- After a topic change and a card run stopped by the budget, publishing
  rebuilt all documents from the finished part and deleted the sources of
  topics that looked empty. It now refuses without `--partial`.
- Two chats writing documents to one folder shared one file list, so the
  second deleted the files of the first.
- After a failed create, a source was taken over by its title alone, which
  could adopt an old leftover with other text, or the owner's own source.
  It is now taken only when its full text equals what was uploaded.
- Any error while asking for an embedding job's status was read as "the job
  is over". A busy server would have made us delete a source in the middle
  of embedding.

Decision kept through all of them: `sarafan` deletes only what it recorded
creating, and when it cannot tell whether something is finished, it leaves
it and says so.
Also decided: a card that mentions a participant by username or full name
is left out of documents by default and listed by id for the owner.

## 2026-11-19. First full run: the sample was right, the synthetic chat was not enough

Ran: chat B in full on windows, prompt v2, 16 requests at a time.

| Chat B, 231k messages         | Forecast from the 1% sample | Full run |
|-------------------------------|-----------------------------|----------|
| Cost                          | \$9.12                       | \$9.04    |
| Windows                       | 5,236                       | 5,236, 10 failed |
| Cards after merging overlaps  | about 23,000                | 22,857   |
| Time                          | not estimated               | 63 minutes |

The 1% sample predicted the cost within one percent. Three things showed
up only at full size, none of them on the synthetic chat:

- The language check compared a card with the script of its own window. In
  a chat full of Latin model names and error codes it rejected good cards
  and asked the model again in one window out of eight (630 retries).
  Changed to the script of the whole chat; an owner who sets `language` in
  the chat settings gets the language named in the prompt and a strict
  check.
- With authors shown, the line naming them took cards over the 400-token
  limit of one search chunk: 564 cards over the limit without authors,
  1,667 with them. A person's own link was replaced by the number of a
  message already linked in the card: 785. Still 221 too many; being fixed.
- The owner's open-notebook embeds through a cloud provider with a daily
  free quota. Publishing got `--only`, `--limit` and a per-run document
  limit, stops cleanly when embedding fails or stalls, and takes over a
  source that finished embedding after the timeout instead of embedding it
  again.

First published topic (227 cards): the owner searched it with their own
questions and found the answers. Not measured yet: the private eval set.
Lesson for the evals: the synthetic chat needs long conversations with many
participants and windows dominated by Latin terms, or it will keep passing
what real chats break.

## 2026-11-19. Repeated cards: the model groups, a second request merges

Why: the owner's open-notebook embeds on a free daily quota, so the card
count is the cost of publishing, and chat B (22,857 cards) repeats itself.
Lexical similarity of questions misses paraphrases ("which oil" asked again
as "what engine oil fits, and how much"), so the model decides what is the
same question.

Decision: `sarafan dedup`, inside each topic. The model reads a topic's
questions in date order and returns groups; a topic of up to two portions
of 400 cards is one request, a larger one a request per pair of portions,
so every two cards meet once (chat B: 79 grouping requests, about \$0.25).
Groups joined across requests that no answer held whole, or above eight
cards, are grouped again on their own. One request per group sees the full
cards and writes the merged card; it may keep any card apart, and our code
adds up the counts, spans the dates and keeps every message id. Estimate
for chat B: about \$0.9 and 13 minutes, if a fifth of the cards repeat.

First measurement, synthetic chat (ten planted repeats, five near misses,
portions of 6 so the small topics are grouped in pairs of portions, three
live runs): 88% of the planted repeat pairs merged, no wrong merge, no near
miss merged, both contradicting repeats marked disputed. The first prompt
grouped only questions one answer would "fully" answer and missed two
paraphrases that asked a little more; grouping now leans toward recall,
and the merge request kept every wrongly grouped pair apart.

Not measured: recall on a topic of a thousand cards, which the synthetic
chat cannot show. `dedup --compare 400,100 --topic T` counts what the two
portion sizes find on a real topic, to choose the default; and the private
eval before and after.

## 2026-11-19. Deduplication: built, measured, kept out of the pipeline

Why: 22,857 cards from one chat, the owner sees repeats, and every card
costs embedding quota on upload.
Tried: `sarafan dedup`. Inside a topic the model groups cards by their
question texts (in portions, every pair of portions in one request), then a
second request per group reads the full cards and either writes one merged
card or keeps cards apart.
Synthetic chat, three runs: 0.88 of planted repeats merged, no wrong merge,
no near-miss merged.
Real chat, one topic of 1,956 cards, two portion sizes:

| Portion size                 | 400     | 100     |
|------------------------------|---------|---------|
| Groups proposed              | 107     | 370     |
| Merged whole / split / kept apart | 64 / 23 / 20 | 135 / 62 / 173 |
| Cards after                  | 1,780 (-9%) | 1,661 (-15%) |
| Merged pairs                 | 329     | 476     |

The two sizes share 90 merged pairs. The confirming step is strict and
rejects up to half of the proposed groups, so precision looks fine; the
grouping step finds real repeats but a different subset each time. Scanning
hundreds of short questions in one request is a poor way to find pairs.
Not tried: candidates from embeddings (nearest neighbours inside a topic,
same confirming step), which would be deterministic and cost cents, but
needs an embedding endpoint of its own.
Decision (owner): a 9-15% reduction does not justify the extra cost and
moving parts. The code stays as an experimental command, off by default;
publishing uses original cards unless the chat opts in.
Lesson: the synthetic eval said 0.88 because its topics are tiny; only the
comparison of two settings on a real topic showed the instability. A check
that runs the same step twice with different settings and compares the
answers costs little and needs no labels.

## 2026-11-20. One message can anchor several cards

The first implementation matched candidates across windows by normalized
question text or nested evidence sets of the same kind. Review found that
different wording, kinds, or partially overlapping evidence could leave
duplicates, while nested evidence could merge distinct questions.

The maximum number of candidates any one window produced at an anchor
sets the number of slots. For a single slot, every candidate merges into
it. When there are several slots, the earliest window with that many
candidates defines them. Each other window assigns its candidates to
those slots one to one, preferring equal normalized questions and then
more shared evidence. Each slot keeps the candidate citing the most
messages, with ties going to the earlier window and then candidate position.

Order the defining candidates by their earliest evidence message after
the anchor that is exclusive to their slot, then by normalized question,
evidence IDs, and candidate position. The first slot keeps the existing
`chat:anchor` ID. Further slots use `chat:anchor:slot`. Changes to the
winning candidate from another window leave those IDs in place.

Publish builds one block per card and applies the usual visibility rules
to each. Review uses the full ids and shows the candidates actually dropped
by each merge. Experimental dedup includes single-slot anchors and skips
anchors with several slots because its stored groups refer to anchor IDs.
`cards` and `stats` count anchors with several cards and the cross-window
duplicates dropped from all current stored candidates.

The default public eval continues replaying the original chat and cache.
`python -m sarafan.synth --shared-anchor --out demo` adds a question with
two separately answered parts. Its recording is in `evals/shared-anchor`
(made with `uv run sarafan eval run --shared-anchor --live --save`) and is
replayed with `uv run sarafan eval run --shared-anchor`. The
`shared_anchor_recall` metric measures the share of shared anchors for
which every planted question has its own card at that anchor.

Result. Synthetic, three runs: `shared_anchor_recall` 1.0 in each, recall
1.0, noise 0.037. Real chat B, measured on a copy of its state with no model
call: 78 anchors carry more than one card, so 22,857 cards become 22,949;
5,119 cross-window duplicates are still dropped; 53 of 105 documents are
byte-identical to what was published and the other 52 differ only by the 92
recovered cards. The stored answers were all reused: 0 requests.

## 2026-11-20. Index participant names by their first word

Measured on 5,000 seeded synthetic names with varied first words and
30,000 cards, of which 1,000 mention a participant. The old combined
regex scanned the cards in 9.98 s. The word index took 0.16 s to build
and 0.20 s to scan the same cards. Both found the same matches.
Within each first-word bucket the original case-insensitive match
and word boundaries still verify the full name.

## 2026-11-22. Private search eval on chat B

The chat owner wrote 20 questions with short expected answers and marked
the search results by hand (`sarafan eval private`). The cards were the
22,983 of the re-published chat B (retrying its ten failed windows cost
\$0.03), in 105 open-notebook sources.

Result. For the 19 questions the chat answers, open-notebook vector search
returned a correct card first for 13 (68%), within the top 3 for 18 (95%)
and within the top 5 for all 19. For the one question the chat does not
answer, no result was marked as an answer. One owner's 20 questions are a
small sample, not a benchmark.
