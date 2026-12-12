# callbook

[![ci](https://github.com/mohsinaliwork686-rgb/callbook/actions/workflows/ci.yml/badge.svg)](https://github.com/mohsinaliwork686-rgb/callbook/actions/workflows/ci.yml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12 to 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)

**An AI receptionist that answers the phone, books the appointment, and knows when to pass the
call to a person.** callbook is that receptionist for one small workshop, Quillbrook Cycles, a
made-up bike shop. It answers questions only from the business's own notes, books, moves and
cancels workshop appointments in a SQLite diary that can't double-book (even when two calls ask for
the same slot at once), takes messages, and hands the call to a person when the notes don't cover
something or the caller asks. Every call is logged with its transcript, tool calls, timings and
cost.

**Results (measured 10 December 2026):**

- **In text, 30 of 30 scripted calls ended in the right state** with Claude Haiku 5.5 (effort low,
  thinking adaptive): the right booking, move, cancellation, message, hand-over or answer, checked
  against the diary and the call log, never against the wording. The first run got 27; one of its
  three failures was a real mistake (it offered new times for a booking too close to change), now
  fixed in the tools. Median 2.11 s from the caller's words to the reply's first text, and $0.0156
  for all 30 calls. [Details](#text-mode)
- **By voice, 20 of 30**, with the callers' recorded lines played in real time through Deepgram's
  speech-to-text, Claude and Deepgram's Aura voice. Five failures were the test's fixed caller
  having no answer to a question the receptionist asked ("is that right?"), two were bookings under
  a misheard surname, and three went silent until the caller hung up, from two problems not yet
  fixed. [Details](#by-voice)
- **Slow to answer.** The first sound of a reply came a median **2.73 s** after speech-to-text
  decided the caller had finished (90th percentile 4.30 s), and 3.68 s after the caller's last
  word. The plan named one second as the point where a pause on a phone line feels broken; this is
  well past it, and most of it is waiting for the model's first words. [Details](#by-voice)
- **About 2 cents a call by voice** (median $0.0199): Claude $0.0005 of it, Deepgram's speech in and
  out the rest, mostly the voice. [Details](#what-a-call-costs)
- **Thinking stays on.** With thinking off, replies started about half a second sooner, but 27 of
  30 calls ended right, and one booking went under a phone number the caller never said.
  [Details](#why-thinking-stays-on)
- **No double bookings, by construction:** every booking holds its bench's quarter hours under a
  primary key, so the database refuses an overlap even if the free check is wrong; tested with 8
  threads and with 4 processes racing for one slot.

![The callbook browser demo after the scripted call with no keys: the transcript on the left (the
caller asks for a full service on Sunday afternoon, the receptionist explains the latest start, the
caller takes Thursday at half past nine and confirms), and on the right the booking it made
(QB-10001, full service, Thursday 10 December 09:30 to 12:00, £95, Ada Sprocket) and the three
tool calls behind it](docs/images/demo-after-call.png)

*The browser demo playing the scripted call with `callbook serve --fake` (no keys, a silent fake
voice, the model's replies from a script, every tool run for real). The same page
[during the call](docs/images/demo-during-call.png), the [calls page](docs/images/calls.png) and
[one call's page](docs/images/call.png), with its timeline. The timings and costs on these pages are
the fake's and mean nothing; the measured numbers are below.*

<!-- DEMO VIDEO: the live browser call (recorded 10 December) goes here, as docs/images/demo.gif or
a video link. Not recorded yet. -->

Python, Claude Haiku 5.5 for the conversation, Deepgram for speech in and out (Nova-3 and Aura-2),
SQLite for the diary and the call log, FastAPI for the browser demo and Twilio's webhook and media
stream.

## Try it

Needs Python 3.12 or later. No keys needed for the scripted demos.

```sh
git clone https://github.com/mohsinaliwork686-rgb/callbook
cd callbook
python -m venv .venv && . .venv/bin/activate
pip install -e .

callbook chat --fake     # a scripted call in text, through the real engine, tools and diary
callbook serve --fake    # the browser demo on http://127.0.0.1:8000, playing the same call
callbook calls           # the call log; callbook show <id> prints one call
callbook eval --fake     # the 30 scripted calls with their own model replies
callbook results         # the measured numbers, from eval/results
```

`--fake` plays a recorded conversation: the caller's lines and the model's replies come from a
script, but every tool call runs for real against a fresh diary, and the call is logged. The calls
page is at `/calls` while `callbook serve` runs.

With keys (settings are in [.env.example](.env.example)):

```sh
read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY
callbook chat            # talk to it in text, with Claude

read -s DEEPGRAM_API_KEY && export DEEPGRAM_API_KEY
callbook serve           # http://127.0.0.1:8000: press Start call and talk (use headphones)
```

A live call spends Claude and Deepgram credit, about 2 cents a call. Set `CALLBOOK_DEMO_TOKEN`
before anyone else can reach the server; the page then needs `?token=...`. Calls are capped at 5
minutes and 20 an hour by default.

## What the measurements found

The 30 scripted calls are in [eval/calls/](eval/calls): 10 bookings (including a taken slot, a
closed day, a job that won't fit before closing, a phone number a digit short, an unknown service,
too little notice and a caller who talks over the reply), 4 moves, 3 cancellations, 3 questions the
notes answer, 4 they don't (stock, repair status, warranty, a crash-damage quote), 3 hand-overs (a
complaint, asking for a person, out of hours), an emergency, a sales robocall and a silent line.
Each says what the diary and the call log must hold at the end. The results files are in
[eval/results/](eval/results), with every call's transcript; `callbook results` prints these
numbers from them.

### Text mode

Claude Haiku 5.5 at effort low, the caller's lines sent as text, 30 calls each, after the fix
described below:

| | thinking adaptive | thinking off |
|---|---:|---:|
| **right end state** | **30 of 30** | **27 of 30** |
| bookings | 10 of 10 | 8 of 10 |
| moves | 4 of 4 | 4 of 4 |
| cancellations | 3 of 3 | 3 of 3 |
| questions the notes answer | 3 of 3 | 3 of 3 |
| questions they don't | 4 of 4 | 4 of 4 |
| hand-overs | 3 of 3 | 2 of 3 |
| emergency, robocall, silent line | 3 of 3 | 3 of 3 |
| caller's words → first text, median | 2.11 s | 1.63 s |
| 90th percentile | 3.79 s | 3.55 s |
| slowest | 8.48 s | 3.91 s |
| turns timed | 72 | 73 |
| cost per call, median / highest | $0.0006 / $0.0011 | $0.0004 / $0.0011 |
| all 30 calls | $0.0156 | $0.0139 |
| *first run, before the fix* | *27 of 30, median 2.13 s* | *25 of 30, median 1.61 s* |

**What the first run caught.** With thinking adaptive, three calls failed:

- **A real mistake** (`move-inside-two-hours`): the caller's booking was at 11:30 and it was 10:10,
  inside the 2 hours' notice a move needs. The receptionist said "I can move that" and offered four
  afternoon times. The move tool would have refused, but only after the caller had been offered
  times they couldn't have. Fixed in the tools: `find_booking` now says of each booking whether it
  can still be changed by phone, and if not, why and what to offer instead (a message for the shop).
- **Two scripts too short** (`move-to-taken-slot`, `cancel-wrong-phone`): the receptionist read the
  change back and asked "is that right?", as the prompt tells it to, and the script had no "yes".
  The four move and cancel scripts that could end that way now have a confirming last line.

Both runs were then repeated in full. The first runs' files are kept beside the later ones
(`*-first-run.json`).

### Why thinking stays on

Thinking off was about half a second quicker to the first text (1.63 s against 2.11 s median) and
11% cheaper, and it got three calls wrong:

- **It booked under a number the caller never said** (`book-bad-phone-corrected`). The caller gave
  a mobile number a digit short, "07700 90026". The receptionist read it back as ten digits, then
  called `book_appointment` with `07700900026`: it had added a zero to make eleven digits, so the
  tool's check, which refuses a ten-digit mobile for exactly this reason, passed. The booking went
  under a stranger's number and the caller was told a confirmation would be texted to it. With
  thinking on, the tool refused the short number, the receptionist asked again, and the corrected
  number was booked.
- **It turned down a slot that fits without checking** (`book-wont-fit-before-closing`): a full
  service at 15:30 on Saturday ends at 18:00, closing time, which is allowed; it said it would
  finish after six and offered Sunday instead.
- **It didn't put a complaint through** (`handover-complaint`): it offered a hand-over or a message
  and asked again when the caller said "Hello?". With thinking on, the same call was put straight
  through in text.

A wrong number on a booking is the kind of mistake the diary can't catch afterwards, so half a
second is worth paying.

### By voice

The same 30 calls by voice, in real time: the callers' lines (spoken once by Aura and kept in
[eval/audio/](eval/audio)) went in through Deepgram's Nova-3 speech-to-text, Claude answered with
thinking adaptive, and Aura-2 spoke the replies, in the browser's audio format. Endpointing 300 ms,
utterance end 1,000 ms.

| calls | right end state |
|---|---:|
| booking | 6 of 10 |
| move | 3 of 4 |
| cancel | 3 of 3 |
| answered | 3 of 3 |
| not covered | 1 of 4 |
| handover | 1 of 3 |
| emergency | 1 of 1 |
| spam | 1 of 1 |
| silence | 1 of 1 |
| **all** | **20 of 30** |

| time, per turn | median | 90th percentile | slowest | turns |
|---|---:|---:|---:|---:|
| caller finished → first text | 2.32 s | 3.88 s | 5.23 s | 68 |
| caller finished → first sentence | 2.40 s | 3.97 s | 5.36 s | 68 |
| caller finished → first sound | 2.73 s | 4.30 s | 5.81 s | 68 |
| caller's last word → first sound | 3.68 s | 5.48 s | 7.39 s | 66 |

"Caller finished" is when speech-to-text decided the caller had stopped (`speech_final`, or
`UtteranceEnd` without one). The last row is the caller's own view: from where their line's speech
ends in its audio to the first sound of the reply, on one clock, so it includes the 300 ms of
silence speech-to-text waits for and the final transcript arriving. The medians go from 2.32 s for
the first text to 2.40 s for the first complete sentence and 2.73 s for Aura's first audio, so most
of the wait is before the model's first words: tool calls, thinking, and the model itself.

The 69 lines the callers said were heard as 75 turns: speech-to-text sometimes ended a turn at a
pause inside a line (between two sentences, or inside a number or reference), and the rest of the
line then stopped the reply that had started, before it said a word. The words carry into the
next turn, as designed. Of the 8 barge-ins, 6 were that, 1 was the planned interruption in
`book-caller-interrupts`, and 1 was the stray word below. Turns whose reply was stopped before it
made a sound (7) have no time to first sound, and the 3 lines that never got an answer have no
wait.

**Why the 10 voice calls failed.** I read every transcript and the call log's events for each:

| call | what happened | kind |
|---|---|---|
| `not-covered-warranty` | took the name and number for a message, read the number back and asked "is that right?"; the caller had no more lines | fixed caller |
| `handover-out-of-hours` | the same, reading back the name and number | fixed caller |
| `handover-complaint` | asked "put you through, or take a message?"; the caller's next line was "Hello?", and it asked again (the same call was put straight through in text) | fixed caller |
| `not-covered-insurance-quote` | asked for a name the caller had given: "Hal Fork" came through as "How Fork" | fixed caller, misheard name |
| `book-bad-phone-corrected` | asked for the name four times: "Mia Chainring" came through as "knee a chainring", which it took for a part the caller wanted | fixed caller, misheard name |
| `book-closed-day` | booked under "Lead a sprocket" for Lena Sprocket; it read the name back and the scripted caller said "yes please" | misheard name |
| `book-ebike-sunday` | booked under "Zoe Padal" for Zoe Pedal, read back and confirmed the same way | misheard name |
| `book-too-little-notice` | a second after the caller finished, speech-to-text sent a stray word ("Zero"), which counted as the caller talking over the reply and stopped it before it said anything; no new turn followed, so nothing more was said, and the caller hung up after 45 s | silence |
| `move-by-reference` | "I can move that." played, and the rest of the reply never finished; the caller hung up after 45 s | silence |
| `not-covered-repair-status` | the same, after "I'm sorry, I can't see repairs in progress," | silence |

What that means:

- **Five failures are the test's caller, not the receptionist.** Each ended with the receptionist
  asking something reasonable, a read-back to confirm or a choice between a hand-over and a
  message, that a person would answer and a fixed list of lines can't. In two of them the question
  came from a misheard name.
- **Surnames are the weak point of hearing.** Of the 15 names the callers gave, 5 were misheard,
  all in failed calls: two were booked under the wrong name, two led to questions the caller
  couldn't answer, and "Ana Rotor" became "Anna Roeder" in a call that went silent anyway. Reading
  the name back doesn't help much by voice: "Padal" and "Pedal" sound alike, and the scripted
  caller's "yes" comes whatever was read back.
- **Two problems leave the line silent**, and both are real bugs:
  - A barge-in that never becomes a turn leaves nothing to answer, and the "are you still there?"
    prompt starts only after a reply has finished, so it never comes.
  - In the other two calls, the session counted only the reply's first piece as spoken (it counts a
    piece once all its audio is back from Aura), and no error was raised. In both, the greeting had
    also taken 18 to 24 s longer than usual to finish. Those calls weren't among the recorded ones,
    so Aura's messages weren't kept, and the cause isn't found yet.

Built since, on 11 December, and not yet measured by a live run (the plan's
[Friday section](docs/IMPLEMENTATION_PLAN.md#9-build-order)): a caller that can answer follow-up
questions (a model playing the caller from the script's facts, scored the same way), so the voice
score measures the receptionist; the surname spelled out in the read-back, with the booking tool
refusing until that spelling has been said on the call; carrying on after a barge-in that leads
nowhere, and ignoring a single unsure interim word; a time limit and one retry on each piece of
speech, then a short spoken line instead of silence; and every voice call recorded, outside git, so
the next stall can be read. Still next: endpointing and the model's first words, which are most of
the 2.73 s.

### What a call costs

From the voice run's call log:

| cost per call | median | highest |
|---|---:|---:|
| all | $0.0199 | $0.0334 |
| Claude | $0.0005 | $0.0009 |
| Deepgram (speech in and out) | $0.0195 | $0.0324 |

All 30 calls came to **$0.5704** in the call log: Claude $0.0140, and Deepgram $0.5564, of which
$0.1403 was speech-to-text (1,753 s of caller audio streamed, silences included) and $0.4162 was
Aura (13,872 characters spoken). The spend meter, which counts high on purpose (a model call cut
off before its usage arrives is charged at its worst case, and speech is charged when it is sent,
whether or not it plays), counted Claude $0.0223 and Deepgram $0.5673. Deepgram's share came out of
the free credit new accounts get. The plan estimated about $0.025 a call; the measured median is
lower on both counts (Claude came to a quarter of its estimate), and the voice is still most of
it.

## How it was measured

- **Text** (`callbook eval --yes`): each scripted call runs through the real conversation engine
  and tools against a fresh diary, with the shop's clock fixed at the script's time (Tuesday 8
  December, 10:10 for most), and Claude answering each caller line. The time is from sending the
  caller's line to the reply's first text, tool calls before it included.
- **Voice** (`callbook eval --voice --yes`): a simulated caller on a simulated line, through the
  same session the browser page uses. The microphone sends a 20 ms frame every 20 ms for the whole
  call, silence between lines. The far end plays the reply's audio at real speed and sends the
  playback marks back as it reaches them, as the page does. The caller waits for a reply to finish,
  pauses 0.6 s, says the next line, cuts in where a script says so, gives up after 45 s with no
  finished reply, and hangs up after the last answer. The callers' lines were spoken by two Aura
  voices, neither of them the receptionist's, with numbers read a digit at a time.
- **Checked** against the diary, the messages and the call's outcome at the end of each call:
  bookings with the right service, day, time, name and phone; moves, cancellations, messages, and
  hand-overs with the right reason. Never the wording. A passing call can still say something
  odd: in one text call the receptionist offered "ten to four" and "quarter to five", times that
  don't exist (starts are on the hour or half hour), then corrected itself and booked the right
  slot.
- **Percentiles** are linear between the two nearest values, over every turn of every call.
- **Prices** are in `src/callbook/prices.py`, checked on 8 December 2026: Claude Haiku 5.5 $0.10 /
  $0.50 per million input / output tokens, Nova-3 $0.0048 a minute, Aura-2 $0.030 per 1,000
  characters.
- **When and where:** 10 December 2026, text runs from 17:49 to 18:13 PKT and the voice run from
  18:14 to 18:45 PKT, over an ordinary home connection. The network's share of the times isn't
  separated out.
- **Recordings:** four of the voice calls (`book-basic-service-thursday`, `book-caller-interrupts`,
  `not-covered-stock`, `handover-asks-for-person`) were recorded as they ran: Deepgram's messages,
  Claude's streamed responses and Aura's messages, in
  [tests/fixtures/recorded/](tests/fixtures/recorded). The tests replay each stream with no network,
  and replay the three that nobody talked over as whole calls, to the same end state. Request,
  project and message ids were replaced with `[removed before publishing]` before anything was
  written.

## Cost to reproduce

Every paid command prints an estimate first and sends nothing without `--yes`, then stops before
any request that could take it past its cap.

| command | what it does | what it cost on 10 December |
|---|---|---|
| `callbook eval --yes` | the 30 calls in text | $0.017 of Claude (estimate $0.036) |
| `CALLBOOK_THINKING=disabled callbook eval --yes` | the same, thinking off | $0.015 |
| `callbook eval --voice --yes` | the 30 calls by voice, about 30 minutes in real time | $0.022 of Claude and $0.567 of Deepgram credit (estimate $0.036 and $0.458) |
| `callbook voices --yes` | the callers' audio again; not needed, it's in `eval/audio/` | about $0.20 of Deepgram credit (3,346 characters, in two formats) |

The voice estimate for speech was about a fifth low; the cap (`--max-deepgram`, $1.50 for this run)
had room. The figures above are the spend meter's, which errs high.

## The phone line

Twilio's trial accounts block `<Stream>`, which the phone path needs, and `<Dial>` to a number,
which the hand-over needs. So the phone side is built to Twilio's documented messages (the webhook's
TwiML, `start`, `media`, `mark`, `stop`, `clear` on barge-in, the hand-over by `<Dial>` after the
stream) and tested end to end with replayed messages and no network, but **it has not taken a real
phone call**. Every measured number here is from the browser path. The callers' audio is also in
the phone format (μ-law at 8 kHz) in `eval/audio/phone/`, but no voice run used it yet. A live line
needs an upgraded Twilio account and a public https address (`CALLBOOK_PUBLIC_URL`).

## What broke

- **The first run caught a real mistake**, offering new times for a booking too close to change.
  The notes only said moving is free with 2 hours' notice; the rule that a change inside that can't
  be made by phone lived in the move tool, which the model reaches after offering times. Now
  `find_booking` says it about the booking in front of it ([above](#text-mode)).
- **Thinking off invented a digit** to get past a check written to catch a lost digit
  ([above](#why-thinking-stays-on)). The check did its job against what it was given; the model
  changed what it was given.
- **The fixed caller can't answer questions**, and the receptionist asks a lot of them, as it
  should. Five of the ten voice failures are that. The plan's risk table predicted it; the scripts
  give information up front, which wasn't enough.
- **Calls went silent** in three voice runs, from a stray word counted as a barge-in and from speech
  that stalled with no error ([above](#by-voice)). Both have a fix since, not yet measured live.
- **Speech-to-text splits lines at pauses**, between two sentences or inside a number read a
  digit at a time: 69 lines became 75 turns. The session copes (the reply that had started is
  dropped and the words carry over), but each split starts a model call that is thrown away.
- **Endpointing wasn't tuned.** The plan had it for Thursday; only 300 ms was measured.
- **The voice estimate was low for speech**, by about a fifth. It was meant to err high, like the
  model's.

## What it doesn't promise

- **One business, one language (English), inbound calls only.** Not a call centre: no queues,
  menus, outbound or sales calls, payments or call recordings. The call log keeps the transcript,
  not the audio.
- **Not fast enough yet** for a phone line: a median of 2.73 s to the first sound.
- **Names can be wrong** by voice ([above](#by-voice)). The phone number and the reference are read
  back digit by digit, and the surname letter by letter; the booking tool refuses a booking until
  that spelling has been said on the call. A caller who agrees to a wrong spelling still gets it.
- **No real text messages.** Confirmations go into an `outbox` table with the exact text that
  would be sent.
- **Thirty scripted calls are a small, friendly test.** The callers say what they want clearly and
  up front, on a clean line, in one of two synthetic voices. Real callers mumble, ramble and ring
  from the street.
- **Prices go stale.** They are dated 8 December 2026 in `prices.py`; Nova-3's is a promotional
  price.
- **One run of each.** Model replies vary from run to run, as `handover-complaint` shows: put
  through in one run, not in another.

## Development

```sh
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && mypy --strict tests
pytest                   # 467 tests, no network, no keys
callbook eval --fake     # the 30 scripted calls with their own model replies
```

On Python 3.13 and later, the test that compares the μ-law code with `audioop` skips (`audioop`
was removed). The recorded call with a barge-in replays stream by stream only, so its whole-call
replay skips. Every provider sits behind a small interface with a fake: the Claude adapter is
tested through the real Anthropic SDK over a mock transport, and speech in and out by replaying
provider messages, including the four calls recorded live.

CI runs lint and types, then the tests, `callbook chat --fake` and `callbook eval --fake` on Python
3.12, 3.13 and 3.14. No secrets: nothing in CI calls a paid service.

| Path | What it holds |
|---|---|
| `src/callbook` | the diary, tools, conversation engine, Claude adapter, call log, prices, audio, speech in and out, the live session, the scripted caller, the eval and results |
| `src/callbook/web` | the browser demo, Twilio's webhook and media stream, the calls pages |
| `src/callbook/data` | the business notes (`quillbrook.toml`) and the demo call |
| `eval/calls` | the 30 scripted calls and their expected end states |
| `eval/audio` | the callers' lines spoken by Aura, in both formats, and their manifest |
| `eval/results` | the measured runs, with every call's transcript |
| `eval/recordings` | every voice call of a run, recorded the same way; kept locally, not committed |
| `tests/fixtures/recorded` | four voice calls recorded from the live services, for the replay tests |
| `docs/IMPLEMENTATION_PLAN.md` | the plan, written before the code, with primers on time to first sound, turn-taking, phone audio and never double-booking |

Built on 8 to 11 December 2026.

## Licence

MIT
