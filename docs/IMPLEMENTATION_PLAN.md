# callbook: implementation plan

Written on Tuesday 8 December 2026, before any code. To be built on 8, 9 and 10 December.

> An AI receptionist that answers the phone, books the appointment, and knows when to pass the
> call to a person.

## 1. Problem

A small workshop misses calls. The mechanic is under a bike with oily hands, the phone rings, and
the caller either leaves a vague voicemail or rings the next shop. Most of those calls are the
same five things: are you open, how much is a service, can I book one, can I move my booking, and
can someone call me back.

A voice agent can take those calls. The hard parts aren't the language model:

- **Speed.** A pause of more than about a second on a phone line feels broken. Hearing the end of
  the sentence, transcribing it, the model's first words and the first sound of the reply all add
  delay, so every step has to stream.
- **Bookings that are actually right.** The model must never invent a free time, and two callers
  must never get the same slot, even when they ring at the same moment.
- **Knowing when to stop.** Stock questions, repair status, complaints, emergencies: things the
  business never wrote down. The receptionist has to say so and take a message or put the call
  through, not improvise an answer.

callbook is that receptionist for one made-up business. It answers from the business's own notes,
books, moves and cancels workshop appointments in a SQLite calendar that can't double-book, takes
messages, hands over to a person, and logs every call with its transcript, tool calls, timings and
cost. You can talk to it from a browser microphone; a Twilio phone line is supported but optional.
How fast it answers, how often a scripted call ends in the right booking or hand-over, and what a
call costs are measured, not claimed.

## 2. What version one does not have

- **One business, one language (English), inbound calls only.** No outbound or sales calls, no
  multi-location calendars, no call centre features (queues, IVR menus, call recording).
- **No real text messages by default.** Confirmations go into an `outbox` table with the exact
  text that would be sent. Sending SMS through Twilio is a later step (a trial account can only text
  verified numbers anyway).
- **No payments, deposits or card details** over the phone.
- **No staff accounts.** A demo token protects the browser demo and the calls page.
- **No audio is stored.** The call log keeps the transcript, not the recording.
- **No live phone line without an upgraded Twilio account.** Twilio's trial blocks `<Stream>`
  (section 5h), so the phone path is built to Twilio's documented messages and tested with replayed
  ones; the browser demo is the way to try it.

## 3. What it does

```
  caller (browser microphone, or a phone call through Twilio)
        |  20 ms audio chunks over a WebSocket
        v
  audio.py   one format: 16-bit PCM mono (phone μ-law 8 kHz decoded, browser 16 kHz)
        |
        v
  listen.py  streams audio to Deepgram; interim words while the caller speaks;
             "the caller finished" from speech_final / UtteranceEnd; "the caller started
             talking" while the receptionist speaks = barge-in
        |  the caller's sentence
        v
  brain.py   Claude Haiku 5.5, streaming, with the business notes and seven tools
        |      find_slots, book_appointment, find_booking, move_appointment,
        |      cancel_appointment, take_message, transfer_to_person
        |      tools.py checks every argument, store.py does the work in SQLite
        |  text, as it arrives
        v
  speak.py   cuts the text into sentences, streams each to Deepgram Aura as soon as it is
             complete, sends audio back to the caller; on barge-in: stop the model, stop the
             speech, clear the caller's buffer (Twilio "clear")
        |
        v
  calls.py   every call: transcript, tool calls, model calls, timings per stage, tokens, cost

  web/       the browser demo page, Twilio's webhook and media WebSocket, and a page listing calls
```

What a user types, on day one, with no keys:

```sh
callbook chat --fake            # a scripted call through the real engine, tools and store
callbook chat                   # talk to it in text, with Claude (needs ANTHROPIC_API_KEY)
callbook calls                  # the call log
callbook show <call id>         # one call: transcript, tools, timings, cost
```

## 4. Primers

Short notes on the ideas this project rests on, for anyone reading the code to learn from it.

### 4a. A voice agent is an agent loop with ears and a mouth

Three services in a loop. **Speech-to-text** (STT) turns the caller's voice into words. A
**language model** decides what to say and which tool to use. **Text-to-speech** (TTS) turns the
reply into a voice. Then it listens again. The model never books anything itself: it asks for a
tool call (`find_slots`, `book_appointment`), my code checks the arguments and does it, and the
result goes back to the model, which then answers. That inner loop is the same as in agent-trace.

### 4b. Time to first sound

The number that matters is how long the caller waits between finishing their sentence and hearing
the reply start. It is a sum:

1. **End-of-speech wait.** STT can't know the caller has finished until there has been some
   silence. That silence is a setting (Deepgram's `endpointing`, in milliseconds).
2. **The final transcript** arriving after the silence.
3. **The model's first words** (time to first token), plus any tool calls before them.
4. **The first sentence being complete**, so TTS has something worth speaking.
5. **TTS's first audio**, and the network back to the caller.

So nothing waits for a whole step to finish. The transcript streams while the person speaks, the
model's reply streams word by word, and speech starts on the first complete sentence while the
model is still writing the second. Steps 2 to 5 are measured separately in the call log; step 1 is
the configured wait.

### 4c. Turn-taking and barge-in

**Turn-taking** is deciding the caller has finished. Too eager and it cuts people off mid-thought
("I'd like to book... um... a service"); too slow and it feels laggy. Deepgram sends interim words
while the caller speaks, marks a result `speech_final` when it detects a pause of `endpointing`
milliseconds, and can send a separate `UtteranceEnd` message after a longer gap in words
(`utterance_end_ms`, at least 1,000 ms), which still fires when background noise stops
`speech_final` from triggering. Deepgram's own guidance: act on `speech_final`; if an
`UtteranceEnd` arrives without one, act on it with the last transcript.

**Barge-in** is the caller talking over the receptionist. It should stop at once and listen: stop
the model's stream (so no more text is generated or billed), stop the TTS, and tell the phone side
to drop audio it has buffered but not yet played (Twilio's `clear` message). What the caller
actually heard, not what the model wrote, goes into the conversation history.

### 4d. How phone audio reaches code

Twilio answers the call, reads TwiML from my webhook (`<Connect><Stream url="wss://..."/>`), and
opens a WebSocket to my server. Over it come JSON messages: `connected`, `start` (with the
`streamSid` and the media format, always μ-law at 8,000 Hz mono), then `media` messages whose
`payload` is base64 μ-law audio, `mark` when audio I sent has finished playing, and `stop`. I send
back `media` messages with the same `streamSid` and base64 μ-law with no file header, `mark`
messages to know when playback reached a point, and `clear` to drop buffered audio.

**μ-law** is how phone networks squeeze 16-bit samples into 8 bits: a logarithmic curve that keeps
more precision for quiet sounds. 8,000 samples a second, one byte each, so 20 ms of audio is 160
bytes. Converting is a table lookup each way (ITU-T G.711). Python 3.13 removed the `audioop`
module that used to do it, so audio.py does it itself, and a test checks it against `audioop` where
that still exists (Python 3.12).

### 4e. Streaming a model reply with tools

The Claude Messages API can stream a response as server-sent events: text arrives as small deltas,
and a tool call arrives as a `tool_use` block whose arguments are complete when the block ends.
The SDK's `messages.stream()` gives the text deltas and, at the end, the whole message. When the
model stops with `stop_reason: "tool_use"`, my code runs the tools and sends the results back in
the next request; the model then continues. Claude Haiku 5.5 thinks before answering by default
(adaptive thinking, with `effort` as the dial), returns those thinking blocks in the message, and
they have to be sent back unchanged with the tool results, so the conversation history keeps the
model's content exactly as it came and is only ever appended to.

### 4f. Never double-booking

Two calls can ask for Thursday at 10:00 at the same moment. Checking "is it free?" and then
inserting is a race: both checks pass, both insert. Two defences, both in SQLite:

1. **A write lock around check-and-insert.** Each booking runs in a `BEGIN IMMEDIATE`
   transaction, which takes the database's write lock at the start, so a second booking waits until
   the first has committed and then sees it.
2. **A constraint that makes overlap impossible to store.** Each booking also writes one row per
   quarter hour it occupies on a workshop bench, into a table whose primary key is
   `(day, bench, quarter)`. Two bookings holding the same bench at the same time would need two rows
   with the same key, which the database refuses. So even a bug in the "is it free?" check can't
   produce a double booking; it produces a refusal.

### 4g. Testing without paying for every run

CI never calls a paid service. Every provider sits behind a small interface (`LLM`, `Listener`,
`Speaker`) with a fake for tests:

- the **scripted LLM** plays a fixed list of model responses (text and tool calls), so the engine,
  tools and store run for real while the model's side is fixed;
- the **Claude adapter** is tested through the real Anthropic SDK over a mock HTTP transport that
  returns recorded server-sent events, so the request it builds and the way it reads a streamed
  response are checked with no network;
- **STT and TTS** are tested by replaying recorded provider messages (Deepgram's JSON results,
  TTS audio) in order, with their original timing when a test needs it.

Thursday's real runs record those streams once, so the replay tests use real provider output.

## 5. Decisions made on Tuesday

### 5a. Free tiers, checked before any code

Checked on 7 and 8 December 2026 on the providers' own pages:

| Provider | What's free | What it means here |
|---|---|---|
| Deepgram | $200 credit for new accounts, no card, no expiry ([pricing](https://deepgram.com/pricing)) | streaming STT (Nova-3, $0.0048/min promo price, was $0.0077) and Aura-2 TTS ($0.030 per 1,000 characters) for every measured call |
| Twilio | 30-day trial with free units: 75 call minutes, 100 SMS; calls only to and from up to 5 verified numbers, 10 minutes per call ([trials](https://www.twilio.com/docs/usage/trials), [try out voice](https://www.twilio.com/docs/usage/trials/try-out-voice)) | **`<Stream>` is blocked on trial accounts**, and so is `<Dial><Number>`. Media Streams appears only in the free units given after upgrading. A live phone line needs an upgraded account (section 5h) |
| Anthropic | pay as you go; Claude Haiku 5.5 is $0.10 / $0.50 per million input / output tokens up to 100K-token prompts | about $0.002 of model per call (section 5f) |

Deepgram stays the choice: one account covers STT and TTS, the credit covers every planned run
many times over, and it accepts phone audio as it comes (μ-law, 8 kHz).

### 5b. The business: Quillbrook Cycles

The made-up bike shop from grounded, paperwork and tablegate, now with a workshop diary. All of it
is fake: the phone numbers are from Ofcom's ranges reserved for drama, the postcode area doesn't
exist, emails use `.example`.

- **Quillbrook Cycles**, 14 Mill Lane, Ashworth AW1 4QB. Phone 01632 960140. Workshop desk (for
  hand-over) 01632 960141. Four free parking spaces behind the shop.
- **Open** Monday to Saturday 9:00 to 18:00, Sunday 10:00 to 16:00. Closed on bank holidays and on
  25 and 26 December.
- **Workshop:** two benches, so two jobs at once. You bring the bike at the booked time. Jobs of an
  hour or less are done while you wait; longer ones are ready the same day.

| Service | id | Bench time | Price |
|---|---|---|---|
| Puncture repair | `puncture-repair` | 30 min | £12 |
| Gear tune | `gear-tune` | 45 min | £30 |
| Brake bleed (both brakes) | `brake-bleed` | 45 min | £35 |
| Wheel true (per wheel) | `wheel-true` | 45 min | £25 |
| Basic service | `basic-service` | 1 h | £45 |
| E-bike diagnostics | `ebike-diagnostics` | 1 h | £60 |
| Chain and cassette replacement (standard parts included) | `chain-cassette` | 1 h | £85 |
| Full service | `full-service` | 2 h 30 | £95 |

Policies the receptionist answers from: parts are extra (except chain and cassette) and the
workshop asks before fitting a part over £20; e-bikes are serviced only for the brands the shop
sells (Tarn and Millrace), and motors and batteries go back to the maker; pay on collection by card,
contactless or cash; moving or cancelling is free with at least 2 hours' notice; Quillbrook Club
(£20 a year, 10% off parts and accessories, not servicing, one free safety check a year); test rides
need photo ID. The notes deliberately **don't** cover stock, repair status, warranty claims, crash
damage quotes or insurance, so those calls have to end in a message or a hand-over.

The notes live in a TOML file (`src/callbook/data/quillbrook.toml`), so another business is a
different file, not different code.

### 5c. Booking rules

- Appointments start on the hour or half hour; a job must finish by closing time.
- Bench time is counted in quarter hours; a booking takes the first bench free for its whole time.
- At least 60 minutes' notice; up to 28 days ahead.
- Moving or cancelling needs 2 hours' notice. Inside that, the tool refuses and says to take a
  message for the workshop.
- Booking references are `QB-` and five digits (`QB-48291`). Digits only, because letters like B, D,
  P and T are easily misheard on a phone line. A reference is only accepted together with the phone
  number it was booked with.
- Every booking, move and cancellation writes the confirmation text to the outbox.

### 5d. Tools, and what they refuse

Seven tools, each with a strict JSON schema (`strict: true`, `additionalProperties: false`, the
service as an enum) so the API itself keeps arguments to the schema, and then checked again in
`tools.py`, because a fake or a future model won't be held to the schema, and because the schema
can't know the calendar. A refusal comes back as a tool error with a reason the model can say to
the caller as it is:

| Bad argument | Reason given |
|---|---|
| unknown service | "There's no service called 'tyre fitting'. The services are: ..." |
| date not `YYYY-MM-DD`, or not a real date | "Dates must be YYYY-MM-DD, like 2026-12-10." |
| a past date | "That date has passed. Today is Tuesday 8 December 2026." |
| more than 28 days ahead | "Bookings can be made up to 28 days ahead, so up to 5 January 2027." |
| a closed day | "The workshop is closed on Friday 25 December (Christmas Day)." |
| time not `HH:MM`, or not on the hour or half hour | "Appointments start on the hour or half hour." |
| outside hours, or finishing after closing | "A full service takes 2 hours 30 minutes, so the latest start on Sunday is 13:30." |
| less than 60 minutes away | "Bookings need at least 60 minutes' notice." |
| slot taken | "That time has just been taken. The nearest free times are 10:30 and 11:00." |
| missing or placeholder name ("unknown", "caller") | "I need the caller's name." |
| phone that isn't a UK number | "That doesn't look like a UK phone number. Please check it with the caller." |
| reference and phone don't match a booking | "There's no booking with that reference and phone number." |
| move or cancel within 2 hours | "That appointment is less than 2 hours away, so it can't be changed now. Offer to take a message for the workshop." |
| an argument the tool doesn't have | "Unexpected argument 'colour'." |

### 5e. The conversation engine

- **Manual tool loop, not the SDK's tool runner.** The engine needs things the runner doesn't
  expose: a provider-neutral interface so a scripted fake can stand in for Claude, per-stage
  timings, and cancelling a reply halfway through on barge-in. The loop is short: stream a
  response, yield its text as it arrives, run any tool calls, send the results back, repeat, at most
  6 model calls per caller turn.
- **Streaming first.** `Conversation.turn(text)` is an async generator that yields `Say` events as
  text deltas arrive, `ToolRan` events as tools finish, and a final `TurnEnded` (with a hand-over if
  one was asked for). The CLI prints the deltas; speak.py will turn them into sentences and audio.
- **The greeting is fixed text from the notes**, not a model call, so the first sound of a call is
  instant.
- **System prompt:** how to talk on the phone (short, one question at a time, no lists or symbols,
  times and prices said the way people say them, references read digit by digit), what to do
  (answer only from the notes, always check free times before offering them, read the booking back
  and get a yes before booking, take a message or put the caller through when the notes don't cover
  it, emergencies to 999 first), then the business notes. It's two blocks: the notes, which are the
  same for every call and cached, and a short block with today's date, the time, whether the shop is
  open, and the dates of the next 14 days written out (`Thursday 10 December = 2026-12-10`), so the
  model never has to do date arithmetic for "next Thursday". Both are fixed for the whole call, so
  the history stays append-only.
- **Hand-over:** `transfer_to_person` during opening hours marks the call for transfer and tells
  the model to say it's putting the caller through; the turn ends with `TurnEnded(handover=...)` and
  the phone side does the transfer. Outside hours it refuses ("nobody is in the workshop until
  Wednesday 9:00, offer to take a message").
- **When the model fails** (an API error, a refusal, running out of tokens, or 6 model calls without
  an answer), the engine says a fixed line ("Sorry, I'm having trouble with that. I'll pass you to
  the workshop.") and hands over, rather than leaving silence.

### 5f. Model and cost

- **Claude Haiku 5.5** (`claude-haiku-5-5`): the fast, cheap model, $0.10 / $0.50 per million input
  / output tokens (prompts up to 100K tokens), cache reads $0.01, 5-minute cache writes $0.125.
- **Effort `low`**, thinking left adaptive (the model can skip it on simple turns). No
  `temperature` (Haiku 5.5 rejects non-default sampling settings). `max_tokens` 2,048: replies are a
  sentence or two, but thinking counts toward the cap. Thursday measures `thinking: disabled`
  against adaptive at `low` on the same calls, for latency and outcomes, before settling.
- **Prompt caching:** a cache breakpoint on the notes block, and automatic caching of the
  conversation so each model call in a call reads the previous one's prefix.
- **Rough cost per call** (about 6 model calls of about 3,000 input and 100 output tokens, 1 minute
  of caller audio, 600 characters spoken): Claude about $0.002, Deepgram STT $0.005, Aura TTS
  $0.018, so about **$0.025 a call**, mostly TTS. Phone calls add Twilio's per-minute price. The call
  log computes the real figure from tokens, audio seconds and characters, with the prices and their
  date in one module (`prices.py`).

### 5g. Audio formats

- **Phone:** μ-law 8 kHz in, μ-law 8 kHz out. Deepgram takes μ-law at 8 kHz for STT and produces
  it for TTS (`encoding=mulaw&sample_rate=8000`, raw with no container), so phone audio can pass
  straight through. audio.py decodes to PCM anyway for the replay tests and for measuring.
- **Browser:** the page captures the microphone with an AudioWorklet, downsamples to 16 kHz 16-bit
  PCM and sends 20 ms chunks; replies come back as 16 kHz PCM (Aura `linear16`) and are played with
  the Web Audio API.
- **Inside:** one type, a chunk of 16-bit little-endian PCM mono with its sample rate.

### 5h. The phone line

Twilio's trial blocks `<Stream>` and `<Dial><Number>`, so neither the media stream nor a transfer
works without upgrading the account (a card and a minimum top-up). The phone path is still built,
to Twilio's documented message shapes (section 4d), and tested end to end with replayed Twilio
messages: the webhook's TwiML, `start`/`media`/`mark`/`stop`, outbound `media` and `clear` on
barge-in, and hand-over by updating the call with `<Dial>`. Running it live is a choice for later;
the README says plainly that the measured results come from the browser path and replayed audio.

### 5i. What is measured, defined now

- **Time to first sound**, per caller turn, on recorded calls replayed in real time through the live
  pipeline (real Deepgram STT, Claude and Aura TTS): from the server receiving "the caller finished"
  to the first byte of reply audio sent back. Also reported: the caller's view, from the end of the
  caller's last word in the audio to the first reply audio, which adds the end-of-speech wait. Median
  and 90th percentile over all turns.
- **Outcomes:** about 30 scripted calls (`eval/calls/`), each a list of caller lines and the
  expected end state: a booking with the right service, day, time, name and phone; a move; a
  cancellation; a message taken; a hand-over; or a question answered with no action. Checked against
  the store and the call log, never against the wording. Run in text mode against Claude (all 30),
  and in voice mode as the budget allows. A failure is reported with its cause, including when the
  fixed caller lines, not the model, were the problem. The mix: 10 bookings (including a taken slot,
  a closed day, a job that won't fit before closing, a bad phone number corrected), 4 moves, 3
  cancellations (one inside the 2-hour window), 5 questions the notes answer, 6 the notes don't
  (stock, repair status, warranty, a complaint, asking for a person, out of hours), 2 emergencies.
- **Cost per call:** from the call log, median and highest.

The caller lines are turned into audio once with Aura, as 8 kHz μ-law, so the voice runs use the
same recordings every time.

## 6. Modules

| Module | Job |
|---|---|
| `business.py` | the business notes from TOML: hours, closures, services, policies; the schedule rules (open on a day, latest start); the notes as prompt text |
| `store.py` | the SQLite booking store: free start times, book, move, cancel, find; messages; the outbox |
| `tools.py` | the seven tool schemas, argument checking, running them against the store, results as JSON |
| `llm.py` | the `LLM` interface, its events, and the scripted fake |
| `claude.py` | the Claude adapter: the streaming request, text deltas, the final message, usage |
| `brain.py` | the conversation: system prompt, tool loop, streamed reply events, hand-over, failure line |
| `calls.py` | the call log: events, timings, totals, cost; listing and showing calls |
| `prices.py` | prices with their date and source, and cost from tokens, audio seconds and characters |
| `scripts.py` | scripted calls: loading, running one through the engine, checking its expected end state |
| `chat.py` | the text-mode conversation loop for the CLI |
| `config.py` | settings from environment variables |
| `cli.py` | `callbook chat`, `calls`, `show`; arguments only |
| `audio.py` | μ-law and PCM, resampling, 20 ms chunks |
| `listen.py` | the `Listener` interface, Deepgram streaming STT, turn detection, the replay fake |
| `speak.py` | sentence chunking, the `Speaker` interface, Deepgram Aura, barge-in, the replay fake |
| `sockets.py` | the WebSocket both Deepgram clients use, and its errors as callbook's own |
| `session.py` | one live call: listen, think, speak, barge-in, timings |
| `web/` | FastAPI app: the browser demo page and its WebSocket, Twilio's webhook and media WebSocket, the calls page |

Dependencies: `anthropic` (the Claude adapter, and its types for the conversation history),
`tzdata` (the shop's time zone on systems without one, such as Windows and slim containers). From
Wednesday: `fastapi` and `uvicorn[standard]` for the web side, `websockets` for talking to Deepgram.
No Deepgram or Twilio SDK: both are a WebSocket and a few JSON messages, already documented above,
and their SDKs would be the biggest dependencies in the project. Development: pytest, ruff, mypy.

## 7. Data model (SQLite)

One file (`CALLBOOK_DB`, default `callbook.db`).

| Table | Holds |
|---|---|
| `bookings` | reference, service, day, start, minutes, bench, name, phone, note, status (booked / cancelled), created and updated times, the call it came from |
| `booking_units` | `(day, bench, quarter)` primary key, booking id: the no-overlap guarantee (section 4f) |
| `messages` | name, phone, message, when, the call it came from |
| `outbox` | to, text, kind (booked / moved / cancelled), when |
| `calls` | id, channel (text / browser / phone), caller, started and ended, outcome, model, tokens, costs |
| `call_events` | call id, sequence, milliseconds since the call started, kind (caller, agent, tool, model, stage, handover, error), JSON data |

## 8. Test plan

No test calls a paid service or the network.

| Area | Must work | Must not happen |
|---|---|---|
| Schedule | start times from opening hours and bench time; Sunday hours; closures; notice and horizon | a job offered that ends after closing; a slot on a closed day |
| Store | book, move, cancel, find; references unique; the outbox written | **a double booking, with 8 threads and with 4 processes booking the same slot**; overlap stored even when the free check is bypassed; a cancelled slot staying blocked |
| Tools | every refusal in 5d, with its reason; the happy path of each tool | a refused call changing the store; a tool running on a bad argument |
| Engine | text yielded as it streams; tool results sent back with the right ids; thinking blocks passed back unchanged; hand-over ends the turn; the failure line on error, refusal and too many model calls | a guessed answer when the script says hand over; history edited instead of appended |
| Claude adapter | the request it builds (model, effort, tools, cache breakpoints, no temperature) and reading a recorded streamed response, through the real SDK over a mock transport | a network call |
| Call log | events in order, timings, totals, cost by hand-worked examples | a cost for an unknown model |
| CLI | `chat --fake` plays the demo call to a booking; `calls` and `show` print it | a crash with no API key (it says what's missing) |
| Audio | μ-law round trip within one quantisation step, matching `audioop` on 3.12; resampling length and a sine's frequency; chunk sizes | clicks from a WAV header passed as audio |
| Listen | turn detection from replayed Deepgram messages: `speech_final`, `UtteranceEnd` without it, interim words starting barge-in | a turn fired twice for one utterance |
| Speak | sentences cut at the right places; barge-in stops the audio and sends `clear` | audio still sent after barge-in |
| Full call | replayed audio to a booking in the store, through fakes for STT, TTS and the LLM, over the browser WebSocket and over Twilio's messages | a network call |

CI: ruff check, ruff format --check, mypy strict, pytest on Python 3.12, 3.13 and 3.14. No secrets.

## 9. Build order

- **Tuesday 8 December (no keys):** this plan; skeleton and CI; the business notes and schedule;
  the booking store with the concurrency tests; the tools; the LLM interface, scripted fake and
  Claude adapter; the conversation engine; the call log and prices; `callbook chat --fake`. If time
  is left: audio.py and the STT/TTS interfaces with fakes.
- **Wednesday 9 December (no keys):** audio.py; listen.py with Deepgram's streaming client and
  turn detection; speak.py with sentence chunking, Aura and barge-in; session.py; the web app with
  the browser demo, Twilio's webhook and media stream, and the calls page; the 30 scripted calls; the
  replay harness; the full-call tests.
- **Thursday 10 December (with keys):** caller audio for the scripted calls from Aura; recorded
  provider streams for the replay tests; the 30 calls in text mode and in voice mode; time to first
  sound, outcomes and cost measured; endpointing tuned; the README with the results first; a demo
  video from the browser.


*Tuesday 8 December, as built:* everything on Tuesday's list, plus the parts of Wednesday that
need no network: audio.py, listen.py's turn detection with a replay fake, and speak.py's sentence
splitting with a fake voice. Still for Wednesday: the Deepgram WebSocket clients, session.py,
the web app, the 30 scripted calls and the full-call tests. What changed on the way:

- **Phone numbers:** a ten-digit number starting 07 is refused. UK mobiles have eleven digits, so
  ten means a digit was lost, which is exactly the mishearing to catch on a phone line; ten digits
  are accepted only for the few 01 area codes and 0800 numbers that have them.
- **Text from two model responses in one turn** ("Let me check." then, after a tool, "I have nine
  or ten.") ran together as "check.I have"; the engine now keeps a space between them, or the
  sentence splitter would have held the first sentence back.
- **Twilio:** the trial blocks `<Stream>` and `<Dial><Number>`, found on its "try out voice" page
  after the plan's first draft of 5a; 5a and 5h already say so.
- **The μ-law code matches `audioop` byte for byte** on all 65,536 sample values and all 256
  codes (checked on Python 3.12, where `audioop` still exists).

*Wednesday 9 December, as built:* everything on Wednesday's list, still with no keys and no
network: Deepgram's streaming STT and Aura TTS clients over WebSockets, session.py, the web app
(the browser demo with a `--fake` mode, Twilio's webhook and media stream, the calls page) and
`callbook serve`, the 30 scripted calls with `callbook eval`, and full calls from replayed audio
to a booking over the browser socket and over Twilio's messages. Nothing has run against the live
services yet; that is Thursday. What changed on the way:

- **Aura's flush limit.** Deepgram takes at most 20 `Flush` messages in 60 seconds and ignores the
  rest until the window passes (docs, "Flush", checked 9 December). A flush per sentence could
  pass that on a quick back-and-forth, so the session sends a reply's first sentence alone (the
  first sound waits for nothing else) and joins later sentences that are already waiting, and the
  speaker counts flushes and waits for a free one rather than lose a sentence.
- **What the caller heard comes from marks.** The page and Twilio both send a mark back when
  playback reaches it. Marks are named `<reply>.<piece>` and `<reply>.end`; after a `clear`,
  Twilio sends back the marks it dropped, and marks from a reply that is over are ignored. Heard
  text is the pieces played to the end plus the share of the current one that time allows.
- **Hand-over on the phone needs no REST call.** Twilio runs the TwiML after `<Connect>` only
  once the server closes the stream, so calls are answered with `<Connect><Stream>` then a
  `<Redirect>`; when the session ends, the redirect gets `<Dial>` to the workshop desk after a
  hand-over, or `<Hangup/>`. `TWILIO_ACCOUNT_SID` left `.env.example`.
- **The media stream carries its own key.** Twilio's docs don't say the stream's WebSocket request
  is signed, so the webhook (checked with `X-Twilio-Signature`) puts an HMAC of the CallSid in a
  `<Parameter>`, and the stream is refused on `start` without it.
- **Silence gets fixed lines, not a model call:** after 8 seconds, "Hello? Are you still there?",
  then goodbye; the model hears about it with the caller's next words. A scripted call marks
  silence with an empty caller line.
- **Interruptions in text.** A scripted turn can set `interrupt_after_words`; the harness cuts the
  reply there and calls the same `interrupted()` as voice barge-in. Words said before the
  conversation even saw the previous sentence are carried into the next turn, not lost.
- **An expected outcome can be a list.** A question the notes don't cover is answered right with
  a message or a hand-over, so those scripts accept either, and Thursday's real runs won't fail on
  a choice the prompt allows. A guessed answer still fails.
- **The 30 calls' mix moved from 5i's draft:** 10 bookings (including a taken slot, a closed day,
  a job that won't fit before closing, a phone number corrected, an unknown service, too little
  notice and a caller who talks over the reply), 4 moves, 3 cancellations, 3 questions the notes
  answer, 4 they don't (stock, repair status, warranty, a crash-damage quote), 3 hand-overs (a
  complaint, asking for a person, out of hours), 1 emergency, a sales robocall and a silent line.
  Two answered questions and one emergency made room for spam, silence and the unknown service.
- **Replays follow the audio.** The live listener keeps every message with how much audio had been
  sent when it arrived (one JSON object per line), and the replay releases each message only once
  that much audio has come through the transport, so the full-call tests fail unless the caller's
  audio really flows. Today's three streams are written to Deepgram's documented shapes over
  synthetic caller audio; Thursday's recordings replace them in the same format.
- **One small module more,** `sockets.py`: the `websockets` client both Deepgram clients use, with
  its errors turned into two of callbook's own. Its real connection is tested against a server on
  127.0.0.1.

*Thursday 10 December, before the runs:* everything the live runs need, built and tested with no
keys: `callbook voices` (the callers' lines through Aura's REST endpoint, in both formats, into
eval/audio/), `callbook eval --yes` against Claude and `callbook eval --voice --yes` through the
live pipeline, both writing results files to eval/results/, `callbook results` for the numbers
from them, recordings of a few voice calls for the replay tests, and scrubbing. What changed on
the way:

- **Every paid command prints an estimate and sends nothing without `--yes`,** then stops before
  any request whose worst case could pass its cap (`--max-claude`, `--max-deepgram`): a model call
  counted at its whole `max_tokens` until its usage arrives, a sentence at its character price,
  audio by the frame. `callbook eval` against Claude used to start straight away; now it estimates
  first.
- **Callers read numbers a digit at a time.** Aura is given "0 7 7 0 0, 9 0 0, 2 0 1" and
  "Q B, 1 0 0 0 1" where the scripts say 07700 900201 and QB-10001, as a person reads them out.
  Two Aura voices take turns from call to call, neither of them the receptionist's.
- **The voice run is a caller on a simulated line, in real time.** The microphone sends a 20 ms
  frame every 20 ms, silence between lines, as the page does; the far end plays the reply's audio
  at real speed and sends the marks back as it reaches them. The caller answers once the reply has
  finished, cuts in after `interrupt_after_words` words at 2.5 words a second, says nothing on a
  silent turn, and hangs up after the last answer. Their wait is measured from where the line's
  speech ends in its audio to the reply's first audio, on one clock.
- **Certificates come from the system's trust store.** Python's default TLS context on this Mac
  (Homebrew's Python 3.12 and 3.14) has no CA certificates at all: a TLS handshake with it fails
  to verify (checked against pypi.org), so the Deepgram WebSockets would have failed on the first
  live call. sockets.py uses `truststore`, as the Anthropic SDK's HTTP client does on macOS.
- **Recordings, as planned:** Deepgram's messages in the listener's format, where each caller line
  started in the audio stream (the audio itself is in eval/audio/), Claude's response bodies read
  off the HTTP transport, and Aura's messages with each audio frame kept as its size. CI replays
  each stream, and a call nobody talked over replays as a whole call too. A call recorded from
  stand-ins goes through the same replays, so the replay is tested before any live run. The
  hand-written fixtures stay: they test edge cases on purpose (an `UtteranceEnd` with no
  `speech_final`, a barge-in at a set moment), which a live recording may never show.
- **Scrubbing:** request, project and message ids, and any UUID, become `[removed before
  publishing]` in everything a run writes: recordings, results files and the audio manifest.
- **Modules:** scrub.py, spend.py, voices.py, caller.py, recording.py, results.py, and evals.py,
  which now holds `callbook eval` (it was in chat.py). `truststore` is a direct dependency.

*Thursday 10 December, as built:* the live runs. The callers' 73 lines through Aura into
eval/audio/, in both formats; the 30 calls in text against Claude with thinking adaptive and with
it off, each run twice (before and after one fix); the 30 calls by voice in the browser format,
four of them recorded into tests/fixtures/recorded/, where the replay tests now run on them; and
the README with the results first. Not done: endpointing (only 300 ms was measured), a voice run in
the phone format, and the demo video, which comes from a live browser call after this. What the
runs found:

- **Text: 30 of 30 with thinking adaptive**, after 27 on the first run. Median 2.11 s from the
  caller's line to the first text (90th percentile 3.79 s), $0.0156 for all 30 calls. The first
  run's one real failure offered new times for a booking inside the 2-hour change window: the notes
  only say a change is free with 2 hours' notice, and the rule that it can't be made inside that
  lived in the move tool, which the model reaches after offering times. `find_booking` now marks
  each booking `can_change_by_phone`, with why and what to offer instead. The other two failures
  were scripts with no "yes" after the read-back the prompt asks for; the four move and cancel
  scripts that can end that way got a confirming last line.
- **Thinking stays adaptive** (5f's open question). Off, it was 27 of 30 at 1.63 s median, and it
  booked under 07700900026 when the caller had said "07700 90026", a digit short: it added a zero,
  which is exactly what the ten-digit check from Tuesday exists to catch and can't see once the
  model has done it. It also refused a full service at 15:30 on a Saturday that fits exactly, and
  didn't put a complaint through.
- **Voice: 20 of 30.** From the caller finishing to the first sound, median 2.73 s, 90th
  percentile 4.30 s (68 turns); from the caller's last word, median 3.68 s. Section 1 calls more
  than a second broken, so this is far off, and the model's first text is 2.32 s of the median.
  Cost per call, median $0.0199: Claude $0.0005 and Deepgram $0.0195, against 5f's estimate of
  $0.025. All 30 calls: $0.5704 in the call log; the spend meter, which counts high, $0.5896.
- **The ten voice failures.** Five ended with the receptionist asking something the fixed caller
  had no line for (a read-back to confirm, a hand-over or a message, a name it had misheard): the
  risk in section 10's fourth row. Two were booked under a misheard surname ("Lead a sprocket",
  "Zoe Padal"). Three went silent until the caller gave up after 45 s:
  - a stray interim word ("Zero") a second after the caller finished counted as a barge-in, so the
    reply stopped before it said anything; no turn followed it, and session.py starts the silence
    prompt only after a reply has finished, so nothing was said again;
  - in two calls the reply's first piece played and the rest never finished, with no error raised;
    the greeting in both had also taken 18 to 24 s longer than usual. Neither call was recorded,
    so the cause isn't known yet.
- **Names are the weak point of speech-to-text:** 5 of the 15 names the callers gave were misheard,
  all in failed calls.
- **Speech-to-text split 6 lines at pauses**, so 69 lines were heard as 75 turns. Wednesday's
  carry-over handled each one; the reply that had started was dropped before it made a sound.
- **The speech estimate was about a fifth low** (1,386 s of audio and 11,579 characters estimated,
  1,753 s and 13,872 measured). The $1.50 cap had room.
- **Scrubbing held.** Before committing, the results, the audio manifest and the recordings were
  searched for request, project and message ids, UUIDs, key shapes, emails and local paths: none,
  and 314 request ids already replaced.
- **Next:** a caller that answers follow-up questions (a model playing the caller from the
  script's facts), so the voice score measures the receptionist; spelling surnames before booking;
  the silence prompt after a barge-in that leads nowhere; a time limit on each piece of speech, and
  every voice call recorded so a stall can be read; then endpointing and the model's first words.

*Friday 11 December: voice round 2.* Thursday's voice score was 20 of 30, and reading the ten
failures one by one showed that half of them measured the harness, not the receptionist. Today
fixes that, built and tested with no keys and no network; the real runs come after, text first,
then voice. What changed and why:

- **A caller that answers follow-up questions** (caller_brain.py). Each script now says what its
  caller knows, under `caller`: what they want, their name and its spelling, number, booking
  reference, bike, and a message or a person if both are offered. After a reply that asks
  something, a model playing the caller (Claude Haiku 5.5 at low effort, whatever the receptionist
  runs on, so runs stay comparable) gets those facts, the call so far and the next fixed line, and
  answers NEXT for the fixed line or the caller's own words, from the facts only. The fixed lines
  stay the backbone: at most 4 lines are added to a call, and if the model fails the fixed line
  goes. The text run and the voice run share the logic; by voice, an added line is spoken by
  Aura's REST endpoint during the call in that call's caller voice, priced against
  `--max-deepgram` before it is asked for. The caller's model has its own HTTP client, so it never
  appears in the receptionist's recorded streams, and its cost is reported apart from the call's.
  Results mark every line `generated` or not. `--fake` keeps to the fixed lines. The silent call
  and the robocall have no facts, so nothing is ever added to them. Why: five of Thursday's ten
  failures were a reasonable question with no line to answer it.
- **Surnames are spelled before booking.** The read-back now spells the surname ("for Jo Smith,
  S-M-I-T-H, on ..."), and `book_appointment` takes `surname_spelled`. It refuses unless the letters
  match the surname and were said on this call, by the caller, or by the receptionist with a caller
  line after it. The check runs once the slot is known to be free, so a taken slot is still refused
  first, with its alternatives. The scripted check now fails a booking under a misspelled name and
  says so. Calls recorded before the check replay without it. Why: two calls were booked under a
  misheard surname, and reading a name back doesn't help when "Padal" and "Pedal" sound alike.
- **After a barge-in that leads nowhere** (2.5 s with no turn), the session carries on. A fixed line
  is said again. A reply that hadn't started is asked for again. A reply cut off midway goes back to
  the model with a note of what the caller heard. A reply that had finished streaming has its
  unsaid sentences played, with no model call. An interim result of one word with confidence below
  0.6 no longer stops a reply at all. Why: "Zero", a second after the caller finished, stopped a
  reply before it made a sound, and nothing was said again until the caller gave up.
- **A time limit on each piece of speech:** 5 s to its first audio, then from there 5 s plus
  twice the piece's length at 14 characters a second for the rest. On a timeout or a voice error, the voice is
  reset and the piece tried once more. After a second failure, a short line ("Sorry, the line broke
  up for a moment. Could you say that again?") and a logged error, and if that fails too, the call
  ends as "speech failed" rather than staying silent. A `Clear` waits at most 1 s. Why: two calls
  played a reply's first piece and then nothing, with no error.
- **Every voice call is recorded**, into eval/recordings/ in a folder named after the results file,
  which git ignores. The replay fixtures in tests/fixtures/recorded change only for calls named with
  `--record`. A recording keeps each added line's audio, so the caller's stream still rebuilds byte
  for byte and the call still replays whole. Results and recordings count resumed replies, ignored
  words, speech retries and fallback lines. Why: the two stalls weren't among the recorded calls,
  so their cause couldn't be read.
- **Estimates** count the caller's model (asked after each reply that asks something) and one
  added line per call that has facts, each a receptionist turn more and about 30 characters for
  Aura. For the 30 calls: about 148 model calls for the receptionist and 64 for the caller's model,
  about $0.05 of Claude with the cache as planned, and about $0.64 of Deepgram and 30 minutes for
  the voice run. The worst case, with every possible line added and every model call at its
  `max_tokens`, is now $7.19, far past the caps, which are what stop a run.
- **Tests can't reach the network:** a fixture refuses any connection that isn't to this machine.

*Friday 11 December, results:* to be filled in after the runs. Text: the score, and which lines
the caller's model added. Voice: the score against Thursday's 20 of 30, which of Thursday's ten
failures are gone, what the caller's model added, spelling refusals, resumed replies, speech
retries and fallbacks, any stall (read from its recording), time to first sound and the cost.

*Saturday 12 December: the first live voice run, stopped by hand after five calls,* because what
failed was mostly the harness. The caller's model, at low effort, wrote its reasoning as text and
all of it was spoken ("The receptionist asked me to confirm and spell my surname. The next scripted
line ..."); reasoning starting with "Next" read as NEXT, most likely why one caller hung up on "Is
that correct?". Its lines were made only after the answer had played, by the model and then Aura's
REST endpoint over a slow connection: 2 to 13 s, once 24 s, so every "are you still there?" in the
five calls was the caller still making a line, and one call ended for silence. A surname arrived as
"c a" because Aura's audio for that line stopped after "C-A", not because of endpointing. And "It
should be Lena, not Wenus" was heard as "Lina" and booked that way. What changed: only the caller's
`<say>` tag is said, and an answer without one is a listed failure that leaves the fixed line; after
the script ends the caller answers real questions; the caller starts on its line while the answer
plays and gives it up for the fixed line if it isn't ready 5 s after the answer ends (results give
`made_ms` and `late_ms`); a turn ending in a letter said on its own waits for `UtteranceEnd`, since
a real caller spelling pauses between letters too; a corrected first name is spelled and read back
before booking; and Ctrl+C stops a run cleanly, keeping the calls that finished. The rerun is still
to come.

*Saturday 12 December, the second live voice run: 23 of 30.* Four of the seven failures were the
harness or the network, three the receptionist. Three calls (book-unknown-service,
not-covered-insurance-quote, handover-out-of-hours) ended with the caller hanging up on a question:
its own line wasn't ready 5 s after the answer ended, and no fixed line was left to say instead.
The caller started on the line only once the answer's audio had all come, which on that
connection was 0.3 to 2.5 s before it finished playing in those calls, though its words had been
written 10 to 25 s before; a line then took 3 to 8 s to make (once 14 s), about 5 s at the median,
roughly 3.4 s plus 0.3 s for each second of speech, between the caller's model and Aura. A network
outage of about 38 s stopped two more. In move-by-reference Aura couldn't be reached for the
greeting on either try; the line saying it broke up played, but its end never came, so the caller
was still waiting for the greeting to finish when the speech-to-text, which had received no audio,
closed the call. In book-ebike-sunday the caller's second correction never reached the
speech-to-text. The receptionist's own failures: in book-ebike-sunday it read the surname back as
the word it heard, "Peddle", over the letters the caller spelled, P-E-D-A-L. In
book-too-little-notice it corrected itself aloud, then "Last check before I book" was said twice,
the second time by a speech retry: the audio came slower than it played, the limit on the whole
piece stopped it at 31 s while it was still coming, and the caller gave up waiting before anything
was booked. In book-wont-fit-before-closing it put the caller through, reason "other", on "That's
b o...": Aura's audio for the caller's line stopped two letters into B-R-A-K-E. All five added
lines that ended in spelled letters lost one to three of them; none of the other fifteen lost
anything.

What changed: a piece of speech now stops only after 5 s with no audio, so audio that keeps coming
plays on and isn't said twice. The letters a caller spells win over the word heard: in the
instructions, in a note beside the caller's words, and in `book_appointment`, which refuses a
surname spelled otherwise than the caller's latest spelling of it and counts a read-back only if
the caller didn't turn it down. The receptionist is told never to think aloud or correct itself in
a reply, and it can't put a caller through for "other" or "not covered by the notes" while their
last words stop partway, unless they asked for a person; it asks them to go on. On the caller's
side, the page is told when a reply's words are all written, and the caller starts on its line
then. A line of its own may be ready up to 6.5 s after the answer while a fixed line waits (a
caller's first words took 0.6 s at the median and 1.4 s at the 90th percentile to register, inside
the 8 s silence prompt); with none left, the caller waits for its line, up to the 45 s it waits for
any answer, and doesn't talk over the receptionist meanwhile. Results split `made_ms` into
`model_ms` and `speech_ms`. The caller's model runs with thinking off, is asked for its tag alone,
and has `max_tokens` 256; an answer cut off inside its tag is a failure. An added line that ends in
a spelling gets the word after it ("B-R-A-K-E, Brake."). The facts spell the first name as well,
so "Anna" for Ana gets corrected. A reply that broke up tells the page what was heard of it, so
the caller answers the words that were said. A caller with facts hangs up on goodbye, which two
callers in the day's text run didn't. Not changed: Aura's REST endpoint gets a new connection for
every line, where keeping one open would save two round trips a line, and results count a call
lost to the network against the receptionist.

*Saturday 12 December, the third live voice run, stopped by hand after eight calls: 3 passed,* on a
poor connection. All five failures ended with the receptionist's last question unanswered and
nothing booked: the read-back ("Shall I book that?", "Is all of that correct?") in four, and in
book-wont-fit-before-closing the free slot with a request to spell the surname. What the
receptionist said was right each time, but for one slip: book-too-little-notice's read-back still
gave the name as first heard, "Anna Roeder", beside the right letters, A-N-A, R-O-T-O-R. Both
causes were the harness's. In book-basic-service-thursday, book-too-little-notice and
book-wont-fit-before-closing the last reply's audio came at about a third of the speed it plays, as
the earlier replies in those calls had, so its end mark hadn't come when the caller's 45 s wait,
counted from the reply's words being written, ran out, and the caller hung up while the audio was
still coming. In book-wont-fit-before-closing Aura's connection ended first, after 11.6 s of the
sentence's audio and before its `Flushed`, and the retry started the sentence again; in
book-basic-service-thursday the one retry was for the "Thanks." before it, which had no audio for 5
s. In book-closed-day and book-bad-phone-corrected the read-back came after the last fixed line,
and the caller's model was never asked about it: it may add four lines a call, and in each call one
line that wasn't ready 6.5 s after its answer (still at Aura) had given way to the fixed line but
still counted, so the limit was used up and the caller hung up on the question. The wait for its
own line with no fixed line left never came into it.

What changed, all on the caller's side: it gives up only after 45 s with no audio at all, so audio
still coming, however slowly, is waited for. A reply whose end mark hasn't come counts as finished
once it has gone quiet: its words all written, the audio that came all played, and nothing more for
3 s, under the session's 5 s before it tries a piece again, so the caller answers what it heard
rather than hear it twice, and its answer stops the reply as any barge-in does. Only lines that are
said count against the caller's model's limit, and once no fixed line is left it may add two more.
With none left, the caller waits for its own line for as long as the call is up, and asks Aura once
more if the line fails. Aura's REST endpoint is asked over one client whose connection stays open
from line to line, which saves a TCP and a TLS handshake a line. And each call's results count what
the line did, summed for the run: replies whose audio came in slower than it plays, replies that
went quiet before their end mark, and lines of the caller's own that were late, printed beside a
failed call. The receptionist is unchanged. The rerun is still to come.

## 10. Risks

| Risk | What I'll do |
|---|---|
| Latency over a second | Stream every step; fixed greeting; sentence-level TTS; effort `low`; measure each stage separately so the slow one is known; compare thinking off and adaptive |
| The model invents a time or an answer | Times only from `find_slots`; the prompt says to answer only from the notes; the scripted calls include questions the notes don't cover, and they count as failures if answered |
| Dates like "next Thursday" | The next 14 dates written out in the prompt; tools refuse past, closed and far dates with a reason |
| Fixed caller lines don't fit the model's questions | Caller lines give information up front and are written to work in any order; failures are read and labelled, script or model. Since Friday, a model playing the caller answers from the script's facts |
| Deepgram's μ-law 8 kHz path behaves differently from the docs | The first real call on Thursday checks it; audio.py can decode to PCM and send `linear16` instead |
| The browser demo spends credit if left open | A demo token, a 5-minute limit per call, and a cap on calls per hour |
| Twilio trial can't stream | Built and tested offline; documented; the browser path is the demo |
| Three days is tight | The non-goals above; the phone path tested offline only; the web pages stay plain HTML |
