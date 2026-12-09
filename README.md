# callbook

[![ci](https://github.com/mohsinaliwork686-rgb/callbook/actions/workflows/ci.yml/badge.svg)](https://github.com/mohsinaliwork686-rgb/callbook/actions/workflows/ci.yml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12 to 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)

**Status: in progress (8 to 10 December 2026).** The booking store, tools, conversation engine,
call log and text-mode CLI work and are tested, and so does the voice side as of 9 December:
streaming speech in and out through Deepgram, barge-in, the browser microphone demo
(`callbook serve --fake` plays it with no keys), Twilio's webhook and media stream, and 30 scripted
calls (`callbook eval --fake`), all tested with replayed provider messages and no network. Nothing
has run against the live services yet: the real runs, the measured results and the demo video come
on 10 December. The plan is in [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md).

An AI receptionist for one small workshop, Quillbrook Cycles, a made-up bike shop. It answers
questions only from the business's own notes, books, moves and cancels workshop appointments in a
SQLite diary that can't double-book (even when two calls ask for the same slot at once), takes
messages, and hands the call to a person when the notes don't cover something or the caller asks.
Every call is logged with its transcript, tool calls, timings and cost.

Python, Claude Haiku 5.5 for the conversation, SQLite for bookings and the call log; Deepgram for
speech and Twilio for the phone line from 9 December.

## Try it

Needs Python 3.12 or later. No keys needed for the scripted demo.

```sh
git clone https://github.com/mohsinaliwork686-rgb/callbook
cd callbook
python -m venv .venv && . .venv/bin/activate
pip install -e .

callbook chat --fake     # a scripted call through the real engine, tools and booking store
```

`--fake` plays a recorded conversation: the caller's lines and the model's replies come from a
script, but every tool call runs for real against a fresh booking store, and the call is logged.
Then `callbook calls` lists it and `callbook show <id>` prints the transcript, the tool calls, the
timings and the cost.

To talk to it in text with Claude, put `ANTHROPIC_API_KEY` in your environment and run
`callbook chat`. Settings are in [.env.example](.env.example).

## Non-goals

One business, one language (English), inbound calls only. Not a call centre: no queues, menus,
outbound or sales calls, payments or call recordings.
