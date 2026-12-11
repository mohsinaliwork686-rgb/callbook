"""Replaying a recorded call (recording.py) stream by stream, and as a whole call, with no
network. The same checks run on the calls recorded from the live services
(tests/fixtures/recorded/) and on a call the voice harness records from the stand-ins in
voice_kit.py, so the recording and the replay are tested together even before the live run."""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from callbook.audio import BROWSER, AudioFormat
from callbook.business import Business
from callbook.calls import CallLog
from callbook.claude import ClaudeLLM
from callbook.clock import FixedClock
from callbook.listen import CallerFinished, ListenEvent, ReplayListener, TurnDetector
from callbook.llm import ModelRequest, ModelTurn, TextDelta
from callbook.recording import RecordedCall, caller_audio
from callbook.scripts import CallScript, prepare_store
from callbook.speak import DeepgramSpeaker, FakeSpeaker
from callbook.tools import tool_schemas
from callbook.web import CallParts, WebConfig, create_app
from tests.claude_stream import Recorded
from tests.fake_socket import ScriptedSocket
from tests.full_call_kit import BrowserCaller, turn_ends


def heard_turns(recorded: RecordedCall) -> list[str]:
    """What the recorded Deepgram stream says the caller said, turn by turn."""
    detector = TurnDetector()
    return [
        e.text
        for r in recorded.listen
        for e in detector.feed(r.message)
        if isinstance(e, CallerFinished)
    ]


def replay_listen(recorded: RecordedCall, audio: bytes) -> list[str]:
    """The recorded messages released only as the caller's audio arrives: every turn ends, in
    order, and none before its audio has been sent."""
    audio_format = recorded.format

    async def go() -> list[str]:
        listener = ReplayListener(recorded.listen, audio_format=audio_format)
        texts: list[str] = []

        async def feed() -> None:
            for start in range(0, len(audio), audio_format.frame_bytes):
                await listener.send(audio[start : start + audio_format.frame_bytes])
                await asyncio.sleep(0)
            await asyncio.sleep(0.01)
            await listener.close()

        feeding = asyncio.create_task(feed())
        event: ListenEvent
        async for event in listener.events():
            if isinstance(event, CallerFinished):
                texts.append(event.text)
        await feeding
        return texts

    return asyncio.run(go())


def sse_events(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len("data:") :])
        for line in body.splitlines()
        if line.startswith("data:") and line[len("data:") :].strip().startswith("{")
    ]


def complete_bodies(recorded: RecordedCall) -> list[str]:
    return [
        str(e["body"])
        for e in recorded.claude
        if e.get("status") == 200 and e.get("complete") and "message_stop" in e["body"]
    ]


def replay_claude(recorded: RecordedCall, business: Business) -> list[tuple[str, str, str]]:
    """Each complete recorded response through the real SDK and the adapter, as (text the
    adapter streamed, text in the recording, the stop reason both give)."""
    bodies = complete_bodies(recorded)
    mock = Recorded([*bodies])
    llm = ClaudeLLM(mock.client())
    request = ModelRequest(
        system=[{"type": "text", "text": "notes"}],
        messages=[{"role": "user", "content": "hello"}],
        tools=tool_schemas([s.id for s in business.services]),
    )

    async def one() -> tuple[str, str | None]:
        text = ""
        turn: ModelTurn | None = None
        async for event in llm.stream(request):
            if isinstance(event, TextDelta):
                text += event.text
            else:
                turn = event
        assert turn is not None
        return text, turn.stop_reason

    out = []
    for body in bodies:
        events = sse_events(body)
        written = "".join(
            e["delta"]["text"]
            for e in events
            if e["type"] == "content_block_delta" and e["delta"].get("type") == "text_delta"
        )
        [delta] = [e for e in events if e["type"] == "message_delta"]
        streamed, stop = asyncio.run(one())
        assert stop == delta["delta"]["stop_reason"]
        out.append((streamed, written, str(stop)))
    return out


def replay_speak(recorded: RecordedCall) -> list[tuple[int, int]]:
    """Each sentence Aura spoke, up to the first one cut off, through the real voice client over
    a socket that answers with the recorded messages: (audio bytes now, audio bytes then)."""
    log = recorded.speak
    if not log:
        return []
    first_out = next((i for i, e in enumerate(log) if "out" in e), len(log))
    sentences: list[tuple[str, int]] = []  # (text, audio bytes recorded for it)
    answers: list[list[dict[str, Any]]] = []  # what came back after each message sent
    for i, entry in enumerate(log[first_out:], start=first_out):
        if "out" not in entry:
            continue
        kind = entry["out"].get("type")
        if kind in ("Clear", "Close"):
            break
        following = []
        for later in log[i + 1 :]:
            if "out" in later:
                break
            following.append(later)
        answers.append(following)
        if kind == "Speak":
            sentences.append((str(entry["out"]["text"]), 0))
        elif kind == "Flush" and sentences:
            text, _ = sentences[-1]
            sentences[-1] = (text, sum(int(e.get("in_audio", 0)) for e in following))
    if not sentences:
        return []

    def push(socket: ScriptedSocket, items: list[dict[str, Any]]) -> None:
        for item in items:
            if "in_audio" in item:
                socket.push(bytes(int(item["in_audio"])))
            elif "in" in item:
                socket.push(item["in"])

    replies = iter(answers)

    def answer(socket: ScriptedSocket, message: str | bytes) -> None:
        push(socket, next(replies, []))

    async def go() -> list[int]:
        socket = ScriptedSocket(answer=answer)
        push(socket, log[:first_out])

        async def open_socket() -> ScriptedSocket:
            return socket

        speaker = DeepgramSpeaker(open_socket, timeout=2.0)
        sizes = []
        for text, _ in sentences:
            size = 0
            async with aclosing(speaker.speak(text)) as audio:
                async for chunk in audio:
                    size += len(chunk)
            sizes.append(size)
        return sizes

    sizes = asyncio.run(go())
    return [(now, then) for now, (_, then) in zip(sizes, sentences, strict=True)]


def can_replay_whole(recorded: RecordedCall) -> bool:
    """A call replays turn by turn only if nobody talked over a reply and no silence prompt
    played: when a caller cut in depends on how long the voice took, which a replay doesn't
    reproduce."""
    call = recorded.call
    return (
        call["barge_ins"] == 0
        and call["silence_prompts"] == 0
        and call["unmetered_model_calls"] == 0
        and recorded.format == BROWSER
    )


def replay_whole(
    recorded: RecordedCall, script: CallScript, business: Business, audio_root: Path, tmp: Path
) -> dict[str, Any]:
    """The whole call again through the web app's browser socket: the real caller audio, the
    recorded speech-to-text, the recorded Claude responses through the real SDK, a fake voice.
    Returns the `ended` event."""
    audio_format: AudioFormat = recorded.format
    audio = caller_audio(recorded, audio_root)
    ends = turn_ends(recorded.listen, audio_format)
    bodies = complete_bodies(recorded)

    class Provider:
        mode = "replay"

        async def parts(self, fmt: AudioFormat) -> CallParts:
            clock = FixedClock(script.now)
            store = prepare_store(script, business, tmp / "diary.db", clock)
            return CallParts(
                ClaudeLLM(Recorded([*bodies]).client()),
                ReplayListener(recorded.listen, audio_format=fmt),
                FakeSpeaker(encoding=fmt.encoding, sample_rate=fmt.sample_rate),
                store,
                clock,
                # Calls recorded before the spelling check were booked without a spelling.
                confirm_spelling=bool(recorded.call.get("confirm_spelling")),
            )

    log = CallLog(tmp / "log.db", FixedClock(script.now))
    app = create_app(Provider(), business, log, WebConfig(silence_seconds=60))
    with TestClient(app) as client, client.websocket_connect("/ws/browser") as ws:
        caller = BrowserCaller(ws)
        sent = 0
        for turn, end in enumerate(ends):
            caller.until_mark(f"{turn + 1}.end")
            caller.say(audio[sent:end])
            sent = end
        caller.until_mark(f"{len(ends) + 1}.end")
        caller.hang_up()
        return caller.until("ended")
