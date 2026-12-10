"""Recording provider streams: Claude's response bodies read off the HTTP transport, Aura's
messages off its socket, a recorded call written scrubbed and read back."""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from pathlib import Path
from typing import Any

import anthropic
import httpx2

from callbook.audio import BROWSER, AudioChunk, silence, write_wav
from callbook.claude import ClaudeLLM
from callbook.listen import Recorded as Heard
from callbook.llm import ModelRequest, TextDelta
from callbook.recording import (
    RecordingSocket,
    RecordingTransport,
    caller_audio,
    read_recorded_call,
    recorded_calls,
    write_recorded_call,
)
from callbook.scrub import REMOVED
from tests.claude_stream import Recorded, Streamed
from tests.fake_socket import ScriptedSocket
from tests.voice_kit import DG_REQUEST_ID, message_id, tone

REQUEST = ModelRequest(
    system=[{"type": "text", "text": "notes"}],
    messages=[{"role": "user", "content": "When do you close?"}],
    tools=[],
)
REPLY = Streamed([("thinking", "sig-1"), ("text", "We close at six today. Anything else?")])


def client(transport: RecordingTransport) -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(
        api_key="test-no-key",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=transport),
    )


def test_a_response_body_is_kept_as_it_streamed_and_the_request_asks_for_it_plain() -> None:
    mock = Recorded([REPLY, REPLY], message_id=message_id)
    seen: list[str] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers.get("accept-encoding", ""))
        return mock.handler()(request)

    transport = RecordingTransport(httpx2.MockTransport(handle))
    llm = ClaudeLLM(client(transport))

    async def go() -> str:
        return "".join([e.text async for e in llm.stream(REQUEST) if isinstance(e, TextDelta)])

    assert asyncio.run(go()) == "We close at six today. Anything else?"  # not recording
    sink: list[dict[str, Any]] = []
    transport.sink = sink
    assert asyncio.run(go()) == "We close at six today. Anything else?"
    [entry] = sink
    assert entry["status"] == 200 and entry["complete"] is True
    assert entry["content_type"] == "text/event-stream"
    assert entry["body"] == REPLY.body(message_id(2))
    assert seen[1] == "identity" and seen[0] != "identity"


def test_a_stream_cut_off_is_kept_as_far_as_it_came() -> None:
    long = Streamed([("text", "one two three four five six seven eight nine ten")])
    transport = RecordingTransport(Recorded([long]).transport())
    sink: list[dict[str, Any]] = []
    transport.sink = sink
    llm = ClaudeLLM(client(transport))

    async def go() -> None:
        async with aclosing(llm.stream(REQUEST)) as events:
            async for _ in events:
                break

    asyncio.run(go())
    [entry] = sink
    assert entry["complete"] is False and "message_start" in entry["body"]


def test_a_socket_is_noted_both_ways_with_audio_as_its_size() -> None:
    inner = ScriptedSocket([{"type": "Metadata", "request_id": DG_REQUEST_ID}, b"\x00" * 640])
    log: list[dict[str, object]] = []
    socket = RecordingSocket(inner, log)

    async def go() -> None:
        await socket.send(json.dumps({"type": "Speak", "text": "Hi."}))
        await socket.recv()
        await socket.recv()
        await socket.close()

    asyncio.run(go())
    assert log == [
        {"out": {"type": "Speak", "text": "Hi."}},
        {"in": {"type": "Metadata", "request_id": DG_REQUEST_ID}},
        {"in_audio": 640},
    ]
    assert inner.closed


def test_a_recorded_call_is_written_scrubbed_and_rebuilds_the_callers_audio(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "audio"
    (audio / "browser").mkdir(parents=True)
    line = tone(0.5, 16000)
    write_wav(audio / "browser/question-sunday-hours-1.wav", AudioChunk(line, 16000))
    folder = tmp_path / "recorded" / "question-sunday-hours"
    removed = write_recorded_call(
        folder,
        call={
            "script": "question-sunday-hours",
            "format": {"encoding": "linear16", "sample_rate": 16000},
            "caller": {"audio_bytes": 64000, "lines": [{"turn": 1, "at_bytes": 12800}]},
        },
        listen=[Heard(0.0, {"type": "Metadata", "request_id": DG_REQUEST_ID})],
        claude=[{"status": 200, "body": REPLY.body(message_id(1)), "complete": True}],
        speak=[{"in": {"type": "Metadata", "request_id": DG_REQUEST_ID}}, {"in_audio": 640}],
    )
    assert removed == 3
    assert recorded_calls(tmp_path / "recorded") == [folder]
    recorded = read_recorded_call(folder)
    assert recorded.format == BROWSER
    assert recorded.listen[0].message["request_id"] == REMOVED
    assert message_id(1) not in recorded.claude[0]["body"]
    assert recorded.speak[0]["in"]["request_id"] == REMOVED
    rebuilt = caller_audio(recorded, audio)
    assert len(rebuilt) == 64000
    assert rebuilt[:12800] == silence(BROWSER, 12800)
    assert rebuilt[12800 : 12800 + len(line)] == line
    assert rebuilt[12800 + len(line) :] == bytes(64000 - 12800 - len(line))
    assert recorded_calls(tmp_path / "nowhere") == []
