from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from callbook.audio import BROWSER, PHONE
from callbook.listen import (
    CLOSE_STREAM,
    KEEP_ALIVE,
    CallerFinished,
    DeepgramListener,
    Listener,
    ListenError,
    ListenEvent,
    Recorded,
    ReplayListener,
    ScriptedCaller,
    SpeechStarted,
    TurnDetector,
    Words,
    auth_header,
    ends_in_a_letter,
    listen_url,
    read_recording,
    write_recording,
)
from callbook.sockets import SocketError
from tests.deepgram_messages import results, speech_started, utterance_end
from tests.fake_socket import ScriptedSocket, connector


def feed_all(messages: list[dict[str, Any]]) -> list[ListenEvent]:
    detector = TurnDetector()
    return [event for m in messages for event in detector.feed(m)]


def finished(events: list[ListenEvent]) -> list[CallerFinished]:
    return [e for e in events if isinstance(e, CallerFinished)]


# ---------------------------------------------------------------------------- the address


def test_the_phone_address_asks_for_mulaw_at_8khz_with_turn_signals() -> None:
    url = urlparse(listen_url(encoding="mulaw", sample_rate=8000))
    assert (url.scheme, url.netloc, url.path) == ("wss", "api.deepgram.com", "/v1/listen")
    params = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert params == {
        "model": "nova-3",
        "language": "en",
        "encoding": "mulaw",
        "sample_rate": "8000",
        "channels": "1",
        "interim_results": "true",
        "endpointing": "300",
        "utterance_end_ms": "1000",
        "vad_events": "true",
        "smart_format": "true",
    }


def test_the_browser_address_and_the_auth_header() -> None:
    params = parse_qs(
        urlparse(listen_url(encoding="linear16", sample_rate=16000, endpointing_ms=500)).query
    )
    assert params["encoding"] == ["linear16"] and params["sample_rate"] == ["16000"]
    assert params["endpointing"] == ["500"]
    assert auth_header("abc") == {"Authorization": "Token abc"}


def test_utterance_end_outside_deepgrams_range_is_refused() -> None:
    with pytest.raises(ValueError, match="1000 and 5000"):
        listen_url(encoding="mulaw", sample_rate=8000, utterance_end_ms=500)


# ---------------------------------------------------------------------------- turns


def test_speech_final_ends_the_turn_with_every_final_piece() -> None:
    events = feed_all(
        [
            speech_started(0.4),
            results("I'd like", final=False, start=0.4, end=0.9),
            results("I'd like to book", final=True, start=0.4, end=1.3),
            results("a basic", final=False, start=1.3, end=1.8),
            results("a basic service.", final=True, speech_final=True, start=1.3, end=2.1),
        ]
    )
    assert isinstance(events[0], SpeechStarted) and events[0].at == 0.4
    words = [e for e in events if isinstance(e, Words)]
    assert [w.final for w in words] == [False, True, False, True]
    [turn] = finished(events)
    assert turn.text == "I'd like to book a basic service."
    assert turn.by == "speech_final" and turn.last_word_end == pytest.approx(2.1)


def test_utterance_end_finishes_a_turn_speech_final_missed() -> None:
    # Background noise kept speech_final from firing; UtteranceEnd still comes.
    events = feed_all(
        [
            results("Can I move my booking", final=True, start=0.0, end=1.5),
            results("to Friday?", final=True, start=1.5, end=2.2),
            utterance_end(2.2),
        ]
    )
    [turn] = finished(events)
    assert turn.text == "Can I move my booking to Friday?" and turn.by == "utterance_end"


def test_utterance_end_after_speech_final_doesnt_end_the_turn_twice() -> None:
    events = feed_all(
        [
            results("Yes please.", final=True, speech_final=True, end=0.8),
            utterance_end(0.8),
        ]
    )
    assert len(finished(events)) == 1


def test_an_already_finalised_utterance_end_is_ignored() -> None:
    events = feed_all([results("Hello", final=True, end=0.5), utterance_end(-1)])
    assert finished(events) == []


def test_silence_and_interim_guesses_alone_never_end_a_turn() -> None:
    events = feed_all(
        [
            results("", final=True, speech_final=True),  # a pause with nothing said
            results("um", final=False, confidence=0.41),
            utterance_end(1.0),  # nothing final collected
            {"type": "Metadata", "request_id": "x"},
        ]
    )
    assert finished(events) == []
    # The guess's confidence comes with it, for the session to tell a stray word from speech.
    assert [e for e in events if isinstance(e, Words)] == [Words("um", False, 0.41)]


def test_a_spelled_surname_is_one_turn_though_the_caller_pauses_between_letters() -> None:
    # A pause of endpointing's 300 ms after "C A" is a speech_final. On 12 December the
    # receptionist answered a fragment like that ("Please go on spelling your surname, starting
    # from C A"); a turn that ends in a letter now waits for UtteranceEnd.
    events = feed_all(
        [
            results("Yes, that's right. The surname is c a", final=True, start=0.0, end=2.4),
            results("", final=True, speech_final=True, start=2.4, end=2.8),
            results("s s e", final=True, speech_final=True, start=3.0, end=3.9),
            results("t t e.", final=True, speech_final=True, start=4.2, end=5.0),
            utterance_end(5.0),
            utterance_end(5.0),  # Deepgram can send another; the turn ends once
        ]
    )
    [turn] = finished(events)
    assert turn.text == "Yes, that's right. The surname is c a s s e t t e."
    assert turn.by == "utterance_end" and turn.last_word_end == pytest.approx(5.0)


def test_a_spelling_followed_by_words_ends_at_speech_final_as_usual() -> None:
    events = feed_all(
        [
            results("It's S-P-O-K-E", final=True, speech_final=True, end=1.6),
            results("Priya Spoke.", final=True, speech_final=True, start=1.9, end=2.6),
            results("Thanks.", final=True, speech_final=True, start=6.0, end=6.4),
        ]
    )
    assert [(t.text, t.by) for t in finished(events)] == [
        ("It's S-P-O-K-E Priya Spoke.", "speech_final"),
        ("Thanks.", "speech_final"),
    ]


def test_a_held_turn_ends_at_utterance_end_even_one_already_finalised() -> None:
    events = feed_all([results("double T", final=True, speech_final=True), utterance_end(-1)])
    assert [(t.text, t.by) for t in finished(events)] == [("double T", "utterance_end")]


def test_what_counts_as_ending_in_a_letter() -> None:
    for spelled in ("the surname is c a", "S-P-O", "C, A, double S", "Yes, I.", "It's C"):
        assert ends_in_a_letter(spelled), spelled
    for said in ("Spoke.", "07700 900201.", "Yes please.", "", "QB-10001"):
        assert not ends_in_a_letter(said), said


def test_turns_follow_one_another() -> None:
    events = feed_all(
        [
            results("Basic service.", final=True, speech_final=True, end=1.0),
            results("Thursday morning.", final=True, speech_final=True, start=3.0, end=4.0),
        ]
    )
    assert [t.text for t in finished(events)] == ["Basic service.", "Thursday morning."]


# ---------------------------------------------------------------------------- the replay fake


def test_the_replay_listener_plays_messages_and_counts_audio() -> None:
    listener = ReplayListener(
        [results("When do you close", final=True, speech_final=True, end=1.2)]
    )

    async def run() -> list[ListenEvent]:
        await listener.send(bytes(160))
        await listener.send(bytes(160))
        return [e async for e in listener.events()]

    events = asyncio.run(run())
    assert listener.audio_bytes == 320
    assert [e.text for e in finished(events)] == ["When do you close"]


def test_a_closed_replay_listener_stops() -> None:
    listener = ReplayListener(
        [
            results("one", final=True, speech_final=True),
            results("two", final=True, speech_final=True),
        ]
    )

    async def run() -> list[ListenEvent]:
        out = []
        async for event in listener.events():
            out.append(event)
            if isinstance(event, CallerFinished):
                await listener.close()
        return out

    assert [e.text for e in finished(asyncio.run(run()))] == ["one"]


# ---------------------------------------------------------------------------- deepgram's stream


def test_opening_the_stream_sends_the_key_and_asks_for_the_calls_format() -> None:
    socket = ScriptedSocket()

    async def run() -> DeepgramListener:
        return await DeepgramListener.open(
            "dg-key", PHONE, endpointing_ms=400, connect=connector(socket)
        )

    listener = asyncio.run(run())
    assert socket.headers == {"Authorization": "Token dg-key"}
    params = parse_qs(urlparse(socket.url).query)
    assert params["encoding"] == ["mulaw"] and params["sample_rate"] == ["8000"]
    assert params["endpointing"] == ["400"]
    assert listener.format == PHONE


def test_a_refused_stream_says_why() -> None:
    async def refuse(url: str, headers: Mapping[str, str]) -> ScriptedSocket:
        raise SocketError("HTTP 401: Invalid credentials.")

    async def run() -> None:
        await DeepgramListener.open("bad", PHONE, connect=refuse)

    with pytest.raises(ListenError, match="401: Invalid credentials"):
        asyncio.run(run())


def test_audio_goes_out_raw_and_results_come_back_as_turns() -> None:
    async def run() -> tuple[ScriptedSocket, DeepgramListener, list[ListenEvent]]:
        socket = ScriptedSocket()
        listener = DeepgramListener(socket, PHONE)
        await listener.send(b"\xff" * 160)
        await listener.send(b"\x7f" * 160)
        await listener.send(b"")  # nothing to send
        socket.push({"type": "Metadata", "request_id": "req-1"})
        socket.push(results("Basic service, please.", final=True, speech_final=True, end=0.04))
        socket.push(b"\x00")  # Deepgram doesn't send binary frames; ignored if it does
        socket.close_with(1000)
        events = [e async for e in listener.events()]
        return socket, listener, events

    socket, listener, events = asyncio.run(run())
    assert socket.audio() == b"\xff" * 160 + b"\x7f" * 160
    assert [e.text for e in finished(events)] == ["Basic service, please."]
    assert listener.request_id == "req-1"
    assert listener.audio_bytes == 320 and listener.audio_seconds == pytest.approx(0.04)
    # Each message is kept with the audio time it arrived at: the replay format.
    assert [r.audio_s for r in listener.recording] == [0.04, 0.04]
    assert listener.recording[1].message["speech_final"] is True


def test_keep_alive_goes_out_as_text_only_when_no_audio_does() -> None:
    async def run() -> tuple[int, int, list[dict[str, Any]]]:
        socket = ScriptedSocket()
        listener = DeepgramListener(socket, BROWSER, keepalive_seconds=0.05)
        reader = asyncio.create_task(drain(listener))
        for _ in range(15):  # audio every 10 ms for 150 ms: no keep-alive needed
            await listener.send(bytes(640))
            await asyncio.sleep(0.01)
        while_talking = listener.keepalives
        await asyncio.sleep(0.2)  # silence: keep-alives every 50 ms
        when_quiet = listener.keepalives
        await listener.close()
        await reader
        return while_talking, when_quiet, socket.texts()

    while_talking, when_quiet, texts = asyncio.run(run())
    assert while_talking == 0
    assert when_quiet >= 2
    assert texts[:when_quiet] == [KEEP_ALIVE] * when_quiet
    assert texts[-1] == CLOSE_STREAM


def test_closing_asks_for_the_last_results_and_waits_for_them() -> None:
    def deepgram(socket: ScriptedSocket, message: str | bytes) -> None:
        if message == json.dumps(CLOSE_STREAM):
            socket.push(results("Thanks, bye.", final=True, speech_final=True))
            socket.push({"type": "Metadata", "request_id": "req-2"})
            socket.close_with(1000)

    async def run() -> tuple[ScriptedSocket, list[ListenEvent]]:
        socket = ScriptedSocket(answer=deepgram)
        listener = DeepgramListener(socket, PHONE)
        seen: list[ListenEvent] = []

        async def read() -> None:
            seen.extend([e async for e in listener.events()])

        reader = asyncio.create_task(read())
        await asyncio.sleep(0)
        await listener.close()
        await reader
        await listener.send(bytes(160))  # after closing: dropped, no error
        return socket, seen

    socket, events = asyncio.run(run())
    assert [e.text for e in finished(events)] == ["Thanks, bye."]
    assert socket.closed and socket.audio() == b""


def test_an_abnormal_close_is_an_error_with_deepgrams_reason() -> None:
    async def run() -> None:
        socket = ScriptedSocket([results("Hello", final=False)])
        socket.close_with(1011, "NET-0001")
        listener = DeepgramListener(socket, PHONE)
        await drain(listener)

    with pytest.raises(ListenError, match="1011 NET-0001"):
        asyncio.run(run())


def test_sending_into_a_dropped_stream_doesnt_raise() -> None:
    async def run() -> DeepgramListener:
        socket = ScriptedSocket()
        socket.closed = True
        listener = DeepgramListener(socket, PHONE)
        await listener.send(bytes(160))
        await listener.send(bytes(160))
        return listener

    assert asyncio.run(run()).audio_bytes == 0


def test_a_recording_round_trips_through_a_file(tmp_path: Path) -> None:
    recording = [
        Recorded(0.0, {"type": "Metadata", "request_id": "x"}),
        Recorded(1.24, results("Half nine.", final=True, speech_final=True, end=1.2)),
    ]
    write_recording(tmp_path / "call.jsonl", recording)
    assert read_recording(tmp_path / "call.jsonl") == recording
    assert len((tmp_path / "call.jsonl").read_text().splitlines()) == 2


# ---------------------------------------------------------------------------- replay by audio


def test_a_recorded_replay_waits_for_the_audio_it_was_heard_in() -> None:
    recording = [
        Recorded(0.5, results("Can I book", final=False, end=0.5)),
        Recorded(1.0, results("Can I book a puncture repair?", final=True, speech_final=True)),
    ]

    async def run() -> list[tuple[float, ListenEvent]]:
        listener = ReplayListener(recording, audio_format=PHONE, keep_audio=True)
        seen: list[tuple[float, ListenEvent]] = []

        async def read() -> None:
            async for event in listener.events():
                seen.append((listener.audio_seconds, event))

        reader = asyncio.create_task(read())
        for _ in range(60):  # 1.2 s of 20 ms frames
            await listener.send(bytes(160))
            await asyncio.sleep(0)
        await reader
        assert len(listener.audio) == 60 * 160
        return seen

    seen = asyncio.run(run())
    assert seen[0][0] >= 0.5 and isinstance(seen[0][1], Words)
    assert seen[-1][0] >= 1.0 and isinstance(seen[-1][1], CallerFinished)


def test_a_replay_with_no_audio_coming_ends_when_closed() -> None:
    async def run() -> list[ListenEvent]:
        listener = ReplayListener([Recorded(1.0, utterance_end(1.0))], audio_format=PHONE)
        reader = asyncio.create_task(drain(listener))
        await asyncio.sleep(0.01)
        await listener.close()
        return await reader

    assert asyncio.run(run()) == []


# ---------------------------------------------------------------------------- the scripted caller


def test_the_scripted_caller_speaks_only_after_the_receptionist() -> None:
    async def run() -> list[ListenEvent]:
        caller = ScriptedCaller(
            ["Basic service Thursday.", "Yes."], pause=0.0, words_per_second=1000
        )
        events: list[ListenEvent] = []

        async def read() -> None:
            async for event in caller.events():
                events.append(event)

        reader = asyncio.create_task(read())
        await asyncio.sleep(0.01)
        assert events == []  # the greeting hasn't finished
        caller.receptionist_done()
        await asyncio.sleep(0.05)
        assert [e.text for e in finished(events)] == ["Basic service Thursday."]
        caller.receptionist_done()
        await asyncio.sleep(0.05)
        caller.receptionist_done()  # after the last reply, the caller hangs up
        await asyncio.wait_for(reader, 1)
        return events

    events = asyncio.run(run())
    assert [e.text for e in finished(events)] == ["Basic service Thursday.", "Yes."]
    words = [e for e in events if isinstance(e, Words)]
    assert words[0] == Words("Basic", final=False) and words[1].final


async def drain(listener: Listener) -> list[ListenEvent]:
    return [e async for e in listener.events()]
