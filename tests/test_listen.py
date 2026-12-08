from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from callbook.listen import (
    CallerFinished,
    ListenEvent,
    ReplayListener,
    SpeechStarted,
    TurnDetector,
    Words,
    auth_header,
    listen_url,
)
from tests.deepgram_messages import results, speech_started, utterance_end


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
            results("um", final=False),
            utterance_end(1.0),  # nothing final collected
            {"type": "Metadata", "request_id": "x"},
        ]
    )
    assert finished(events) == []
    assert [e for e in events if isinstance(e, Words)] == [Words("um", False)]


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
