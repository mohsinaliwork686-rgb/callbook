from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from urllib.parse import parse_qs, urlparse

import pytest

from callbook import speak
from callbook.audio import PHONE
from callbook.sockets import SocketError
from callbook.speak import (
    CLEAR,
    CLOSE,
    FLUSH,
    DeepgramSpeaker,
    FakeSpeaker,
    SentenceSplitter,
    SpeakError,
    clean_for_speech,
    speak_message,
    speak_rest_url,
    speak_url,
)
from tests.fake_socket import ScriptedSocket, connector


def split(deltas: list[str], **kw: int) -> list[str]:
    splitter = SentenceSplitter(**kw)
    out = [s for d in deltas for s in splitter.push(d)]
    rest = splitter.flush()
    return out + ([rest] if rest else [])


def word_deltas(text: str) -> list[str]:
    words = text.split(" ")
    return [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]


# ---------------------------------------------------------------------------- sentences


def test_sentences_come_out_as_soon_as_they_end() -> None:
    splitter = SentenceSplitter()
    assert splitter.push("I have nine ") == []
    assert splitter.push("or ten on Thursday. Which ") == ["I have nine or ten on Thursday."]
    assert splitter.push("suits you?") == []  # the end isn't certain until more text or flush
    assert splitter.flush() == "Which suits you?"
    assert splitter.flush() is None


def test_questions_exclamations_and_quotes_end_sentences() -> None:
    text = 'Great! Is that all? She said "see you soon." Bye.'
    assert split(word_deltas(text)) == [
        "Great!",
        "Is that all?",
        'She said "see you soon."',
        "Bye.",
    ]


def test_prices_times_references_and_abbreviations_dont_split() -> None:
    text = "It's £12.50 at St. Mary's, e.g. by 9.30 tomorrow. Your reference is QB-10001."
    assert split(word_deltas(text)) == [
        "It's £12.50 at St. Mary's, e.g. by 9.30 tomorrow.",
        "Your reference is QB-10001.",
    ]


def test_a_long_first_sentence_is_cut_at_a_comma() -> None:
    text = (
        "A full service takes two and a half hours, so on Sunday the latest start is half "
        "past one. I could do one or half past."
    )
    assert split(word_deltas(text)) == [
        "A full service takes two and a half hours,",
        "so on Sunday the latest start is half past one.",
        "I could do one or half past.",
    ]


def test_only_the_first_sentence_is_cut_early() -> None:
    text = (
        "Sure. Then a full service takes two and a half hours, so the latest start on "
        "Sunday is half past one."
    )
    assert split(word_deltas(text)) == [
        "Sure.",
        "Then a full service takes two and a half hours, so the latest start on Sunday is "
        "half past one.",
    ]


def test_short_first_sentences_arent_cut() -> None:
    assert split(word_deltas("Yes, that's fine, see you then.")) == [
        "Yes, that's fine, see you then."
    ]


def test_whitespace_and_empty_text() -> None:
    assert split(["", "   ", "\n"]) == []
    assert split(["Line one\nLine two"]) == ["Line one", "Line two"]


def test_markdown_the_model_slips_in_isnt_read_out() -> None:
    assert clean_for_speech("**Open** until _six_.\n- Sunday: `10:00`") == (
        "Open until six. Sunday: 10:00"
    )
    assert clean_for_speech("Twenty-five pounds per wheel.") == "Twenty-five pounds per wheel."


# ---------------------------------------------------------------------------- deepgram


def test_the_phone_voice_is_raw_mulaw_at_8khz() -> None:
    ws = urlparse(speak_url(encoding="mulaw", sample_rate=8000))
    assert (ws.scheme, ws.netloc, ws.path) == ("wss", "api.deepgram.com", "/v1/speak")
    assert parse_qs(ws.query) == {
        "model": ["aura-2-thalia-en"],
        "encoding": ["mulaw"],
        "sample_rate": ["8000"],
    }
    rest = parse_qs(urlparse(speak_rest_url(encoding="linear16", sample_rate=16000)).query)
    assert rest["container"] == ["none"] and rest["encoding"] == ["linear16"]


def test_the_streaming_messages() -> None:
    assert speak_message("Hello.") == {"type": "Speak", "text": "Hello."}
    assert CLEAR == {"type": "Clear"}


# ---------------------------------------------------------------------------- the fake voice


def test_the_fake_voice_makes_silence_as_long_as_the_words() -> None:
    speaker = FakeSpeaker()

    async def run() -> list[bytes]:
        return [frame async for frame in speaker.speak("x" * 30)]  # two seconds

    frames = asyncio.run(run())
    assert len(frames) == 100 and all(f == b"\xff" * 160 for f in frames)
    assert speaker.characters == 30 and speaker.spoken == ["x" * 30]


def test_the_browser_fake_voice_is_16khz_pcm() -> None:
    speaker = FakeSpeaker(encoding="linear16", sample_rate=16000)

    async def run() -> bytes:
        return b"".join([frame async for frame in speaker.speak("Hi.")])

    audio = asyncio.run(run())
    assert len(audio) % 640 == 0 and set(audio) == {0}


def test_stopping_partway_stops_the_audio() -> None:
    speaker = FakeSpeaker(realtime=0.01)

    async def run() -> int:
        frames = 0
        async for _ in speaker.speak("A sentence long enough to interrupt halfway through."):
            frames += 1
            if frames == 5:
                break
        return frames

    assert asyncio.run(run()) == 5


@pytest.mark.parametrize(("text", "frames"), [("", 1), ("a", 3)])  # one letter: 67 ms
def test_short_text_makes_at_least_one_frame(text: str, frames: int) -> None:
    async def run() -> int:
        return len([f async for f in FakeSpeaker().speak(text)])

    assert asyncio.run(run()) == frames


# ---------------------------------------------------------------------------- aura's websocket


class Aura:
    """Answers like Deepgram's TTS WebSocket: Metadata first, then for each Speak and Flush one
    audio frame per ten characters and `Flushed`; `Clear` drops the rest and sends `Cleared`.
    The frames carry the sentence's first letter, so a test can tell whose audio it got."""

    def __init__(self, *, late_frames: int = 0, answer_flush: bool = True) -> None:
        self.sockets: list[ScriptedSocket] = []
        self.text = ""
        self.late_frames = late_frames  # frames already on the wire when Clear arrives
        self.answer_flush = answer_flush
        self.flushes = 0

    async def open(self) -> ScriptedSocket:
        socket = ScriptedSocket(answer=self.answer)
        socket.push({"type": "Metadata", "request_id": f"tts-{len(self.sockets)}"})
        self.sockets.append(socket)
        return socket

    def answer(self, socket: ScriptedSocket, message: str | bytes) -> None:
        data = json.loads(message)
        if data["type"] == "Speak":
            self.text = data["text"]
        elif data["type"] == "Flush" and self.answer_flush:
            self.flushes += 1
            frame = self.text[0].encode() * 160
            for _ in range(max(1, len(self.text) // 10)):
                socket.push(frame)
            socket.push({"type": "Flushed", "sequence_id": self.flushes - 1})
        elif data["type"] == "Clear":
            for _ in range(self.late_frames):
                socket.push(b"L" * 160)
            socket.push({"type": "Cleared", "sequence_id": self.flushes})


async def collect(speaker: DeepgramSpeaker, text: str, *, stop_after: int | None = None) -> bytes:
    audio = b""
    async with aclosing(speaker.speak(text)) as frames:
        async for frame in frames:
            audio += frame
            if stop_after is not None and len(audio) >= stop_after * 160:
                break
    return audio


def test_the_live_voice_connects_with_the_key_on_the_first_sentence() -> None:
    socket = ScriptedSocket(answer=Aura().answer)

    async def run() -> DeepgramSpeaker:
        speaker = DeepgramSpeaker.deepgram("dg-key", PHONE, connect=connector(socket))
        assert socket.url == ""  # nothing opened until there's something to say
        await collect(speaker, "Hello there, Ada.")
        return speaker

    speaker = asyncio.run(run())
    assert socket.headers == {"Authorization": "Token dg-key"}
    assert parse_qs(urlparse(socket.url).query) == {
        "model": ["aura-2-thalia-en"],
        "encoding": ["mulaw"],
        "sample_rate": ["8000"],
    }
    assert speaker.characters == len("Hello there, Ada.")


def test_a_sentence_is_every_frame_until_flushed() -> None:
    aura = Aura()

    async def run() -> tuple[DeepgramSpeaker, bytes, bytes]:
        speaker = DeepgramSpeaker(aura.open)
        first = await collect(speaker, "Nine or ten on Thursday?")
        aura.sockets[0].push({"type": "Warning", "description": "slow down", "code": "W1"})
        second = await collect(speaker, "Which would you like?")
        await speaker.close()
        return speaker, first, second

    speaker, first, second = asyncio.run(run())
    assert first == b"N" * 160 * 2 and second == b"W" * 160 * 2
    assert speaker.request_id == "tts-0" and speaker.warnings == ["W1: slow down"]
    assert speaker.spoken == ["Nine or ten on Thursday?", "Which would you like?"]
    sent = aura.sockets[0].texts()
    assert sent == [
        speak_message("Nine or ten on Thursday?"),
        FLUSH,
        speak_message("Which would you like?"),
        FLUSH,
        CLOSE,
    ]
    assert len(aura.sockets) == 1  # one connection for the call


def test_stopping_early_clears_and_the_next_sentence_gets_only_its_own_audio() -> None:
    aura = Aura(late_frames=3)

    async def run() -> tuple[bytes, bytes]:
        speaker = DeepgramSpeaker(aura.open)
        cut = await collect(speaker, "A long sentence about opening hours on Sunday.", stop_after=1)
        after = await collect(speaker, "Yes, Friday works.")
        return cut, after

    cut, after = asyncio.run(run())
    assert cut == b"A" * 160
    assert after == b"Y" * 160  # not the cut sentence's frames, nor the late ones
    sent = aura.sockets[0].texts()
    assert sent[2] == CLEAR and sent[3] == speak_message("Yes, Friday works.")


def test_the_flush_limit_is_waited_out_not_exceeded() -> None:
    aura = Aura()

    async def run() -> tuple[DeepgramSpeaker, float]:
        speaker = DeepgramSpeaker(aura.open, flush_limit=2, flush_window=0.2)
        started = time.monotonic()
        for text in ("One.", "Two.", "Three."):
            await collect(speaker, text)
        return speaker, time.monotonic() - started

    speaker, took = asyncio.run(run())
    assert speaker.flush_waits == 1 and took >= 0.15
    assert aura.flushes == 3


def test_a_dropped_connection_is_an_error_and_the_next_sentence_reconnects() -> None:
    aura = Aura(answer_flush=False)

    async def run() -> bytes:
        speaker = DeepgramSpeaker(aura.open)
        frames = speaker.speak("Hello.")
        aura_socket_ready = asyncio.create_task(collect_one(frames))
        await asyncio.sleep(0.01)
        aura.sockets[0].close_with(1011, "internal error")
        with pytest.raises(SpeakError, match="1011 internal error"):
            await aura_socket_ready
        aura.answer_flush = True
        return await collect(speaker, "Hello again.")

    assert asyncio.run(run()) == b"H" * 160
    assert len(aura.sockets) == 2


def test_silence_from_aura_times_out() -> None:
    aura = Aura(answer_flush=False)

    async def run() -> None:
        await collect(DeepgramSpeaker(aura.open, timeout=0.05), "Hello.")

    with pytest.raises(SpeakError, match="no audio from Aura"):
        asyncio.run(run())


def test_reset_drops_the_connection_and_the_next_sentence_starts_afresh() -> None:
    aura = Aura()

    async def run() -> tuple[DeepgramSpeaker, float]:
        speaker = DeepgramSpeaker(aura.open, flush_limit=1, flush_window=60)
        await collect(speaker, "One.")
        await speaker.reset()
        started = time.monotonic()
        await collect(speaker, "Two.")  # a new connection has a flush count of its own
        return speaker, time.monotonic() - started

    speaker, took = asyncio.run(run())
    assert len(aura.sockets) == 2 and aura.sockets[0].closed
    assert speaker.flush_waits == 0 and took < 1


def test_a_connection_that_wont_take_the_clear_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speak, "CLEAR_SECONDS", 0.05)
    aura = Aura()

    class Stuck(ScriptedSocket):
        async def send(self, message: str | bytes) -> None:
            if json.loads(message)["type"] == "Clear":
                await asyncio.sleep(3600)
            await super().send(message)

    async def open_stuck() -> ScriptedSocket:
        socket = Stuck(answer=aura.answer)
        aura.sockets.append(socket)
        return socket

    async def run() -> bytes:
        speaker = DeepgramSpeaker(open_stuck)
        await collect(speaker, "A long sentence about opening hours on Sunday.", stop_after=1)
        return await collect(speaker, "Yes, Friday works.")

    assert asyncio.run(run()) == b"Y" * 160
    assert len(aura.sockets) == 2  # the next sentence went on a new connection


def test_an_unreachable_voice_is_an_error() -> None:
    async def refuse() -> ScriptedSocket:
        raise SocketError("HTTP 401: Invalid credentials.")

    async def run() -> None:
        await collect(DeepgramSpeaker(refuse), "Hello.")

    with pytest.raises(SpeakError, match="401"):
        asyncio.run(run())


def test_empty_text_says_nothing_and_opens_nothing() -> None:
    aura = Aura()

    async def run() -> bytes:
        return await collect(DeepgramSpeaker(aura.open), "   ")

    assert asyncio.run(run()) == b"" and aura.sockets == []


async def collect_one(frames: AsyncIterator[bytes]) -> bytes:
    async for frame in frames:
        return frame
    return b""
