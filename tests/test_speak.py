from __future__ import annotations

import asyncio
from urllib.parse import parse_qs, urlparse

import pytest

from callbook.speak import (
    CLEAR,
    FakeSpeaker,
    SentenceSplitter,
    clean_for_speech,
    speak_message,
    speak_rest_url,
    speak_url,
)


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
