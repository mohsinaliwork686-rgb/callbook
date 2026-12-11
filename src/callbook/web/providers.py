"""Where a call's model, ears, mouth and diary come from.

Live: Claude, Deepgram's streaming STT and Aura TTS, the real diary and clock. Fake: the bundled
demo call, with its scripted model replies, a scripted caller who says its lines in turn, a silent
fake voice that takes as long as the words would, and a fresh diary at the script's moment, so
the page works with no keys and gives the same booking every time."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import anthropic

from callbook.audio import AudioFormat
from callbook.business import Business
from callbook.claude import ClaudeLLM, claude_client
from callbook.clock import Clock, FixedClock, SystemClock
from callbook.config import Settings
from callbook.listen import DeepgramListener, Listener, ScriptedCaller
from callbook.llm import LLM
from callbook.scripts import CallScript, demo_script, prepare_store
from callbook.speak import DeepgramSpeaker, FakeSpeaker, Speaker
from callbook.store import BookingStore


@dataclass
class CallParts:
    llm: LLM
    listener: Listener
    speaker: Speaker
    store: BookingStore
    clock: Clock
    # Set for real speech services, so the call log prices them.
    stt_model: str | None = None
    tts_voice: str | None = None
    cleanup: Callable[[], None] = field(default=lambda: None)
    # Off only to replay a call recorded before the booking tool checked the surname's spelling.
    confirm_spelling: bool = True


class Provider(Protocol):
    mode: str  # "live" or "fake", shown on the page

    async def parts(self, audio_format: AudioFormat) -> CallParts: ...


class LiveProvider:
    mode = "live"

    def __init__(self, settings: Settings, business: Business) -> None:
        if not settings.deepgram_api_key:
            raise ValueError("the live voice needs DEEPGRAM_API_KEY")
        self.settings = settings
        self.business = business
        self.clock = SystemClock(business.zone)
        self.store = BookingStore(settings.db_path, business, self.clock)
        self._client: anthropic.AsyncAnthropic | None = None

    async def parts(self, audio_format: AudioFormat) -> CallParts:
        s = self.settings
        assert s.deepgram_api_key is not None
        if self._client is None:
            self._client = claude_client()
        listener = await DeepgramListener.open(
            s.deepgram_api_key,
            audio_format,
            model=s.stt_model,
            endpointing_ms=s.endpointing_ms,
            utterance_end_ms=s.utterance_end_ms,
        )
        speaker = DeepgramSpeaker.deepgram(s.deepgram_api_key, audio_format, voice=s.tts_voice)
        llm = ClaudeLLM(self._client, model=s.model, effort=s.effort, thinking=s.thinking)
        return CallParts(llm, listener, speaker, self.store, self.clock, s.stt_model, s.tts_voice)


class FakeProvider:
    mode = "fake"

    def __init__(
        self,
        business: Business,
        script: CallScript | None = None,
        *,
        pause: float = 1.0,
        words_per_second: float = 3.0,
        realtime: float = 1.0,
        model_delay: float = 0.03,
    ) -> None:
        self.business = business
        self.script = script or demo_script(business)
        self.pause = pause
        self.words_per_second = words_per_second
        self.realtime = realtime
        self.model_delay = model_delay

    async def parts(self, audio_format: AudioFormat) -> CallParts:
        folder = Path(tempfile.mkdtemp(prefix="callbook-fake-"))
        clock = FixedClock(self.script.now)
        store = prepare_store(self.script, self.business, folder / "diary.db", clock)
        return CallParts(
            llm=self.script.fake_llm(delay=self.model_delay),
            listener=ScriptedCaller(
                [turn.caller for turn in self.script.turns],
                pause=self.pause,
                words_per_second=self.words_per_second,
            ),
            speaker=FakeSpeaker(
                encoding=audio_format.encoding,
                sample_rate=audio_format.sample_rate,
                realtime=self.realtime,
            ),
            store=store,
            clock=clock,
            cleanup=lambda: shutil.rmtree(folder, ignore_errors=True),
        )
