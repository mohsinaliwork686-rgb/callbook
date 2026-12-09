"""Whole calls, from replayed audio to the end state in the diary, through the web app, with no
network: over the browser's WebSocket and over Twilio's webhook, media stream and redirect.

The caller's audio goes in through the transport as the page or Twilio would send it. Speech-to-
text is a replayed Deepgram stream that releases each message only once that much audio has
arrived, so nothing is heard unless the audio really flows; the model is scripted; the voice is
the fake one. The engine, tools, store, session, transports and call log are all the real ones."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from callbook.audio import BROWSER, PHONE, AudioFormat
from callbook.business import Business
from callbook.calls import CallLog
from callbook.clock import FixedClock
from callbook.listen import ReplayListener
from callbook.llm import ScriptedLLM, ScriptedReply, ToolCall
from callbook.scripts import CallScript, demo_script, prepare_store
from callbook.speak import FakeSpeaker
from callbook.store import BookingStore
from callbook.web import CallParts, WebConfig, create_app, twilio
from tests.conftest import NOW
from tests.full_call_kit import (
    BrowserCaller,
    TwilioCaller,
    caller_audio,
    recording,
    turn_ends,
)

PUBLIC = "https://callbook.example"
TOKEN = "tw-token"


class ReplayProvider:
    """A call's parts for a replayed call, kept so the test can look at them afterwards."""

    mode = "replay"

    def __init__(
        self,
        business: Business,
        script: CallScript,
        stream: str,
        folder: Path,
        llm: Callable[[], ScriptedLLM] | None = None,
    ) -> None:
        self.business = business
        self.script = script
        self.stream = recording(stream)
        self.folder = folder
        self.make_llm = llm or script.fake_llm
        self.listener: ReplayListener | None = None
        self.store: BookingStore | None = None
        self.llm: ScriptedLLM | None = None

    async def parts(self, audio_format: AudioFormat) -> CallParts:
        clock = FixedClock(self.script.now)
        self.store = prepare_store(self.script, self.business, self.folder / "diary.db", clock)
        self.listener = ReplayListener(self.stream, audio_format=audio_format, keep_audio=True)
        self.llm = self.make_llm()
        speaker = FakeSpeaker(encoding=audio_format.encoding, sample_rate=audio_format.sample_rate)
        return CallParts(self.llm, self.listener, speaker, self.store, clock)


def app_for(provider: ReplayProvider, db_path: Path) -> tuple[TestClient, CallLog]:
    log = CallLog(db_path, FixedClock(NOW))
    config = WebConfig(public_url=PUBLIC, twilio_auth_token=TOKEN, silence_seconds=60)
    return TestClient(create_app(provider, provider.business, log, config)), log


def signed_post(client: TestClient, path: str, form: dict[str, str]) -> str:
    headers = {"X-Twilio-Signature": twilio.signature(TOKEN, PUBLIC + path, form.items())}
    reply = client.post(path, data=form, headers=headers)
    assert reply.status_code == 200
    return reply.text


def answer(client: TestClient, call_sid: str) -> dict[str, str]:
    """Twilio's webhook for a new call, and the stream parameters its TwiML gives."""
    twiml = signed_post(client, "/twilio/voice", {"CallSid": call_sid, "From": "+447700900123"})
    assert '<Stream url="wss://callbook.example/twilio/media">' in twiml
    return dict(re.findall(r'<Parameter name="(\w+)" value="([^"]*)"/>', twiml))


# ---------------------------------------------------------------------------- over Twilio


def test_a_phone_call_from_replayed_audio_to_a_booking(
    business: Business, db_path: Path, tmp_path: Path
) -> None:
    script = demo_script(business)
    provider = ReplayProvider(business, script, "demo-call", tmp_path)
    client, log = app_for(provider, db_path)
    audio = caller_audio(provider.stream, PHONE)
    ends = turn_ends(provider.stream, PHONE)
    assert len(ends) == 6  # one per caller line, one of them ended by UtteranceEnd

    with client:
        parameters = answer(client, "CA0001")
        with client.websocket_connect("/twilio/media") as ws:
            caller = TwilioCaller(ws)
            caller.start("CA0001", parameters)
            sent = 0
            for turn, end in enumerate(ends):
                caller.until_mark(f"{turn + 1}.end")  # the greeting, then each reply, heard
                caller.say(audio[sent:end])
                sent = end
            caller.until_mark(f"{len(ends) + 1}.end")
            caller.hang_up("CA0001")
            caller.until_closed()
        after = signed_post(client, "/twilio/after", {"CallSid": "CA0001"})

    # The diary has the booking the call was for.
    assert provider.store is not None
    [booking] = provider.store.bookings()
    assert (booking.service, f"{booking.day} {booking.start:%H:%M}") == (
        "full-service",
        "2026-12-10 09:30",
    )
    assert (booking.name, booking.phone) == ("Ada Sprocket", "07700900123")
    # The caller's μ-law reached speech-to-text byte for byte, as Deepgram would get it.
    assert provider.listener is not None and bytes(provider.listener.audio) == audio[:sent]
    # The receptionist's audio went back as 20 ms of μ-law per media message, with no header.
    assert set(caller.payload_sizes[:-1]) == {160} and caller.audio[:4] != b"RIFF"
    assert caller.marks()[:3] == ["1.0", "1.end", "2.0"]
    # The call log: a phone call from the caller's number, every turn timed.
    [record] = log.recent()
    assert record.channel == "phone" and record.caller == "+447700900123"
    assert record.outcome == "booked"
    assert len(record.first_sound_latencies()) == 6
    ended = [e.data["by"] for e in record.events if e.data.get("name") == "call_ended"]
    assert ended == ["caller hung up"]
    assert after.endswith("<Response><Hangup/></Response>")


def test_talking_over_the_receptionist_on_the_phone_clears_twilios_buffer(
    business: Business, db_path: Path, tmp_path: Path
) -> None:
    slots = ToolCall("find_slots", {"service": "basic-service", "date": "2026-12-10"})
    friday = ToolCall("find_slots", {"service": "basic-service", "date": "2026-12-11"})
    long_reply = (
        "We have nine, half past nine or ten on Thursday morning. "
        "There's plenty in the afternoon too, from one until five."
    )

    def llm() -> ScriptedLLM:
        return ScriptedLLM.of(
            [
                ScriptedReply(tool_calls=(slots,)),
                ScriptedReply(long_reply),
                ScriptedReply(tool_calls=(friday,)),
                ScriptedReply("Friday's fine. Nine, half past nine or ten?"),
            ]
        )

    script = demo_script(business)
    provider = ReplayProvider(business, script, "barge-in", tmp_path, llm)
    client, log = app_for(provider, db_path)
    audio = caller_audio(provider.stream, PHONE)
    first, second = turn_ends(provider.stream, PHONE)

    with client:
        parameters = answer(client, "CA0002")
        with client.websocket_connect("/twilio/media") as ws:
            caller = TwilioCaller(ws)
            caller.start("CA0002", parameters)
            caller.until_mark("1.end")
            caller.say(audio[:first])
            caller.until_mark("2.0")  # the first sentence has played
            caller.hold = True  # the second is still playing when the caller cuts in
            caller.say(audio[first:second])
            caller.until_mark("3.end")
            caller.hang_up("CA0002")
            caller.until_closed()

    events = [m["event"] for m in caller.received]
    assert events.count("clear") == 1
    cleared = events.index("clear")
    # After the clear, nothing more of reply 2: every mark that follows belongs to reply 3.
    later = [m["mark"]["name"] for m in caller.received[cleared:] if m["event"] == "mark"]
    assert later and all(name.startswith("3.") for name in later)
    # Reply 2 had been written in full, so the model keeps it and is told how much was heard.
    assert provider.llm is not None
    history = provider.llm.requests[2].messages
    assert history[-2] == {"role": "user", "content": "Actually, Friday would be better."}
    note = history[-1]
    assert note["role"] == "system"
    assert str(note["content"]).startswith(
        'The caller interrupted your last reply. They heard only: "We have nine, half past '
        "nine or ten on Thursday morning."
    )
    [record] = log.recent()
    assert record.barge_ins() == 1
    cut = [e.data for e in record.events if e.kind == "agent" and e.data.get("interrupted")]
    assert len(cut) == 1 and cut[0]["text"].startswith("We have nine")


def test_a_hand_over_on_the_phone_ends_with_twilio_dialling_the_workshop(
    business: Business, db_path: Path, tmp_path: Path
) -> None:
    transfer = ToolCall(
        "transfer_to_person", {"reason": "asked for a person", "summary": "Asked for a person."}
    )

    def llm() -> ScriptedLLM:
        return ScriptedLLM.of(
            [ScriptedReply(tool_calls=(transfer,)), ScriptedReply("Putting you through now.")]
        )

    provider = ReplayProvider(business, demo_script(business), "handover", tmp_path, llm)
    client, log = app_for(provider, db_path)
    audio = caller_audio(provider.stream, PHONE)
    [end] = turn_ends(provider.stream, PHONE)

    with client:
        parameters = answer(client, "CA0003")
        with client.websocket_connect("/twilio/media") as ws:
            caller = TwilioCaller(ws)
            caller.start("CA0003", parameters)
            caller.until_mark("1.end")
            caller.say(audio[:end])
            caller.until_closed()  # the server closes the stream once the line is heard
        after = signed_post(client, "/twilio/after", {"CallSid": "CA0003"})

    assert "2.end" in caller.marks()
    assert after.endswith("<Response><Dial>+441632960141</Dial></Response>")
    [record] = log.recent()
    assert record.outcome == "handover"
    handover = [e.data for e in record.events if e.kind == "handover"]
    assert handover == [
        {
            "reason": "asked for a person",
            "summary": "Asked for a person.",
            "to": "the workshop desk",
        }
    ]
    # A second request for the same call (Twilio retrying) no longer dials anyone.
    again = signed_post(client, "/twilio/after", {"CallSid": "CA0003"})
    assert again.endswith("<Hangup/></Response>")


# ---------------------------------------------------------------------------- over the browser


@pytest.mark.parametrize("hang_up", [True, False], ids=["caller hangs up", "caller goes quiet"])
def test_a_browser_call_from_replayed_audio_to_a_booking(
    business: Business, db_path: Path, tmp_path: Path, hang_up: bool
) -> None:
    script = demo_script(business)
    provider = ReplayProvider(business, script, "demo-call", tmp_path)
    client, log = app_for(provider, db_path)
    audio = caller_audio(provider.stream, BROWSER)
    ends = turn_ends(provider.stream, BROWSER)

    with client, client.websocket_connect("/ws/browser") as ws:
        caller = BrowserCaller(ws)
        sent = 0
        for turn, end in enumerate(ends):
            caller.until_mark(f"{turn + 1}.end")
            caller.say(audio[sent:end])
            sent = end
        caller.until_mark(f"{len(ends) + 1}.end")
        if hang_up:
            caller.hang_up()
        else:
            caller.say(audio[sent:])  # the rest of the recording: the stream ends, so does the call
            sent = len(audio)
        ended = caller.until("ended")

    assert ended["outcome"] == "booked"
    assert ended["by"] == ("caller hung up" if hang_up else "caller finished")
    # The page's PCM reached speech-to-text byte for byte. A caller who goes quiet sends audio
    # until the call ends; what arrives after that isn't fed to anything.
    assert provider.listener is not None
    heard = bytes(provider.listener.audio)
    assert audio[:sent].startswith(heard) and len(heard) >= ends[-1]
    assert set(caller.frame_sizes[:-1]) == {640} and len(caller.audio) % 2 == 0
    turns = [e["text"] for e in caller.of("turn")]
    assert turns == [t.caller for t in script.turns]
    booked = [e for e in caller.of("tool") if e["name"] == "book_appointment"]
    assert booked[0]["ok"] and booked[0]["result"]["reference"] == "QB-10001"
    [record] = log.recent()
    assert record.channel == "browser" and record.outcome == "booked"
    stages = [e.data["name"] for e in record.events if e.kind == "stage"]
    for stage in ("caller_finished", "first_text", "first_sentence", "first_audio", "reply_played"):
        assert stages.count(stage) == 6, stage
    assert "audio_start" in stages
