"""The callers' voices: lines read the way people say numbers, generated once in both formats,
the estimate first, the cap, and nothing paid for twice; and the lines the caller's model adds,
spoken during the call in the same voice and on the same cap."""

from __future__ import annotations

import asyncio
import io
import json
import threading
from collections.abc import Callable
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx2
import pytest

from callbook.audio import BROWSER, PHONE, read_wav, speech_span
from callbook.business import Business
from callbook.scripts import CallScript, load_scripts
from callbook.scrub import REMOVED
from callbook.speak import SpeakError
from callbook.spend import Budget, BudgetStop, speech_cost
from callbook.voices import (
    CALLER_VOICES,
    AuraRest,
    SpokenLines,
    caller_lines,
    caller_voice,
    line_audio,
    pending,
    read_manifest,
    run_voices,
    spoken_form,
)
from tests.voice_kit import DG_REQUEST_ID, tone_voice

CALLS = Path(__file__).resolve().parents[1] / "eval" / "calls"
TODAY = date(2026, 12, 10)
AUDIO = b"\x01\x02" * 4000  # Aura's raw audio for a line, a second of μ-law at 8 kHz


@pytest.fixture
def scripts(business: Business) -> list[CallScript]:
    return load_scripts(CALLS, business)


def voices(
    scripts: list[CallScript], root: Path, *, yes: bool = True, **kw: Any
) -> tuple[int, str, str, list[tuple[str, str]]]:
    synthesize, asked = tone_voice()
    out, err = io.StringIO(), io.StringIO()
    code = run_voices(
        scripts,
        root,
        api_key=kw.pop("api_key", None),
        yes=yes,
        only=kw.pop("only", None),
        voice=kw.pop("voice", None),
        max_deepgram=kw.pop("max_deepgram", 1.0),
        out=out,
        err=err,
        today=TODAY,
        synthesize=kw.pop("synthesize", synthesize),
    )
    return code, out.getvalue(), err.getvalue(), asked


def test_numbers_are_read_out_a_digit_at_a_time() -> None:
    assert spoken_form("I'm Tom Cassette, 07700 900201.") == (
        "I'm Tom Cassette, 0 7 7 0 0, 9 0 0, 2 0 1."
    )
    assert spoken_form("Lena Sprocket, 01632 960204.") == "Lena Sprocket, 0 1 6 3 2, 9 6 0, 2 0 4."
    # The number that lost a digit is read as it is, so the receptionist can catch it.
    assert spoken_form("Mia Chainring, 07700 90026.") == "Mia Chainring, 0 7 7 0 0, 9 0 0, 2 6."
    assert spoken_form("move my booking, QB-10001, to Friday") == (
        "move my booking, Q B, 1 0 0 0 1, to Friday"
    )
    assert spoken_form("Have you got a Millrace Trail 3?") == "Have you got a Millrace Trail 3?"


def test_every_spoken_line_gets_a_voice_by_its_calls_place(scripts: list[CallScript]) -> None:
    lines = caller_lines(scripts)
    assert len(lines) == 73  # the silent call's two turns have no audio
    assert {line.voice for line in lines} == set(CALLER_VOICES)
    first, second = scripts[0].id, scripts[1].id
    assert {line.voice for line in lines if line.call == first} == {CALLER_VOICES[0]}
    assert {line.voice for line in lines if line.call == second} == {CALLER_VOICES[1]}
    assert "aura-2-thalia-en" not in CALLER_VOICES  # never the receptionist's voice
    assert lines[0].path("browser") == "browser/book-basic-service-thursday-1.wav"


def test_without_yes_it_only_estimates(scripts: list[CallScript], tmp_path: Path) -> None:
    code, out, _, asked = voices(scripts, tmp_path / "audio", yes=False)
    assert code == 0 and asked == [] and not (tmp_path / "audio").exists()
    characters = sum(line.characters for line in caller_lines(scripts)) * 2
    assert f"characters: {characters:,}" in out and "$0.030 per 1,000" in out
    assert "nothing was sent" in out


def test_a_key_is_needed_to_send(scripts: list[CallScript], tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    code = run_voices(
        scripts,
        tmp_path,
        api_key=None,
        yes=True,
        voice=None,
        max_deepgram=1.0,
        out=out,
        err=err,
        today=TODAY,
    )
    assert code == 2 and "DEEPGRAM_API_KEY" in err.getvalue()


def test_each_line_is_made_in_both_formats_once(scripts: list[CallScript], tmp_path: Path) -> None:
    root = tmp_path / "audio"
    chosen = ["book-basic-service-thursday", "move-by-reference"]
    code, out, _, asked = voices(scripts, root, only=chosen)
    assert code == 0, out
    assert len(asked) == 2 * 6  # four lines and two, each twice
    assert asked[0] == (
        "Hi, can I book a basic service for Thursday morning? I'm Tom Cassette, "
        "0 7 7 0 0, 9 0 0, 2 0 1.",
        CALLER_VOICES[0],
    )
    browser = read_wav(root / "browser/book-basic-service-thursday-1.wav")
    phone = read_wav(root / "phone/book-basic-service-thursday-1.wav")
    assert (browser.rate, phone.rate) == (16000, 8000)
    assert (root / "phone/book-basic-service-thursday-1.wav").read_bytes()[20:22] == b"\x07\x00"
    assert abs(browser.duration_ms - phone.duration_ms) < 1
    manifest = read_manifest(root)
    entry = next(e for e in manifest["lines"] if e["call"] == "move-by-reference")
    assert (
        entry["voice"]
        == CALLER_VOICES[scripts.index(next(s for s in scripts if s.id == "move-by-reference")) % 2]
    )
    assert entry["text"].startswith("I need to move my booking, QB-10001")
    assert entry["spoken"].startswith("I need to move my booking, Q B, 1 0 0 0 1")
    assert entry["characters"] == len(entry["spoken"])
    span = speech_span(read_wav(root / entry["files"]["browser"]["path"]).pcm, 16000)
    assert span is not None and entry["files"]["browser"]["speech_ends_s"] == pytest.approx(
        span[1], abs=0.001
    )
    # Again: everything is there, so nothing is sent or paid for.
    code, out, _, asked = voices(scripts, root, only=chosen)
    assert code == 0 and asked == [] and "nothing to send" in out
    # A different voice is different audio: those lines are made again.
    assert len(pending(caller_lines(scripts, ("aura-2-thalia-en",)), root)) == 2 * 73


def test_the_cap_stops_before_a_line_that_would_pass_it(
    scripts: list[CallScript], tmp_path: Path
) -> None:
    root = tmp_path / "audio"
    code, out, err, asked = voices(scripts, root, max_deepgram=0.01)
    assert code == 1 and "past the $0.01 cap" in err
    made = sum(e["characters"] * len(e["files"]) for e in read_manifest(root)["lines"])
    assert made * 0.030 / 1000 <= 0.01
    assert len(asked) == len(list(root.rglob("*.wav"))) > 0  # every line paid for was kept


def test_a_refused_line_is_reported(scripts: list[CallScript], tmp_path: Path) -> None:
    def refuse(text: str, voice: str, audio_format: object) -> bytes:
        raise SpeakError("Aura said HTTP 400: unknown voice")

    code, _, err, _ = voices(
        scripts, tmp_path, synthesize=refuse, only=["silence", "spam-robocall"]
    )
    assert code == 1 and "unknown voice" in err


def aura_answering(
    handle: Callable[[httpx2.Request], httpx2.Response],
) -> tuple[AuraRest, list[httpx2.Request]]:
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return handle(request)

    return AuraRest("dg-key", transport=httpx2.MockTransport(handler)), sent


def test_the_rest_request_asks_for_raw_audio_in_the_calls_format() -> None:
    synthesize, sent = aura_answering(lambda request: httpx2.Response(200, content=AUDIO))
    assert synthesize("Ten o'clock, please.", "aura-2-apollo-en", PHONE) == AUDIO
    [request] = sent
    assert str(request.url) == (
        "https://api.deepgram.com/v1/speak?model=aura-2-apollo-en&encoding=mulaw"
        "&sample_rate=8000&container=none"
    )
    assert request.method == "POST" and request.headers["Authorization"] == "Token dg-key"
    assert request.headers["Content-Type"] == "application/json"
    assert json.loads(request.content) == {"text": "Ten o'clock, please."}
    assert type(synthesize.tls).__module__.startswith("truststore")


def test_an_http_error_says_why_without_the_request_id() -> None:
    body = json.dumps({"err_msg": "Bad voice", "request_id": DG_REQUEST_ID}).encode()
    synthesize, _ = aura_answering(lambda request: httpx2.Response(400, content=body))
    with pytest.raises(SpeakError) as raised:
        synthesize("Hi", "aura-2-nobody-en", BROWSER)
    assert "HTTP 400" in str(raised.value) and "Bad voice" in str(raised.value)
    assert DG_REQUEST_ID not in str(raised.value) and REMOVED in str(raised.value)


def test_aura_out_of_reach_is_a_speech_error() -> None:
    def unreachable(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectTimeout("timed out", request=request)

    synthesize, _ = aura_answering(unreachable)
    with pytest.raises(SpeakError, match="couldn't reach Aura: timed out"):
        synthesize("Hi", CALLER_VOICES[0], BROWSER)


class CountingAura(BaseHTTPRequestHandler):
    """Aura's REST endpoint on this machine, over HTTP/1.1, noting each connection made to it."""

    protocol_version = "HTTP/1.1"
    connections: list[object] = []

    def setup(self) -> None:
        self.connections.append(self.client_address)
        super().setup()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Length", str(len(AUDIO)))
        self.end_headers()
        self.wfile.write(AUDIO)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def test_every_line_goes_over_one_connection_kept_open() -> None:
    # 12 December, third run: lines of the caller's own were often still at Aura 6.5 s after the
    # answer, and each was a new connection: a TCP and a TLS handshake more a line.
    CountingAura.connections = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), CountingAura)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    aura = AuraRest("dg-key", base=f"http://127.0.0.1:{server.server_port}/v1/speak")
    try:
        # Asked from a thread each time, as the voice run asks for a line of the caller's own.
        spoken = SpokenLines(aura, CALLER_VOICES[0], PHONE, Budget({"deepgram": 1.0}))

        async def three() -> list[bytes]:
            return [(await spoken(text))[0] for text in ("Yes.", "P-E-D-A-L.", "That's right.")]

        assert asyncio.run(three()) == [AUDIO] * 3
        assert aura("Thanks.", CALLER_VOICES[0], PHONE) == AUDIO
    finally:
        aura.close()
        server.shutdown()
        server.server_close()
    assert len(CountingAura.connections) == 1


def test_a_line_is_read_in_either_format(scripts: list[CallScript], tmp_path: Path) -> None:
    root = tmp_path / "audio"
    voices(scripts, root, only=["handover-asks-for-person"])
    (root / "phone/handover-asks-for-person-1.wav").unlink()
    phone, ends = line_audio(root, "handover-asks-for-person", 1, PHONE)
    browser, browser_ends = line_audio(root, "handover-asks-for-person", 1, BROWSER)
    assert abs(len(phone) * 4 - len(browser)) <= 4  # 8 kHz μ-law from the 16 kHz file: a quarter
    assert ends is not None and browser_ends is not None and abs(ends - browser_ends) < 0.03
    with pytest.raises(FileNotFoundError, match="callbook voices"):
        line_audio(root, "silence", 1, PHONE)


def test_a_line_the_callers_model_adds_is_spoken_in_the_calls_voice_and_metered(
    scripts: list[CallScript], tmp_path: Path
) -> None:
    root = tmp_path / "audio"
    voices(scripts, root, only=["handover-asks-for-person"])
    voice = caller_voice(root, "handover-asks-for-person")
    assert voice in CALLER_VOICES
    assert caller_voice(root, "not-made-yet") == CALLER_VOICES[0]
    synthesize, asked = tone_voice()
    budget = Budget({"deepgram": 1.0})
    spoken = SpokenLines(synthesize, voice, BROWSER, budget)
    audio, ends = asyncio.run(spoken("It's 01632 960210."))
    words = "It's 0 1 6 3 2, 9 6 0, 2 1 0."
    assert asked == [(words, voice)]  # read out as the fixed lines are
    assert spoken.characters == len(words)
    assert budget.spent["deepgram"] == pytest.approx(spoken.cost)
    assert spoken.cost == pytest.approx(speech_cost(len(words), voice))
    assert len(audio) % 2 == 0 and ends is not None and 0 < ends <= BROWSER.seconds(len(audio))


def test_the_cap_stops_a_line_of_their_own_before_aura_is_asked() -> None:
    synthesize, asked = tone_voice()
    spoken = SpokenLines(synthesize, CALLER_VOICES[0], BROWSER, Budget({"deepgram": 0.0}))
    with pytest.raises(BudgetStop):
        asyncio.run(spoken("P-E-D-A-L."))
    assert asked == [] and spoken.characters == 0
