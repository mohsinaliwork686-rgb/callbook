from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from callbook.audio import AudioFormat
from callbook.business import Business
from callbook.calls import CallLog
from callbook.cli import main
from callbook.clock import FixedClock
from callbook.listen import ListenError
from callbook.web import CallParts, FakeProvider, WebConfig, create_app, twilio
from tests.conftest import NOW


class Provider:
    """Hands out parts made by the test."""

    def __init__(self, make: Callable[[AudioFormat], CallParts], mode: str = "test") -> None:
        self.make = make
        self.mode = mode

    async def parts(self, audio_format: AudioFormat) -> CallParts:
        return self.make(audio_format)


def fake_provider(business: Business) -> FakeProvider:
    return FakeProvider(business, pause=0, words_per_second=1000, realtime=0, model_delay=0)


def app_with(
    provider: Any, business: Business, db_path: Path, **config: Any
) -> tuple[TestClient, CallLog]:
    log = CallLog(db_path, FixedClock(NOW))
    return TestClient(create_app(provider, business, log, WebConfig(**config))), log


def browser_call(ws: WebSocketTestSession) -> tuple[list[dict[str, Any]], bytes]:
    """Play the page's part: echo every mark at once (as if played instantly) until the end."""
    events: list[dict[str, Any]] = []
    audio = b""
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            audio += message["bytes"]
            continue
        if message["type"] == "websocket.close":
            return events, audio
        event = json.loads(message["text"])
        events.append(event)
        if event["type"] == "mark":
            ws.send_json({"type": "mark", "name": event["name"]})
        if event["type"] == "ended":
            return events, audio


def of(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == kind]


# ---------------------------------------------------------------------------- the page


def test_the_demo_page_and_its_scripts_are_served(business: Business, db_path: Path) -> None:
    client, _ = app_with(fake_provider(business), business, db_path)
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "callbook serve --fake" in page.text and "DEEPGRAM_API_KEY" in page.text
    script = client.get("/static/demo.js")
    assert script.headers["content-type"].startswith("text/javascript")
    assert "/ws/browser" in script.text
    worklet = client.get("/static/capture-worklet.js").text
    assert 'registerProcessor("capture-16k"' in worklet and "16000" in worklet
    assert client.get("/static/secrets.txt").status_code == 404


def test_the_demo_token_guards_the_pages_and_the_socket(business: Business, db_path: Path) -> None:
    client, _ = app_with(fake_provider(business), business, db_path, token="s3cret")
    assert client.get("/").status_code == 403
    assert client.get("/?token=wrong").status_code == 403
    assert client.get("/?token=s3cret").status_code == 200
    assert client.get("/calls").status_code == 403
    assert client.get("/calls?token=s3cret").status_code == 200
    with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect("/ws/browser"):
        pass
    assert refused.value.code == 1008


# ---------------------------------------------------------------------------- a browser call


def test_the_fake_demo_call_books_over_the_browser_socket(
    business: Business, db_path: Path
) -> None:
    client, log = app_with(fake_provider(business), business, db_path)
    with client, client.websocket_connect("/ws/browser") as ws:
        events, audio = browser_call(ws)
    [call] = of(events, "call")
    assert call["mode"] == "fake"
    assert of(events, "agent")[0]["text"].startswith("Thanks for calling Quillbrook Cycles")
    turns = [e["text"] for e in of(events, "turn")]
    assert turns[0].startswith("Hi, I'd like to book my bike in") and len(turns) == 6
    booked = [e for e in of(events, "tool") if e["name"] == "book_appointment"]
    assert booked[0]["ok"] and booked[0]["result"]["name"] == "Ada Sprocket"
    [ended] = of(events, "ended")
    assert ended["outcome"] == "booked" and ended["by"] == "caller finished"
    assert len(audio) > 0 and len(audio) % 2 == 0  # 16-bit PCM, never half a sample
    record = log.get(call["id"])
    assert record is not None and record.channel == "browser" and record.outcome == "booked"


def test_hanging_up_from_the_page_ends_the_call(business: Business, db_path: Path) -> None:
    provider = FakeProvider(business, pause=5, realtime=0, model_delay=0)
    client, log = app_with(provider, business, db_path)
    with client, client.websocket_connect("/ws/browser") as ws:
        call = ws.receive_json()
        ws.send_json({"type": "hangup"})
        events, _ = browser_call(ws)
    assert of(events, "ended")[0]["by"] == "caller hung up"
    record = log.get(call["id"])
    assert record is not None and record.ended_at is not None


def test_browser_calls_are_capped_per_hour(business: Business, db_path: Path) -> None:
    provider = FakeProvider(business, pause=5, realtime=0, model_delay=0)
    client, _ = app_with(provider, business, db_path, calls_per_hour=1)
    with client:
        with client.websocket_connect("/ws/browser") as ws:
            ws.receive_json()
            ws.send_json({"type": "hangup"})
            browser_call(ws)
        with client.websocket_connect("/ws/browser") as ws:
            assert ws.receive_json() == {
                "type": "error",
                "message": "Too many calls this hour. Try again later.",
            }


def test_a_voice_service_that_cant_be_reached_is_reported(
    business: Business, db_path: Path
) -> None:
    def refuse(audio_format: AudioFormat) -> CallParts:
        raise ListenError("couldn't open Deepgram's stream: HTTP 401: Invalid credentials.")

    provider = Provider(refuse)
    client, _ = app_with(provider, business, db_path)
    with client, client.websocket_connect("/ws/browser") as ws:
        error = ws.receive_json()
    assert error["type"] == "error" and "HTTP 401" in error["message"]


# ---------------------------------------------------------------------------- the calls pages


def test_the_calls_pages_show_the_log(business: Business, db_path: Path) -> None:
    client, log = app_with(fake_provider(business), business, db_path)
    with client, client.websocket_connect("/ws/browser") as ws:
        events, _ = browser_call(ws)
    call_id = of(events, "call")[0]["id"]
    listing = client.get("/calls")
    assert listing.status_code == 200
    assert f'href="/calls/{call_id}"' in listing.text
    assert "browser" in listing.text and "booked" in listing.text
    one = client.get(f"/calls/{call_id}")
    assert one.status_code == 200
    assert "Half nine, please." in one.text and "book_appointment" in one.text
    assert "First sound, per turn" in one.text
    assert client.get("/calls/nope").status_code == 404


def test_the_calls_page_escapes_what_callers_say(business: Business, db_path: Path) -> None:
    client, log = app_with(fake_provider(business), business, db_path)
    call = log.start("text")
    call.caller_said("<script>alert(1)</script>")
    call.end("answered")
    page = client.get(f"/calls/{call.id}").text
    assert "<script>alert" not in page and "&lt;script&gt;" in page


def test_no_calls_yet(business: Business, db_path: Path) -> None:
    client, _ = app_with(fake_provider(business), business, db_path)
    assert "No calls yet." in client.get("/calls").text


# ---------------------------------------------------------------------------- Twilio's webhooks


PUBLIC = "https://callbook.example"


def signed(token: str, path: str, form: dict[str, str]) -> dict[str, str]:
    return {"X-Twilio-Signature": twilio.signature(token, PUBLIC + path, form.items())}


def test_the_voice_webhook_connects_the_call_to_the_media_stream(
    business: Business, db_path: Path
) -> None:
    client, _ = app_with(
        fake_provider(business), business, db_path, public_url=PUBLIC, twilio_auth_token="tw"
    )
    form = {"CallSid": "CA123", "From": "+447700900123", "To": "+441632960140"}
    reply = client.post("/twilio/voice", data=form, headers=signed("tw", "/twilio/voice", form))
    assert reply.status_code == 200 and reply.headers["content-type"].startswith("text/xml")
    twiml = reply.text
    assert twiml.startswith('<?xml version="1.0" encoding="UTF-8"?><Response><Connect>')
    assert '<Stream url="wss://callbook.example/twilio/media">' in twiml
    assert '<Parameter name="from" value="+447700900123"/>' in twiml
    key = re.search(r'name="key" value="([0-9a-f]{32})"', twiml)
    assert key is not None and key.group(1) == twilio.call_key("tw", "CA123")
    assert twiml.endswith(
        '<Redirect method="POST">https://callbook.example/twilio/after</Redirect></Response>'
    )
    assert "?" not in twiml.split("<Stream url=")[1].split(">")[0]  # no query strings


def test_a_webhook_without_twilios_signature_is_refused(business: Business, db_path: Path) -> None:
    client, _ = app_with(
        fake_provider(business), business, db_path, public_url=PUBLIC, twilio_auth_token="tw"
    )
    form = {"CallSid": "CA123", "From": "+447700900123"}
    assert client.post("/twilio/voice", data=form).status_code == 403
    forged = signed("not-the-token", "/twilio/voice", form)
    assert client.post("/twilio/voice", data=form, headers=forged).status_code == 403
    changed = signed("tw", "/twilio/voice", form)
    tampered = {**form, "From": "+447700900999"}
    assert client.post("/twilio/voice", data=tampered, headers=changed).status_code == 403


def test_after_a_call_with_no_hand_over_twilio_hangs_up(business: Business, db_path: Path) -> None:
    client, _ = app_with(fake_provider(business), business, db_path)
    reply = client.post("/twilio/after", data={"CallSid": "CA404"})
    assert reply.text == '<?xml version="1.0" encoding="UTF-8"?><Response><Hangup/></Response>'


def test_a_media_stream_for_a_call_this_server_didnt_answer_is_closed(
    business: Business, db_path: Path
) -> None:
    client, _ = app_with(fake_provider(business), business, db_path, twilio_auth_token="tw")
    with client.websocket_connect("/twilio/media") as ws:
        ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        ws.send_json(
            {
                "event": "start",
                "streamSid": "MZ1",
                "start": {"callSid": "CA1", "customParameters": {"key": "guessed"}},
            }
        )
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == 1008


def test_twilio_signatures_cover_the_url_and_every_parameter() -> None:
    base = twilio.signature("tw", PUBLIC + "/twilio/voice", [("A", "1"), ("B", "2")])
    assert base == twilio.signature("tw", PUBLIC + "/twilio/voice", [("B", "2"), ("A", "1")])
    assert base != twilio.signature("tw", PUBLIC + "/twilio/voice?x=1", [("A", "1"), ("B", "2")])
    assert base != twilio.signature("tw", PUBLIC + "/twilio/voice", [("A", "1"), ("B", "3")])
    assert twilio.signature_ok("tw", PUBLIC + "/twilio/voice", [("A", "1"), ("B", "2")], base)
    assert not twilio.signature_ok("tw", PUBLIC + "/twilio/voice", [], None)


def test_numbers_are_dialled_in_e164() -> None:
    assert twilio.e164("01632 960141") == "+441632960141"
    assert twilio.e164("07700 900123") == "+447700900123"
    with pytest.raises(ValueError):
        twilio.e164("555")
    assert twilio.websocket_url("https://a.example/", "/twilio/media") == (
        "wss://a.example/twilio/media"
    )


# ---------------------------------------------------------------------------- callbook serve


def test_serve_fake_builds_the_app_and_runs_it(
    db_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran: dict[str, Any] = {}

    def run(app: Any, **kw: Any) -> None:
        ran["app"], ran["kw"] = app, kw

    monkeypatch.setattr("uvicorn.run", run)
    assert main(["--db", str(db_path), "serve", "--fake", "--port", "8123"]) == 0
    assert ran["kw"] == {"host": "127.0.0.1", "port": 8123, "log_level": "warning"}
    assert "the scripted demo call with a fake voice on http://127.0.0.1:8123/" in (
        capsys.readouterr().out
    )
    assert TestClient(ran["app"]).get("/").status_code == 200


def test_serve_live_without_keys_says_what_is_missing(
    db_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    keys = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "DEEPGRAM_API_KEY")
    for var in keys:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("must not start"))
    assert main(["--db", str(db_path), "serve"]) == 2
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY and DEEPGRAM_API_KEY" in err and "callbook serve --fake" in err


def test_serving_beyond_this_machine_without_a_token_warns(
    db_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
    monkeypatch.delenv("CALLBOOK_DEMO_TOKEN", raising=False)
    assert main(["--db", str(db_path), "serve", "--fake", "--host", "0.0.0.0"]) == 0
    assert "no CALLBOOK_DEMO_TOKEN" in capsys.readouterr().err
