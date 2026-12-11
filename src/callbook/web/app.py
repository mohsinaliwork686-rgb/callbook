"""The FastAPI app: the demo page and its WebSocket, Twilio's webhooks and media stream, and the
calls pages.

Browser calls arrive on `/ws/browser`: binary frames of 16 kHz PCM from the page's microphone, JSON
for marks and hanging up. Phone calls arrive as Twilio's `POST /twilio/voice`, answered with TwiML
that opens `/twilio/media`. Either way, one `CallSession` runs the call while a second task feeds
it what the caller's side sends.

A demo token, when set, guards the page, the calls pages and the browser WebSocket; browser calls
are capped per hour and every call has a time limit, since each live call spends credit (plan,
section 10)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import secrets
import time as timer
from collections import OrderedDict, deque
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from importlib import resources
from typing import Any
from urllib.parse import parse_qsl

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse, Response
from starlette.websockets import WebSocketDisconnect

from callbook.audio import AudioFormat
from callbook.brain import Conversation
from callbook.business import Business
from callbook.calls import CallLog
from callbook.listen import ListenError
from callbook.session import MAX_CALL_SECONDS, SILENCE_SECONDS, CallResult, CallSession, Transport
from callbook.speak import SpeakError
from callbook.tools import HandOver
from callbook.web import pages, twilio
from callbook.web.providers import Provider
from callbook.web.transports import BrowserTransport, TwilioTransport

STATIC = {
    "demo.js": "text/javascript",
    "capture-worklet.js": "text/javascript",
}

Pump = Callable[[CallSession], Coroutine[Any, Any, None]]


@dataclass(frozen=True)
class WebConfig:
    token: str | None = None
    calls_per_hour: int = 20
    max_call_seconds: float = MAX_CALL_SECONDS
    silence_seconds: float = SILENCE_SECONDS
    twilio_auth_token: str | None = None
    public_url: str | None = None  # https, as Twilio reaches the server


class HourlyLimit:
    def __init__(self, per_hour: int, clock: Callable[[], float] = timer.monotonic) -> None:
        self.per_hour = per_hour
        self.clock = clock
        self.started: deque[float] = deque()

    def allow(self) -> bool:
        now = self.clock()
        while self.started and self.started[0] <= now - 3600:
            self.started.popleft()
        if len(self.started) >= self.per_hour:
            return False
        self.started.append(now)
        return True


def create_app(
    provider: Provider, business: Business, log: CallLog, config: WebConfig | None = None
) -> FastAPI:
    config = config or WebConfig()
    app = FastAPI(title="callbook", docs_url=None, redoc_url=None, openapi_url=None)
    limit = HourlyLimit(config.calls_per_hour)
    # Ties a media stream to the call Twilio's webhook answered; random per process unless an
    # auth token or demo token gives it something stable.
    stream_secret = config.twilio_auth_token or config.token or secrets.token_hex(16)
    handovers: OrderedDict[str, HandOver] = OrderedDict()

    def token_ok(given: str | None) -> bool:
        return config.token is None or (
            given is not None and hmac.compare_digest(given, config.token)
        )

    def guard(request: Request) -> str | None:
        given = request.query_params.get("token")
        if not token_ok(given):
            raise HTTPException(403, "This page needs ?token=... (CALLBOOK_DEMO_TOKEN).")
        return given

    # ------------------------------------------------------------------ pages

    @app.get("/", response_class=HTMLResponse)
    async def demo(request: Request) -> HTMLResponse:
        guard(request)
        return HTMLResponse(_static("demo.html"))

    @app.get("/static/{name}")
    async def static(name: str) -> Response:
        if name not in STATIC:
            raise HTTPException(404)
        return Response(_static(name), media_type=STATIC[name])

    @app.get("/calls", response_class=HTMLResponse)
    async def calls(request: Request, limit: int = 50) -> HTMLResponse:
        token = guard(request)
        return HTMLResponse(pages.calls_page(log.recent(min(max(limit, 1), 500)), token))

    @app.get("/calls/{call_id}", response_class=HTMLResponse)
    async def call(request: Request, call_id: str) -> HTMLResponse:
        token = guard(request)
        record = log.get(call_id)
        if record is None:
            raise HTTPException(404, f"No call {call_id!r}.")
        return HTMLResponse(pages.call_page(record, token))

    # ------------------------------------------------------------------ running a call

    async def run_call(
        audio_format: AudioFormat,
        transport: Transport,
        channel: str,
        caller: str | None,
        pump: Pump,
    ) -> CallResult | None:
        try:
            parts = await provider.parts(audio_format)
        except (ListenError, SpeakError) as exc:
            await transport.send_event({"type": "error", "message": str(exc)})
            return None
        try:
            recorder = log.start(channel, caller=caller)
            conversation = Conversation(
                business=business,
                store=parts.store,
                llm=parts.llm,
                recorder=recorder,
                clock=parts.clock,
                confirm_spelling=parts.confirm_spelling,
            )
            session = CallSession(
                conversation,
                parts.listener,
                parts.speaker,
                transport,
                silence_seconds=config.silence_seconds,
                max_seconds=config.max_call_seconds,
                stt_model=parts.stt_model,
                tts_voice=parts.tts_voice,
            )
            await transport.send_event({"type": "call", "id": recorder.id, "mode": provider.mode})
            running = asyncio.create_task(session.run())
            feeding = asyncio.create_task(pump(session))
            try:
                result = await running
            finally:
                feeding.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await feeding
            ended = {"id": result.call_id, "outcome": result.outcome, "by": result.ended_by}
            await transport.send_event({"type": "ended", **ended})
            return result
        finally:
            parts.cleanup()

    # ------------------------------------------------------------------ the browser

    @app.websocket("/ws/browser")
    async def browser(websocket: WebSocket) -> None:
        if not token_ok(websocket.query_params.get("token")):
            await websocket.close(code=1008, reason="needs ?token=")
            return
        await websocket.accept()
        transport = BrowserTransport(websocket)
        if not limit.allow():
            await transport.send_event(
                {"type": "error", "message": "Too many calls this hour. Try again later."}
            )
            await websocket.close()
            return

        async def pump(session: CallSession) -> None:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    session.hang_up()
                    return
                if message.get("bytes"):
                    await session.audio(message["bytes"])
                elif message.get("text"):
                    event = _json(message["text"])
                    if event.get("type") == "mark":
                        await session.mark(str(event.get("name", "")))
                    elif event.get("type") == "hangup":
                        session.hang_up()
                        return

        await run_call(transport.format, transport, "browser", None, pump)
        with contextlib.suppress(*_GONE):
            await websocket.close()

    # ------------------------------------------------------------------ Twilio

    def public_base(request: Request) -> str:
        return config.public_url or f"https://{request.headers.get('host', 'localhost')}"

    async def twilio_form(request: Request) -> dict[str, str]:
        body = (await request.body()).decode("utf-8", "replace")
        params = parse_qsl(body, keep_blank_values=True)
        if config.twilio_auth_token is not None:
            url = public_base(request) + request.url.path
            if request.url.query:
                url += "?" + request.url.query
            given = request.headers.get("x-twilio-signature")
            if not twilio.signature_ok(config.twilio_auth_token, url, params, given):
                raise HTTPException(403, "Bad Twilio signature.")
        return dict(params)

    @app.post("/twilio/voice")
    async def voice(request: Request) -> Response:
        form = await twilio_form(request)
        base = public_base(request)
        twiml = twilio.stream_twiml(
            twilio.websocket_url(base, "/twilio/media"),
            base + "/twilio/after",
            {
                "from": form.get("From", ""),
                "key": twilio.call_key(stream_secret, form.get("CallSid", "")),
            },
        )
        return Response(twiml, media_type="text/xml")

    @app.post("/twilio/after")
    async def after(request: Request) -> Response:
        form = await twilio_form(request)
        handover = handovers.pop(form.get("CallSid", ""), None)
        if handover is None:
            return Response(twilio.hangup_twiml(), media_type="text/xml")
        return Response(twilio.dial_twiml(twilio.e164(handover.phone)), media_type="text/xml")

    @app.websocket("/twilio/media")
    async def media(websocket: WebSocket) -> None:
        await websocket.accept()
        start: dict[str, Any] | None = None
        try:
            while start is None:
                message = _json(await websocket.receive_text())
                if message.get("event") == "start":
                    start = message
                elif message.get("event") == "stop":
                    await websocket.close()
                    return
        except WebSocketDisconnect:
            return
        details = start.get("start") or {}
        call_sid = str(details.get("callSid", ""))
        params = details.get("customParameters") or {}
        if not hmac.compare_digest(
            str(params.get("key", "")), twilio.call_key(stream_secret, call_sid)
        ):
            await websocket.close(code=1008, reason="unknown call")
            return
        transport = TwilioTransport(websocket, str(start.get("streamSid", "")))

        async def pump(session: CallSession) -> None:
            while True:
                try:
                    message = _json(await websocket.receive_text())
                except WebSocketDisconnect:
                    session.hang_up()
                    return
                kind = message.get("event")
                if kind == "media":
                    media = message.get("media") or {}
                    if media.get("track", "inbound") == "inbound":
                        await session.audio(base64.b64decode(media.get("payload", "")))
                elif kind == "mark":
                    await session.mark(str((message.get("mark") or {}).get("name", "")))
                elif kind == "dtmf":
                    digit = str((message.get("dtmf") or {}).get("digit", ""))
                    session.recorder.stage("dtmf", digit=digit)
                elif kind == "stop":
                    session.hang_up()
                    return

        caller = str(params.get("from") or "") or None
        result = await run_call(transport.format, transport, "phone", caller, pump)
        if result is not None and result.handover is not None:
            handovers[call_sid] = result.handover
            while len(handovers) > 200:
                handovers.popitem(last=False)
        with contextlib.suppress(*_GONE):
            await websocket.close()  # Twilio now follows the <Redirect>

    return app


_GONE = (WebSocketDisconnect, RuntimeError, OSError)


def _static(name: str) -> str:
    return resources.files("callbook.web").joinpath("static", name).read_text("utf-8")


def _json(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
