"""`callbook serve`: build the app for live or fake calls and run it with uvicorn."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any, TextIO

import uvicorn

from callbook.business import load_business
from callbook.calls import CallLog
from callbook.claude import has_credentials
from callbook.clock import SystemClock
from callbook.config import Settings
from callbook.web.app import WebConfig, create_app
from callbook.web.providers import FakeProvider, LiveProvider, Provider

NO_KEYS = (
    "callbook serve talks to Claude and Deepgram and needs {missing} in the environment.\n"
    "To try the page without keys: callbook serve --fake"
)
LOCAL = {"127.0.0.1", "localhost", "::1"}


def serve(
    settings: Settings,
    *,
    host: str,
    port: int,
    fake: bool,
    out: TextIO,
    run: Callable[..., Any] | None = None,
) -> int:
    business = load_business(settings.business_path)
    log = CallLog(settings.db_path, SystemClock(business.zone))
    provider: Provider
    if fake:
        provider = FakeProvider(business)
    else:
        missing = [
            name
            for name, ok in (
                ("ANTHROPIC_API_KEY", has_credentials()),
                ("DEEPGRAM_API_KEY", bool(settings.deepgram_api_key)),
            )
            if not ok
        ]
        if missing:
            print(NO_KEYS.format(missing=" and ".join(missing)), file=sys.stderr)
            return 2
        provider = LiveProvider(settings, business)
    if host not in LOCAL and not settings.demo_token:
        print(
            f"callbook: warning: listening on {host} with no CALLBOOK_DEMO_TOKEN, so anyone who "
            "can reach it can start calls.",
            file=sys.stderr,
        )
    config = WebConfig(
        token=settings.demo_token,
        calls_per_hour=settings.calls_per_hour,
        max_call_seconds=settings.max_call_seconds,
        twilio_auth_token=settings.twilio_auth_token,
        public_url=settings.public_url,
    )
    app = create_app(provider, business, log, config)
    query = "?token=…" if settings.demo_token else ""
    what = "the scripted demo call with a fake voice" if fake else "live calls"
    out.write(f"callbook: {what} on http://{host}:{port}/{query}  (calls: /calls)\n")
    out.flush()
    (run or uvicorn.run)(app, host=host, port=port, log_level="warning")
    return 0
