"""The web side: the browser microphone demo and its WebSocket, Twilio's voice webhook and media
stream, and a page listing the call log. `create_app` builds it; `callbook serve` runs it."""

from callbook.web.app import WebConfig, create_app
from callbook.web.providers import CallParts, FakeProvider, LiveProvider, Provider

__all__ = ["CallParts", "FakeProvider", "LiveProvider", "Provider", "WebConfig", "create_app"]
