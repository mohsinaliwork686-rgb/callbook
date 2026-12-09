"""Twilio's side of the phone line: the TwiML that connects a call to the media stream, the
check that a webhook really came from Twilio, and the key that ties a media stream to the call
the webhook answered.

The call is answered with `<Connect><Stream>` followed by a `<Redirect>`. Twilio runs what comes
after `<Connect>` only once this server closes the stream's WebSocket (docs, "TwiML <Stream>",
checked 9 December 2026), so when the session ends, the redirect asks this server what next: a
`<Dial>` to the workshop desk after a hand-over, or `<Hangup/>`. No Twilio REST call is needed.

Webhook signatures follow Twilio's published scheme ("Webhooks security"): HMAC-SHA1 with the
account's auth token over the full URL followed by each POST parameter's name and value, sorted
by name, then base64. Twilio's docs don't say the media stream's WebSocket request is signed, so
the stream instead carries a per-call key as a `<Parameter>`: an HMAC of the CallSid that only
this server can make, checked when the stream's `start` message arrives."""

from __future__ import annotations

import base64
import hashlib
import hmac
from collections.abc import Iterable, Mapping
from xml.sax.saxutils import escape, quoteattr

from callbook.store import normalize_phone

TWIML_HEAD = '<?xml version="1.0" encoding="UTF-8"?>'


def signature(auth_token: str, url: str, params: Iterable[tuple[str, str]]) -> str:
    data = url + "".join(name + value for name, value in sorted(params))
    digest = hmac.new(auth_token.encode(), data.encode(), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("ascii")


def signature_ok(
    auth_token: str, url: str, params: Iterable[tuple[str, str]], given: str | None
) -> bool:
    return given is not None and hmac.compare_digest(signature(auth_token, url, params), given)


def call_key(secret: str, call_sid: str) -> str:
    return hmac.new(secret.encode(), call_sid.encode(), hashlib.sha256).hexdigest()[:32]


def stream_twiml(stream_url: str, after_url: str, parameters: Mapping[str, str]) -> str:
    """Connect the call to the media stream; when the stream ends, ask `after_url` what next.
    Stream URLs can't carry a query string, so details go in `<Parameter>`s."""
    params = "".join(
        f"<Parameter name={quoteattr(name)} value={quoteattr(value)}/>"
        for name, value in parameters.items()
    )
    return (
        f"{TWIML_HEAD}<Response><Connect><Stream url={quoteattr(stream_url)}>{params}</Stream>"
        f'</Connect><Redirect method="POST">{escape(after_url)}</Redirect></Response>'
    )


def dial_twiml(number: str) -> str:
    return f"{TWIML_HEAD}<Response><Dial>{escape(number)}</Dial></Response>"


def hangup_twiml() -> str:
    return f"{TWIML_HEAD}<Response><Hangup/></Response>"


def e164(uk_number: str) -> str:
    """A UK number as Twilio dials it: 01632 960141 is +441632960141."""
    digits = normalize_phone(uk_number)
    if digits is None:
        raise ValueError(f"not a UK phone number: {uk_number!r}")
    return "+44" + digits[1:]


def websocket_url(base: str, path: str) -> str:
    """The stream's address: the public https address, as wss."""
    if base.startswith("https://"):
        base = "wss://" + base.removeprefix("https://")
    elif base.startswith("http://"):
        base = "ws://" + base.removeprefix("http://")
    return base.rstrip("/") + path
