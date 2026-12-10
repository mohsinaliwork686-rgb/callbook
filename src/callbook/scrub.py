"""Identifiers removed before anything from a real run is written into the repository.

A live run sees identifiers that belong to the account it ran on: Deepgram's `request_id` in
every streaming message, its `dg-request-id` and `dg-project-id` response headers (which can turn
up quoted in an error), Anthropic's request ids (`req_...`) in error bodies and its message ids
(`msg_...`) in every streamed response. None of them is needed to read or replay a run, so they
are replaced with the same words agent-trace uses, `[removed before publishing]`.

Two rules, applied to every key and string in a JSON-like value:

- a value under a key that names an identifier (`request_id`, `project_id`, ...; case and `-` or
  `_` don't matter) is replaced whole;
- inside any string, keys included, an Anthropic request or message id, or a UUID (the shape of
  Deepgram's request ids), is replaced where it stands. That also hides Deepgram's model UUIDs,
  which are public anyway and not needed.

Tool-call ids (`toolu_...`) and thinking signatures stay: they come from the model, not the
account, and a replay needs them to pair tool calls with their results."""

from __future__ import annotations

import json
import re
from typing import Any

REMOVED = "[removed before publishing]"

IDENTIFIER_KEYS = frozenset(
    {
        "request_id",
        "x_request_id",
        "dg_request_id",
        "dg_project_id",
        "transaction_key",
        "project_id",
        "account_id",
        "accountsid",
        "account_sid",
        "organization_id",
        "anthropic_organization_id",
        "workspace_id",
        "api_key",
        "authorization",
    }
)

_IDENTIFIER_TEXT = re.compile(
    r"\b(?:req|msg)_[0-9A-Za-z]{8,}\b"
    r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)


def is_identifier_key(key: str) -> bool:
    return key.lower().replace("-", "_") in IDENTIFIER_KEYS


def scrub(value: Any) -> tuple[Any, int]:
    """A copy of a JSON-like value with the identifiers replaced, and how many were."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        count = 0
        for key, item in value.items():
            name, n = _IDENTIFIER_TEXT.subn(REMOVED, key) if isinstance(key, str) else (key, 0)
            count += n
            while name in out:  # two keys that were both identifiers
                name += "+"
            if isinstance(key, str) and is_identifier_key(key) and item not in (None, "", REMOVED):
                out[name] = REMOVED
                count += 1
            else:
                out[name], n = scrub(item)
                count += n
        return out, count
    if isinstance(value, list | tuple):
        items = [scrub(item) for item in value]
        return [item for item, _ in items], sum(n for _, n in items)
    if isinstance(value, str):
        text, n = _IDENTIFIER_TEXT.subn(REMOVED, value)
        return text, n
    return value, 0


def scrubbed(value: Any) -> Any:
    return scrub(value)[0]


def scrub_sse(body: str) -> tuple[str, int]:
    """A server-sent event stream with each event's JSON data scrubbed and written back the way
    the API writes it, one `data:` line per event. Lines that aren't JSON are scrubbed as text."""
    lines = []
    count = 0
    for line in body.split("\n"):
        if line.startswith("data:"):
            raw = line[len("data:") :].strip()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                text, n = scrub(line)
                lines.append(text)
                count += n
                continue
            clean, n = scrub(data)
            lines.append("data: " + json.dumps(clean, ensure_ascii=False))
            count += n
        else:
            text, n = scrub(line)
            lines.append(text)
            count += n
    return "\n".join(lines), count
