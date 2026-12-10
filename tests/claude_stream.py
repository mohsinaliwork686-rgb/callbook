"""Streamed Messages API responses for tests, played to the real Anthropic SDK through a mock
HTTP transport, so the request the adapter builds and its reading of the stream are checked with
no network.

The responses are written by hand in the documented server-sent event shape (message_start, a
content block's start, deltas and stop, message_delta with the stop reason and usage,
message_stop), or are bodies recorded from the real API (recording.py), served as they came."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import anthropic
import httpx2


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@dataclass
class Streamed:
    """One response: a list of blocks, the stop reason, and usage."""

    blocks: list[tuple[str, Any]]
    stop_reason: str = "end_turn"
    input_tokens: int = 412
    output_tokens: int = 37
    cache_read: int = 0
    cache_write: int = 0
    model: str = "claude-haiku-5-5"

    def body(self, message_id: str) -> str:
        out = [
            sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": self.input_tokens,
                            "cache_creation_input_tokens": self.cache_write,
                            "cache_read_input_tokens": self.cache_read,
                            "output_tokens": 1,
                        },
                    },
                },
            )
        ]
        for index, (kind, value) in enumerate(self.blocks):
            out += _block(index, kind, value)
        out.append(
            sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": self.output_tokens},
                },
            )
        )
        out.append(sse("message_stop", {"type": "message_stop"}))
        return "".join(out)


def _block(index: int, kind: str, value: Any) -> list[str]:
    def delta(d: dict[str, Any]) -> str:
        return sse(
            "content_block_delta", {"type": "content_block_delta", "index": index, "delta": d}
        )

    stop = sse("content_block_stop", {"type": "content_block_stop", "index": index})
    start: dict[str, Any]
    if kind == "thinking":
        start = {"type": "thinking", "thinking": "", "signature": ""}
        deltas = [delta({"type": "signature_delta", "signature": value})]
    elif kind == "text":
        start = {"type": "text", "text": ""}
        words = value.split(" ")
        pieces = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
        deltas = [delta({"type": "text_delta", "text": p}) for p in pieces]
    elif kind == "tool_use":
        tool_id, name, arguments = value
        start = {"type": "tool_use", "id": tool_id, "name": name, "input": {}}
        text = json.dumps(arguments)
        half = len(text) // 2
        deltas = [
            delta({"type": "input_json_delta", "partial_json": text[:half]}),
            delta({"type": "input_json_delta", "partial_json": text[half:]}),
        ]
    else:
        raise ValueError(kind)
    first = sse(
        "content_block_start",
        {"type": "content_block_start", "index": index, "content_block": start},
    )
    return [first, *deltas, stop]


def _short_id(n: int) -> str:
    return f"msg_{n:02d}"


@dataclass
class Recorded:
    """Plays responses in order and keeps every request body the SDK sent. A response is a
    hand-written `Streamed`, a recorded body (a string of server-sent events), or an error as
    (status, body)."""

    responses: list[Streamed | str | tuple[int, dict[str, Any]]]
    bodies: list[dict[str, Any]] = field(default_factory=list)
    message_id: Callable[[int], str] = _short_id
    request_id: str = "req_test"  # the response header the SDK quotes in its errors

    def handler(self) -> Callable[[httpx2.Request], httpx2.Response]:
        def handle(request: httpx2.Request) -> httpx2.Response:
            self.bodies.append(json.loads(request.content))
            reply = self.responses[len(self.bodies) - 1]
            if isinstance(reply, tuple):
                status, payload = reply
                return httpx2.Response(
                    status, json=payload, headers={"request-id": self.request_id}
                )
            number = len(self.bodies)
            body = reply if isinstance(reply, str) else reply.body(self.message_id(number))
            return httpx2.Response(
                200,
                content=body.encode(),
                headers={"content-type": "text/event-stream", "request-id": self.request_id},
            )

        return handle

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handler())

    def client(self) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(
            api_key="test-no-key",
            max_retries=0,
            http_client=anthropic.DefaultAsyncHttpxClient(transport=self.transport()),
        )
