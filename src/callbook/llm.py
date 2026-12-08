"""The language model behind the receptionist, as a small interface, and a scripted fake.

A model call streams `TextDelta`s as the reply is written and ends with one `ModelTurn`: the
content blocks exactly as the model returned them (text, tool calls, thinking), which the engine
appends to the history unchanged, plus the stop reason and token usage. The conversation history
uses the Anthropic SDK's message types; the fake produces the same block types, so the engine
can't tell them apart."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from anthropic.types import (
    ContentBlock,
    MessageParam,
    TextBlock,
    TextBlockParam,
    ThinkingBlock,
    ToolParam,
    ToolUseBlock,
)


class LLMError(Exception):
    """The model couldn't be reached, or answered with something unusable."""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )

    @property
    def prompt_tokens(self) -> int:
        """Everything the prompt counted as, cached or not."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ModelTurn:
    content: list[ContentBlock]
    stop_reason: str | None
    usage: Usage
    model: str


LLMEvent = TextDelta | ModelTurn


@dataclass(frozen=True)
class ModelRequest:
    system: list[TextBlockParam]
    messages: list[MessageParam]
    tools: list[ToolParam]


class LLM(Protocol):
    model: str

    def stream(self, request: ModelRequest) -> AsyncGenerator[LLMEvent, None]:
        """Text deltas as they arrive, then exactly one ModelTurn. Closing the generator early
        must stop the model."""
        ...


# ---------------------------------------------------------------------------- the scripted fake


@dataclass(frozen=True)
class ToolCall:
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ScriptedReply:
    """One model response: some text, then any tool calls. `thinking` adds a thinking block
    first, as Claude Haiku 5.5 sends, so tests can check it is passed back unchanged."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    thinking: bool = False
    stop_reason: str | None = None


@dataclass
class ScriptedLLM:
    """Plays a fixed list of replies in order, whatever it is sent, and keeps every request."""

    replies: list[ScriptedReply]
    model: str = "scripted"
    words_per_delta: int = 2
    delay: float = 0.0
    requests: list[ModelRequest] = field(default_factory=list)
    _next: int = 0

    @classmethod
    def of(cls, replies: Iterable[ScriptedReply], **kw: Any) -> ScriptedLLM:
        return cls(list(replies), **kw)

    @property
    def exhausted(self) -> bool:
        return self._next >= len(self.replies)

    async def stream(self, request: ModelRequest) -> AsyncGenerator[LLMEvent, None]:
        # A snapshot: the engine keeps appending to the same list after this call.
        self.requests.append(ModelRequest(request.system, list(request.messages), request.tools))
        if self.exhausted:
            raise LLMError("the script has no more replies")
        index = self._next
        reply = self.replies[index]
        self._next += 1

        content: list[ContentBlock] = []
        if reply.thinking:
            content.append(
                ThinkingBlock(type="thinking", thinking="", signature=f"scripted-{index}")
            )
        if reply.text:
            for piece in _pieces(reply.text, self.words_per_delta):
                if self.delay:
                    await asyncio.sleep(self.delay)
                yield TextDelta(piece)
            content.append(TextBlock(type="text", text=reply.text))
        for n, call in enumerate(reply.tool_calls):
            content.append(
                ToolUseBlock(
                    type="tool_use",
                    id=f"toolu_scripted_{index}_{n}",
                    name=call.name,
                    input=call.input,
                )
            )
        stop = reply.stop_reason or ("tool_use" if reply.tool_calls else "end_turn")
        usage = Usage(
            input_tokens=_rough_tokens(request), output_tokens=max(1, len(reply.text) // 4)
        )
        yield ModelTurn(content, stop, usage, self.model)


def _pieces(text: str, words: int) -> list[str]:
    """Split text into deltas of a few words, keeping every space, as a stream would."""
    parts = text.split(" ")
    pieces = []
    for i in range(0, len(parts), words):
        piece = " ".join(parts[i : i + words])
        pieces.append(piece if i + words >= len(parts) else piece + " ")
    return pieces


def _rough_tokens(request: ModelRequest) -> int:
    """About four characters a token: enough for the fake's call log to look like a real one."""
    size = len(json.dumps([request.system, request.tools], default=str))
    size += len(json.dumps(request.messages, default=_block_json))
    return size // 4


def _block_json(value: object) -> object:
    dump = getattr(value, "model_dump", None)
    return dump() if callable(dump) else str(value)
