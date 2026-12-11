"""The Claude adapter: one streaming Messages API request per model turn, through the official
Anthropic SDK.

Settings (plan, section 5f): Claude Haiku 5.5, effort `low`, thinking left adaptive unless set to
`disabled`, no sampling parameters (Haiku 5.5 rejects them), `max_tokens` 2,048. The notes block
carries its own cache breakpoint and the request asks for automatic caching of the conversation,
so each call in a call reads the previous one's prefix from the cache."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import anthropic

from callbook.llm import LLMError, LLMEvent, ModelRequest, ModelTurn, TextDelta, Usage

DEFAULT_MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2048
EFFORTS = ("low", "medium", "high")
THINKING = ("adaptive", "disabled")


class ClaudeLLM:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        *,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        thinking: str = "adaptive",
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}")
        if thinking not in THINKING:
            raise ValueError(f"thinking must be one of {THINKING}")
        self.client = client
        self.model = model
        self.effort = effort
        self.thinking = thinking
        self.max_tokens = max_tokens

    def request_args(self, request: ModelRequest) -> dict[str, Any]:
        args: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": request.system,
            "messages": request.messages,
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if request.tools:  # a request with no tools leaves the field out
            args["tools"] = request.tools
        if self.thinking == "disabled":
            args["thinking"] = {"type": "disabled"}
        return args

    async def stream(self, request: ModelRequest) -> AsyncGenerator[LLMEvent, None]:
        try:
            # Leaving this block early (the caller interrupted) closes the HTTP stream, which
            # stops the model writing.
            async with self.client.messages.stream(**self.request_args(request)) as stream:
                async for event in stream:
                    if event.type == "text":
                        yield TextDelta(event.text)
                message = await stream.get_final_message()
        except anthropic.APIStatusError as exc:
            raise LLMError(f"{exc.status_code} {type(exc).__name__}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:  # includes timeouts
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        usage = message.usage
        yield ModelTurn(
            content=list(message.content),
            stop_reason=message.stop_reason,
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_input_tokens or 0,
                cache_write_tokens=usage.cache_creation_input_tokens or 0,
            ),
            model=message.model,
        )


def claude_client(**kw: Any) -> anthropic.AsyncAnthropic:
    """A client for a live call: one retry, and short enough timeouts that a stuck request ends
    in the failure line and a hand-over rather than a long silence."""
    kw.setdefault("max_retries", 1)
    kw.setdefault("timeout", anthropic.Timeout(30.0, connect=5.0))
    return anthropic.AsyncAnthropic(**kw)


def has_credentials() -> bool:
    """Whether the SDK can find credentials: a key or token in the environment, or a profile
    from `ant auth login`."""
    if any(os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")):
        return True
    if os.environ.get("ANTHROPIC_PROFILE"):
        return True
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "anthropic"
    return config.is_dir()
