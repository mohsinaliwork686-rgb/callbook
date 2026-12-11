"""What a paid run may spend, and stopping it before it spends more.

Every command that calls a paid service prints an estimate first and sends nothing without
`--yes`. Then a `Budget` holds a hard cap per provider, in US dollars, and every paid request is
checked against it before it goes out, counted at its worst case: a model call as if it used its
whole `max_tokens`, a sentence of speech at its exact character price, a frame of audio at its
exact length. A request that could take the spend past the cap is not sent; `BudgetStop` ends the
run instead, and the results written so far say where it stopped.

`BudgetStop` is not an `LLMError`, on purpose: the conversation turns a model error into its
failure line and a hand-over, which would score as a failed call. A cap is not the model's fault,
so it stops the run instead of failing a call."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from callbook.llm import LLM, LLMEvent, ModelRequest, ModelTurn, Usage
from callbook.prices import model_cost, stt_cost, tts_cost
from callbook.speak import Speaker

# For estimates and worst cases only. Claude's newer tokenizer gives more tokens than four
# characters a token, so three characters a token errs high (as paperwork and agent-trace do).
CHARS_PER_TOKEN = 3.0


class BudgetStop(Exception):
    """The next paid request could take the spend past its cap."""


class NoPrice(ValueError):
    """A model or voice with no price in prices.py, so its spend can't be capped."""


@dataclass
class Budget:
    """Caps per provider ("claude", "deepgram") and what has been spent against each."""

    caps: dict[str, float]
    spent: dict[str, float] = field(default_factory=dict)
    stopped: str | None = None

    def check(self, provider: str, worst: float) -> None:
        """Refuse a request whose worst case could take the provider past its cap."""
        cap = self.caps[provider]
        spent = self.spent.get(provider, 0.0)
        if spent + worst > cap + 1e-12:
            self.stopped = (
                f"stopped before a {provider} request that could have taken the spend past the "
                f"${cap:.2f} cap (${spent:.4f} spent)"
            )
            raise BudgetStop(self.stopped)

    def charge(self, provider: str, cost: float) -> None:
        self.spent[provider] = self.spent.get(provider, 0.0) + cost

    def spend(self, provider: str, cost: float) -> None:
        """Check and charge a request whose cost is known before it is sent."""
        self.check(provider, cost)
        self.charge(provider, cost)

    def summary(self) -> dict[str, Any]:
        return {
            "caps_usd": dict(self.caps),
            "spent_usd": {k: round(v, 6) for k, v in sorted(self.spent.items())},
            "stopped": self.stopped,
        }


def request_tokens(request: ModelRequest) -> int:
    """About how many tokens a request's prompt is, erring high."""
    size = len(json.dumps([request.system, request.tools], default=str))
    size += len(json.dumps(request.messages, default=_block_json))
    return round(size / CHARS_PER_TOKEN)


def worst_model_cost(model: str, prompt_tokens: int, max_tokens: int) -> float:
    cost = model_cost(model, Usage(input_tokens=prompt_tokens, output_tokens=max_tokens))
    if cost is None:
        raise NoPrice(f"no price for {model}: add it to prices.py from the pricing page first")
    return cost


def speech_cost(characters: int, voice: str) -> float:
    cost = tts_cost(characters, voice)
    if cost is None:
        raise NoPrice(f"no price for the voice {voice}: add it to prices.py first")
    return cost


def listening_cost(seconds: float, model: str) -> float:
    cost = stt_cost(seconds, model)
    if cost is None:
        raise NoPrice(f"no price for speech-to-text with {model}: add it to prices.py first")
    return cost


class MeteredLLM:
    """A model whose every call is checked against the budget first, at its worst case, and
    charged what its usage says it cost. A call that ends with no usage (the caller talked over
    it, or it failed) is charged its worst case, so the meter never counts low."""

    def __init__(self, inner: LLM, budget: Budget, *, max_tokens: int) -> None:
        self.inner = inner
        self.budget = budget
        self.max_tokens = max_tokens
        self.model = inner.model
        self.calls = 0
        self.unmetered = 0  # calls with no usage: cut off by the caller, or failed

    async def stream(self, request: ModelRequest) -> AsyncGenerator[LLMEvent, None]:
        worst = worst_model_cost(self.model, request_tokens(request), self.max_tokens)
        self.budget.check("claude", worst)
        self.calls += 1
        charged = False
        try:
            async with aclosing(self.inner.stream(request)) as events:
                async for event in events:
                    if isinstance(event, ModelTurn):
                        cost = model_cost(event.model, event.usage)
                        self.budget.charge("claude", worst if cost is None else cost)
                        charged = True
                    yield event
        finally:
            if not charged:
                self.unmetered += 1
                self.budget.charge("claude", worst)


class MeteredSpeaker:
    """A voice whose every sentence is checked and charged at its character price before it is
    sent (Aura bills the characters it is given, whether or not the audio is played)."""

    def __init__(self, inner: Speaker, budget: Budget, *, voice: str) -> None:
        self.inner = inner
        self.budget = budget
        self.voice = voice

    async def speak(self, text: str) -> AsyncGenerator[bytes, None]:
        characters = len(text.strip())
        if characters:
            self.budget.spend("deepgram", speech_cost(characters, self.voice))
        async with aclosing(self.inner.speak(text)) as audio:
            async for chunk in audio:
                yield chunk

    async def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close is not None:
            await close()

    async def reset(self) -> None:
        reset = getattr(self.inner, "reset", None)
        if reset is not None:
            await reset()


def _block_json(value: object) -> object:
    dump = getattr(value, "model_dump", None)
    return dump() if callable(dump) else str(value)
