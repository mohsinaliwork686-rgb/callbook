"""Prices, with the date they were checked and where, and costs from what a call used.

A model, voice or phone rate that isn't listed has no price, and the cost is None rather than a
guess."""

from __future__ import annotations

from dataclasses import dataclass

from callbook.llm import Usage

CHECKED = "2026-12-08"


@dataclass(frozen=True)
class ModelPrice:
    """US dollars per million tokens. Above `long_prompt` prompt tokens, the long rates apply."""

    input: float
    output: float
    long_prompt: int | None = None
    long_input: float | None = None
    long_output: float | None = None
    # Cache reads and 5-minute cache writes, as multiples of the input rate.
    cache_read_ratio: float = 0.1
    cache_write_ratio: float = 1.25


CLAUDE: dict[str, ModelPrice] = {
    "claude-haiku-5-5": ModelPrice(
        input=0.10, output=0.50, long_prompt=100_000, long_input=0.50, long_output=2.50
    ),
}
CLAUDE_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"

# Deepgram pay-as-you-go. Nova-3 streaming is a promotional price (was $0.0077 a minute).
STT_PER_MINUTE: dict[str, float] = {"nova-3": 0.0048}
TTS_PER_1000_CHARACTERS: dict[str, float] = {"aura-2": 0.030, "aura": 0.015}
DEEPGRAM_SOURCE = "https://deepgram.com/pricing"

# Twilio, per minute, "current as of October 2026" on its pricing pages.
PHONE_PER_MINUTE: dict[str, float] = {
    "uk-local-inbound": 0.0100,
    "us-local-inbound": 0.0085,
    "media-streams": 0.0044,
}
TWILIO_SOURCE = "https://www.twilio.com/en-us/voice/pricing/gb"


def model_cost(model: str, usage: Usage) -> float | None:
    """The cost of one model call. Long-prompt rates depend on that call's prompt alone."""
    price = CLAUDE.get(model)
    if price is None:
        return None
    long = price.long_prompt is not None and usage.prompt_tokens > price.long_prompt
    rate_in = price.long_input if long and price.long_input is not None else price.input
    rate_out = price.long_output if long and price.long_output is not None else price.output
    total = (
        usage.input_tokens * rate_in
        + usage.cache_read_tokens * rate_in * price.cache_read_ratio
        + usage.cache_write_tokens * rate_in * price.cache_write_ratio
        + usage.output_tokens * rate_out
    )
    return total / 1_000_000


def stt_cost(seconds: float, model: str = "nova-3") -> float | None:
    rate = STT_PER_MINUTE.get(model)
    return None if rate is None else seconds / 60 * rate


def tts_cost(characters: int, voice: str = "aura-2") -> float | None:
    """Aura voices are named like 'aura-2-thalia-en'; the price is by family."""
    family = "aura-2" if voice.startswith("aura-2") else "aura" if voice.startswith("aura") else ""
    rate = TTS_PER_1000_CHARACTERS.get(family)
    return None if rate is None else characters / 1000 * rate


def phone_cost(seconds: float, kinds: tuple[str, ...]) -> float | None:
    rates = [PHONE_PER_MINUTE.get(kind) for kind in kinds]
    if any(rate is None for rate in rates):
        return None
    return sum(rate for rate in rates if rate is not None) * seconds / 60
