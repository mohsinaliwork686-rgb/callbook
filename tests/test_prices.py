from __future__ import annotations

import pytest

from callbook.llm import Usage
from callbook.prices import model_cost, phone_cost, stt_cost, tts_cost

HAIKU = "claude-haiku-5-5"


def test_plain_input_and_output() -> None:
    # 10,000 x $0.10 + 500 x $0.50, per million
    assert model_cost(HAIKU, Usage(10_000, 500)) == pytest.approx(0.00125)


def test_cache_reads_and_writes_are_priced_off_the_input_rate() -> None:
    # 200 x 0.10 + 3,000 x 0.01 + 1,000 x 0.125 + 100 x 0.50 = 225, per million
    usage = Usage(
        input_tokens=200, output_tokens=100, cache_read_tokens=3_000, cache_write_tokens=1_000
    )
    assert model_cost(HAIKU, usage) == pytest.approx(0.000225)


def test_a_prompt_over_100k_tokens_uses_the_long_rates() -> None:
    # 120,000 x $0.50 + 1,000 x $2.50, per million
    assert model_cost(HAIKU, Usage(120_000, 1_000)) == pytest.approx(0.0625)


def test_cached_tokens_count_towards_the_long_prompt_threshold() -> None:
    usage = Usage(input_tokens=1_000, output_tokens=0, cache_read_tokens=100_000)
    assert model_cost(HAIKU, usage) == pytest.approx((1_000 * 0.5 + 100_000 * 0.05) / 1e6)


def test_exactly_100k_tokens_is_still_the_short_rate() -> None:
    assert model_cost(HAIKU, Usage(100_000, 0)) == pytest.approx(0.01)


def test_an_unknown_model_has_no_cost() -> None:
    assert model_cost("scripted", Usage(1_000, 100)) is None
    assert model_cost("claude-haiku-5-5-20990101", Usage(1, 1)) is None


def test_speech_and_phone_costs() -> None:
    assert stt_cost(60) == pytest.approx(0.0048)
    assert tts_cost(600, "aura-2-thalia-en") == pytest.approx(0.018)
    assert tts_cost(1_000, "aura-asteria-en") == pytest.approx(0.015)
    assert phone_cost(60, ("uk-local-inbound", "media-streams")) == pytest.approx(0.0144)


def test_unknown_speech_or_phone_rates_have_no_cost() -> None:
    assert stt_cost(60, "whisper") is None
    assert tts_cost(100, "polly-joanna") is None
    assert phone_cost(60, ("satellite",)) is None
