"""The spend meter: a request whose worst case could pass the cap is never sent, and what was
spent is counted from usage, or at the worst case when no usage came."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from pathlib import Path

import pytest

from callbook.brain import Conversation, Say
from callbook.business import Business
from callbook.calls import CallLog
from callbook.clock import FixedClock
from callbook.llm import LLMEvent, ModelRequest, ModelTurn, ScriptedLLM, ScriptedReply, TextDelta
from callbook.prices import model_cost, tts_cost
from callbook.speak import FakeSpeaker
from callbook.spend import (
    Budget,
    BudgetStop,
    MeteredLLM,
    MeteredSpeaker,
    NoPrice,
    request_tokens,
    worst_model_cost,
)
from callbook.store import BookingStore

REQUEST = ModelRequest(
    system=[{"type": "text", "text": "x" * 3000}],
    messages=[{"role": "user", "content": "When do you close today?"}],
    tools=[],
)


def priced(*replies: ScriptedReply) -> ScriptedLLM:
    """The scripted model, named as Claude so its usage has a price."""
    return ScriptedLLM.of(replies, model="claude-haiku-5-5")


def drain(llm: MeteredLLM) -> list[LLMEvent]:
    async def go() -> list[LLMEvent]:
        return [event async for event in llm.stream(REQUEST)]

    return asyncio.run(go())


def test_the_budget_refuses_what_could_pass_the_cap_and_says_so() -> None:
    budget = Budget({"claude": 0.010})
    budget.spend("claude", 0.004)
    budget.check("claude", 0.006)  # exactly at the cap is allowed
    with pytest.raises(BudgetStop, match=r"past the \$0.01 cap \(\$0.0040 spent\)"):
        budget.check("claude", 0.0061)
    assert budget.stopped is not None and budget.spent == {"claude": 0.004}
    assert budget.summary()["spent_usd"] == {"claude": 0.004}


def test_a_model_call_is_checked_at_its_worst_case_and_charged_its_usage() -> None:
    worst = worst_model_cost("claude-haiku-5-5", request_tokens(REQUEST), 2048)
    assert request_tokens(REQUEST) > 1000  # three characters a token, erring high
    budget = Budget({"claude": 1.0})
    llm = MeteredLLM(priced(ScriptedReply("Six o'clock.")), budget, max_tokens=2048)
    turn = drain(llm)[-1]
    assert isinstance(turn, ModelTurn)
    assert budget.spent["claude"] == pytest.approx(model_cost("claude-haiku-5-5", turn.usage))
    assert budget.spent["claude"] < worst and llm.unmetered == 0


def test_a_call_that_could_pass_the_cap_is_never_sent() -> None:
    inner = priced(ScriptedReply("never"))
    worst = worst_model_cost("claude-haiku-5-5", request_tokens(REQUEST), 2048)
    llm = MeteredLLM(inner, Budget({"claude": worst * 0.99}), max_tokens=2048)
    with pytest.raises(BudgetStop):
        drain(llm)
    assert inner.requests == []


def test_a_call_cut_off_before_its_usage_is_charged_its_worst_case() -> None:
    budget = Budget({"claude": 1.0})
    llm = MeteredLLM(priced(ScriptedReply("One two three four five six")), budget, max_tokens=2048)

    async def go() -> None:
        async with aclosing(llm.stream(REQUEST)) as events:
            async for event in events:
                assert isinstance(event, TextDelta)
                break  # the caller talked over it

    asyncio.run(go())
    worst = worst_model_cost("claude-haiku-5-5", request_tokens(REQUEST), 2048)
    assert llm.unmetered == 1 and budget.spent["claude"] == pytest.approx(worst)


def test_the_cap_stops_a_conversation_without_its_failure_line(
    db_path: Path, business: Business, clock: FixedClock
) -> None:
    """A model error ends in the failure line and a hand-over, which would score as a failed
    call. The cap isn't the model's fault: it stops the run instead."""
    log = CallLog(db_path, clock)
    conversation = Conversation(
        business=business,
        store=BookingStore(db_path, business, clock),
        llm=MeteredLLM(priced(ScriptedReply("Hi.")), Budget({"claude": 0.0}), max_tokens=2048),
        recorder=log.start("text"),
        clock=clock,
    )
    said: list[str] = []

    async def go() -> None:
        async for event in conversation.turn("Hello?"):
            if isinstance(event, Say):
                said.append(event.text)

    with pytest.raises(BudgetStop):
        asyncio.run(go())
    assert said == [] and not conversation.failed and conversation.tools.handover is None


def test_speech_is_charged_by_the_character_before_it_is_sent() -> None:
    budget = Budget({"deepgram": 1.0})
    fake = FakeSpeaker()
    speaker = MeteredSpeaker(fake, budget, voice="aura-2-thalia-en")

    async def say(text: str) -> int:
        size = 0
        async for chunk in speaker.speak(text):
            size += len(chunk)
        return size

    assert asyncio.run(say("  We close at six.  ")) > 0
    assert budget.spent["deepgram"] == pytest.approx(tts_cost(len("We close at six."), "aura-2"))
    budget.caps["deepgram"] = budget.spent["deepgram"]
    with pytest.raises(BudgetStop):
        asyncio.run(say("And open at nine."))
    assert fake.spoken == ["  We close at six.  "]  # the second sentence never reached the voice


def test_a_reset_reaches_the_voice_inside() -> None:
    class Voice(FakeSpeaker):
        resets = 0

        async def reset(self) -> None:
            self.resets += 1

    voice = Voice()
    asyncio.run(MeteredSpeaker(voice, Budget({"deepgram": 1.0}), voice="aura-2-thalia-en").reset())
    assert voice.resets == 1


def test_a_model_with_no_price_cant_be_capped() -> None:
    with pytest.raises(NoPrice, match="no price for some-model"):
        worst_model_cost("some-model", 100, 100)
