"""The model playing the caller: when it is asked, what it is told, how its answer is read, and
a text run where it answers a question the next line doesn't."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from callbook.business import Business
from callbook.caller_brain import (
    CALLER_INSTRUCTIONS,
    CallerFacts,
    FollowUps,
    ModelCaller,
    NextLine,
    Said,
    caller_prompt,
    needs_answer,
    read_answer,
)
from callbook.calls import CallLog
from callbook.claude import ClaudeLLM
from callbook.clock import FixedClock
from callbook.llm import LLMError, ModelRequest, ScriptedLLM, ScriptedReply, ToolCall
from callbook.results import transcript
from callbook.scripts import parse_script, run_script
from callbook.spend import Budget, MeteredLLM
from tests.claude_stream import Recorded, Streamed
from tests.conftest import NOW

FACTS = CallerFacts(
    wants="a basic service on Thursday at ten",
    name="Zoe Pedal",
    spelling="P-E-D-A-L",
    phone="01632 960210",
    prefers="a message",
)
SAID: Said = [
    ("receptionist", "Thanks for calling. How can I help?"),
    ("caller", "A basic service on Thursday at ten, please. Zoe Pedal, 01632 960210."),
    ("receptionist", "How do you spell your surname?"),
]


class Answers:
    """A caller's model that gives these answers in turn, then the fixed lines."""

    def __init__(self, *answers: str | None) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[Said, str | None]] = []

    async def answer(self, facts: CallerFacts, said: Said, next_line: str | None) -> str | None:
        self.asked.append((list(said), next_line))
        return self.answers.pop(0) if self.answers else None


def test_only_a_reply_that_asks_something_needs_an_answer() -> None:
    assert needs_answer("Which would you like?")
    assert needs_answer("Could you spell your surname for me.")
    assert needs_answer("Please give me your number.")
    assert not needs_answer("You're booked in. Bye!")


def test_next_means_the_fixed_line_and_anything_else_is_the_callers_words() -> None:
    assert read_answer("NEXT") is None and read_answer(" next. ") is None
    assert read_answer('Caller: "P-E-D-A-L."') == "P-E-D-A-L."
    assert read_answer("No, it's Pedal,\n P-E-D-A-L.") == "No, it's Pedal, P-E-D-A-L."
    assert read_answer("") is None


def test_the_model_is_given_the_facts_the_call_and_the_next_line() -> None:
    prompt = caller_prompt(FACTS, SAID, "Yes please.")
    assert "Name: Zoe Pedal, the surname spelled P-E-D-A-L" in prompt
    assert "Prefers: a message" in prompt
    assert "Receptionist: How do you spell your surname?" in prompt
    assert prompt.endswith("<next_scripted_line>Yes please.</next_scripted_line>")
    assert "(none: the script has ended)" in caller_prompt(FACTS, SAID, None)


def test_it_is_asked_only_after_a_question_and_adds_at_most_the_limit() -> None:
    async def go() -> tuple[FollowUps, list[str | None]]:
        follow = FollowUps(Answers("P-E-D-A-L.", "Yes.", "Yes."), FACTS, limit=2)
        got = [
            await follow.answer(SAID, "You're booked in.", "Bye."),  # not a question
            await follow.answer(SAID, "How do you spell it?", "Yes please."),
            await follow.answer(SAID, "Is that right?", "Yes please."),
            await follow.answer(SAID, "Anything else?", None),  # over the limit
        ]
        return follow, got

    follow, got = asyncio.run(go())
    assert got == [None, "P-E-D-A-L.", "Yes.", None]
    assert follow.asked == 2 and follow.added == 2
    nobody = FollowUps(NextLine(), None)
    assert asyncio.run(nobody.answer(SAID, "Hello?", None)) is None and nobody.asked == 0


def test_the_model_caller_is_a_plain_request_and_its_cost_is_metered() -> None:
    recorded = Recorded([Streamed([("text", "P-E-D-A-L.")]), Streamed([("text", "NEXT")])])
    budget = Budget({"claude": 0.10})
    caller = ModelCaller(MeteredLLM(ClaudeLLM(recorded.client()), budget, max_tokens=2048))

    async def go() -> list[str | None]:
        return [
            await caller.answer(FACTS, SAID, "Yes please."),
            await caller.answer(FACTS, SAID, "Yes please."),
        ]

    assert asyncio.run(go()) == ["P-E-D-A-L.", None]
    body = recorded.bodies[0]
    assert "tools" not in body and body["output_config"] == {"effort": "low"}
    assert body["system"][0]["text"] == CALLER_INSTRUCTIONS
    assert "<caller_facts>" in body["messages"][0]["content"]
    assert caller.asked == 2 and caller.cost > 0
    assert budget.spent["claude"] == pytest.approx(caller.cost)


def test_a_failed_model_call_falls_back_to_the_fixed_line() -> None:
    class Broken:
        model = "claude-haiku-5-5"

        async def stream(self, request: ModelRequest) -> Any:
            raise LLMError("529 OverloadedError: busy")
            yield  # pragma: no cover

    caller = ModelCaller(Broken())
    assert asyncio.run(caller.answer(FACTS, SAID, "Yes please.")) is None
    assert caller.failures == ["529 OverloadedError: busy"]


SPELL = {
    "id": "spell-it",
    "now": "2026-12-08T10:10:00",
    "caller": {
        "name": "Zoe Pedal",
        "spelling": "P-E-D-A-L",
        "phone": "01632 960210",
        "wants": "a basic service on Thursday at ten",
    },
    "turns": [
        {"caller": "A basic service on Thursday at ten, please. Zoe Pedal, 01632 960210."},
        {"caller": "Yes please."},
    ],
    "expect": {
        "bookings": [
            {
                "service": "basic-service",
                "date": "2026-12-10",
                "time": "10:00",
                "name": "Zoe Pedal",
                "phone": "01632 960210",
            }
        ],
        "outcome": "booked",
    },
}
BOOK = ToolCall(
    "book_appointment",
    {
        "service": "basic-service",
        "date": "2026-12-10",
        "time": "10:00",
        "name": "Zoe Pedal",
        "phone": "01632 960210",
        "surname_spelled": "P-E-D-A-L",
    },
)


def test_a_question_the_next_line_doesnt_answer_gets_the_callers_model_first(
    business: Business, tmp_path: Path
) -> None:
    script = parse_script(SPELL, business, source="spell")
    llm = ScriptedLLM.of(
        [
            ScriptedReply("Sure. How do you spell your surname?"),
            ScriptedReply("Thanks. Thursday at ten for Zoe Pedal, P-E-D-A-L. Shall I book it?"),
            ScriptedReply(tool_calls=(BOOK,)),
            ScriptedReply("Booked."),
        ]
    )
    brain = Answers("P-E-D-A-L.")  # then the fixed line, "Yes please."
    log = CallLog(tmp_path / "log.db", FixedClock(NOW))
    run = asyncio.run(
        run_script(
            script,
            llm=llm,
            business=business,
            store_path=tmp_path / "diary.db",
            log=log,
            brain=brain,
        )
    )
    assert run.passed, run.problems
    assert [(line.text, line.generated) for line in run.lines] == [
        ("A basic service on Thursday at ten, please. Zoe Pedal, 01632 960210.", False),
        ("P-E-D-A-L.", True),
        ("Yes please.", False),
    ]
    assert run.asked == 2  # after the question, and after the read-back
    said, following = brain.asked[0]
    assert said[-1] == ("receptionist", "Sure. How do you spell your surname?")
    assert following == "Yes please."
    assert llm.requests[1].messages[-1] == {"role": "user", "content": "P-E-D-A-L."}
    record = log.get(run.call_id)
    assert record is not None
    lines = transcript(record, generated=[line.generated for line in run.lines])
    assert [line for line in lines if line.startswith("caller")] == [
        "caller: A basic service on Thursday at ten, please. Zoe Pedal, 01632 960210.",
        "caller (generated): P-E-D-A-L.",
        "caller: Yes please.",
    ]
