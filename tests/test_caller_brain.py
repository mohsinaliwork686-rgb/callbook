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
    CALLER_MAX_TOKENS,
    CallerFacts,
    FollowUps,
    ModelCaller,
    NextLine,
    NoAnswer,
    Said,
    caller_prompt,
    hangs_up,
    needs_answer,
    read_answer,
)
from callbook.calls import CallLog
from callbook.claude import ClaudeLLM
from callbook.clock import FixedClock
from callbook.evals import caller_llm, caller_model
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
    # Said with no question mark on the voice run of 12 December, and answered with the fixed
    # line, which was the time again.
    assert needs_answer("Thanks, Tom. Please go on spelling your surname, starting from C A.")
    assert not needs_answer("You're booked in. Bye!")


def test_only_the_say_tag_is_read_next_for_the_fixed_line() -> None:
    assert read_answer("<say>NEXT</say>") is None and read_answer("<say> next. </say>") is None
    assert read_answer('<say>Caller: "P-E-D-A-L."</say>') == "P-E-D-A-L."
    assert read_answer("<say>No, it's Pedal,\n P-E-D-A-L.</say>") == "No, it's Pedal, P-E-D-A-L."
    # Only the whole answer NEXT is the fixed line: a sentence that starts with the word isn't.
    assert read_answer("<say>Next Saturday would suit me better.</say>") == (
        "Next Saturday would suit me better."
    )
    # The last tag counts, and one cut off before it closed still says what it says.
    assert read_answer("<say>NEXT</say> No, wait. <say>Yes, that's right.</say>") == (
        "Yes, that's right."
    )
    assert read_answer("It asks for the spelling. <say>P-E-D-A-L.") == "P-E-D-A-L."
    for unusable in ("", "NEXT", "<say></say>", "<say> . </say>"):
        with pytest.raises(NoAnswer):
            read_answer(unusable)


# What the caller's model wrote on 12 December, with no tag to say where the caller's words were.
# By voice, Aura spoke all of the first one to the receptionist (book-basic-service-thursday).
LEAKED = [
    "The receptionist asked me to confirm and spell my surname. The next scripted line is just "
    "repeating the time, which doesn't answer this. I should confirm and spell the surname. "
    "Yes, that's right. The surname is C-A-S-S-E-T-T-E.",
    # The reasoning ends in NEXT, and was spoken as well (book-closed-day).
    "The receptionist asked me to spell the surname and give my first name. The caller already "
    "did both, so the scripted line repeats the name and number. Does it answer the question? "
    "It doesn't really answer the request for a letter-by-letter spelling, but the caller already "
    "gave the spelling. The scripted line follows on naturally as a confirmation of details, so "
    "NEXT fits best. NEXT",
    # From the text run: the reasoning, then the words, with nothing between to tell them apart.
    'The caller is asked for their number again, so the scripted line "One o\'clock." does not '
    "answer that. The caller should give the correct number now, as the facts say. 07700 900206",
]


@pytest.mark.parametrize("answer", LEAKED)
def test_reasoning_with_no_tag_is_never_said(answer: str) -> None:
    with pytest.raises(NoAnswer, match="no <say> tag"):
        read_answer(answer)


def test_reasoning_that_starts_with_next_is_not_taken_for_next() -> None:
    # The old reading took the first word, so reasoning that began "Next" meant the fixed line.
    # With the script over, that is a hang-up: likely what happened in book-puncture-today on 12
    # December, where the caller hung up on "Is that correct?" (the model's words weren't kept).
    reasoning = (
        "Next scripted line: none, the script has ended. The receptionist asks me to confirm the "
        "spelling S-P-O-K-E, which is right."
    )
    with pytest.raises(NoAnswer):
        read_answer(reasoning)
    assert read_answer(f"{reasoning} <say>Yes, that's right, S-P-O-K-E.</say>") == (
        "Yes, that's right, S-P-O-K-E."
    )
    assert read_answer(
        "The receptionist asked me to confirm and spell my surname. The next scripted line is "
        "just the time again. <say>Yes, that's right. It's C-A-S-S-E-T-T-E.</say>"
    ) == ("Yes, that's right. It's C-A-S-S-E-T-T-E.")


def test_the_instructions_ask_for_the_tag_and_an_answer_after_the_script_ends() -> None:
    assert "<say>NEXT</say>" in CALLER_INSTRUCTIONS
    assert "anything outside it is never heard" in CALLER_INSTRUCTIONS
    assert "When no scripted line is left, still answer a real question" in CALLER_INSTRUCTIONS


def test_the_model_is_given_the_facts_the_call_and_the_next_line() -> None:
    prompt = caller_prompt(FACTS, SAID, "Yes please.")
    assert "Name: Zoe Pedal, the first name spelled Z-O-E, the surname spelled P-E-D-A-L" in prompt
    assert "Prefers: a message" in prompt
    assert "Receptionist: How do you spell your surname?" in prompt
    assert prompt.endswith("<next_scripted_line>Yes please.</next_scripted_line>")
    assert "(none: the script has ended)" in caller_prompt(FACTS, SAID, None)


def test_the_facts_spell_the_first_name_so_a_misspelled_one_can_be_corrected() -> None:
    # 12 December: "Anna, A-N-N-A" for Ana went by, with only the surname spelled in the facts.
    facts = CallerFacts(wants="a brake bleed", name="Ana Rotor", spelling="R-O-T-O-R")
    assert facts.text().startswith(
        "Name: Ana Rotor, the first name spelled A-N-A, the surname spelled R-O-T-O-R"
    )
    assert "Anna for Ana, or A-N-N-A, is wrong" in CALLER_INSTRUCTIONS
    assert CallerFacts(wants="x", name="Ana").text().startswith("Name: Ana\n")


def test_it_is_asked_only_after_a_question_and_adds_at_most_the_limit() -> None:
    async def go() -> tuple[FollowUps, list[str | None]]:
        follow = FollowUps(Answers("P-E-D-A-L.", "Yes.", "Yes."), FACTS, limit=2)
        got = [
            await follow.answer(SAID, "You're booked in.", "Bye."),  # not a question
            await follow.answer(SAID, "How do you spell it?", "Yes please."),
            await follow.answer(SAID, "Is that right?", "Yes please."),
            await follow.answer(SAID, "Is that all?", "Yes please."),  # over the limit
        ]
        return follow, got

    follow, got = asyncio.run(go())
    assert got == [None, "P-E-D-A-L.", "Yes.", None]
    assert follow.asked == 2 and follow.added == 2
    # The fixed line written out again is the fixed line, as on 12 December's voice run, where
    # Aura was asked for "Half three then. Omar Brake, 07700 900205." during the call.
    same = FollowUps(Answers("half three then, Omar Brake: 07700 900205"), FACTS)
    line = "Half three then. Omar Brake, 07700 900205."
    assert asyncio.run(same.answer(SAID, "Would half past three suit you?", line)) is None
    assert same.asked == 1 and same.added == 0
    nobody = FollowUps(NextLine(), None)
    assert asyncio.run(nobody.answer(SAID, "Hello?", None)) is None and nobody.asked == 0


def test_once_the_script_is_over_a_question_is_answered_past_the_limit() -> None:
    # 12 December, third run: with the limit used up, the read-back at the end, with no fixed
    # line left, wasn't put to the caller's model, and the caller hung up on it.
    async def go() -> tuple[FollowUps, list[str | None]]:
        follow = FollowUps(Answers("Yes.", "Yes.", "Yes.", "Yes."), FACTS, limit=1, closing=2)
        got = [
            await follow.answer(SAID, "Is that right?", "Yes please."),
            await follow.answer(SAID, "Is that right?", "Yes please."),  # over the limit
            await follow.answer(SAID, "Shall I book it?", None),  # no fixed line left
            await follow.answer(SAID, "Is the number right?", None),
            await follow.answer(SAID, "And the name?", None),  # past the closing ones too
        ]
        return follow, got

    follow, got = asyncio.run(go())
    assert got == ["Yes.", None, "Yes.", "Yes.", None]
    assert follow.asked == 3 and follow.added == 3


def test_a_line_given_up_unsaid_doesnt_count_against_the_limit() -> None:
    # 12 December, third run: lines not ready in time gave way to the fixed line, and still used
    # up the limit before the read-back at the end.
    async def go() -> list[str | None]:
        follow = FollowUps(Answers("Yes.", "Yes.", "Yes."), FACTS, limit=1, closing=0)
        first = await follow.answer(SAID, "Is that right?", "Yes please.")
        follow.unsaid()
        follow.unsaid()  # never below none
        return [
            first,
            await follow.answer(SAID, "Is that right?", "Yes please."),
            await follow.answer(SAID, "Is that right?", None),
        ]

    assert asyncio.run(go()) == ["Yes.", "Yes.", None]


def test_the_model_caller_is_a_plain_request_and_its_cost_is_metered() -> None:
    recorded = Recorded(
        [Streamed([("text", "<say>P-E-D-A-L.</say>")]), Streamed([("text", "<say>NEXT</say>")])]
    )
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


def test_the_callers_model_writes_only_its_tag_with_no_thinking_and_few_tokens() -> None:
    # 12 December, second run: a line of the caller's own took 3 to 8 seconds to make, and
    # only the tag is used, so the model isn't asked to think or to write anything else.
    recorded = Recorded([Streamed([("text", "<say>NEXT</say>")])])
    caller = caller_model(caller_llm(recorded.client()), Budget({"claude": 0.10}))
    assert asyncio.run(caller.answer(FACTS, SAID, "Yes please.")) is None
    body = recorded.bodies[0]
    assert body["thinking"] == {"type": "disabled"} and body["output_config"] == {"effort": "low"}
    assert body["max_tokens"] == CALLER_MAX_TOKENS <= 256
    assert "with nothing before or after it" in CALLER_INSTRUCTIONS


def test_an_answer_cut_off_inside_its_tag_is_a_failure_not_words_to_say() -> None:
    cut = Streamed([("text", "<say>Yes, that's right, it's P-E-D")], stop_reason="max_tokens")
    caller = ModelCaller(ClaudeLLM(Recorded([cut]).client()))
    assert asyncio.run(caller.answer(FACTS, SAID, "Yes please.")) is None
    [failure] = caller.failures
    assert failure.startswith("the caller model's answer was cut off in its <say> tag")
    # Cut off after the tag closed, the answer stands.
    done = Streamed([("text", "<say>Yes.</say> Because")], stop_reason="max_tokens")
    caller = ModelCaller(ClaudeLLM(Recorded([done]).client()))
    assert asyncio.run(caller.answer(FACTS, SAID, "Yes please.")) == "Yes."
    assert caller.failures == []


def test_an_answer_with_no_tag_is_a_failure_and_the_fixed_line_goes() -> None:
    recorded = Recorded([Streamed([("text", LEAKED[0])])])
    caller = ModelCaller(ClaudeLLM(recorded.client()))
    assert asyncio.run(caller.answer(FACTS, SAID, "Yes please.")) is None
    [failure] = caller.failures
    assert failure.startswith("no <say> tag in the caller model's answer: 'The receptionist")
    assert len(failure) < 140 and caller.asked == 1 and caller.cost > 0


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
    assert llm.requests[1].messages[-2:] == [
        {"role": "user", "content": "P-E-D-A-L."},
        {
            "role": "system",
            "content": "The caller spelled P-E-D-A-L, letter by letter. Letters they spell are "
            "the spelling, even where the words heard with them differ.",
        },
    ]
    record = log.get(run.call_id)
    assert record is not None
    lines = transcript(record, generated=[line.generated for line in run.lines])
    assert [line for line in lines if line.startswith("caller")] == [
        "caller: A basic service on Thursday at ten, please. Zoe Pedal, 01632 960210.",
        "caller (generated): P-E-D-A-L.",
        "caller: Yes please.",
    ]


def test_a_caller_who_is_a_person_hangs_up_on_goodbye() -> None:
    for reply in ("Thanks for calling Quillbrook Cycles, goodbye.", "You're welcome. Bye!"):
        assert hangs_up(FACTS, reply)
    assert not hangs_up(FACTS, "Is there anything else I can help with?")
    assert not hangs_up(None, "Goodbye.")  # the robocall plays on


def test_the_lines_left_after_a_goodbye_go_unsaid(business: Business, tmp_path: Path) -> None:
    # 12 December's text run: booked, "Thanks for calling Quillbrook Cycles, goodbye.", and the
    # caller went on with "Half nine. Ken Valve, 07700 900207." and "Yes please."
    script = parse_script({**SPELL, "expect": {"outcome": "answered"}}, business, source="spell")
    llm = ScriptedLLM.of([ScriptedReply("We can't do Thursday. Thanks for calling, goodbye.")])
    brain = Answers("Could I do Friday?")
    run = asyncio.run(
        run_script(
            script,
            llm=llm,
            business=business,
            store_path=tmp_path / "diary.db",
            log=CallLog(tmp_path / "log.db", FixedClock(NOW)),
            brain=brain,
        )
    )
    assert [line.text for line in run.lines] == [script.turns[0].caller]
    assert run.asked == 0 and len(llm.requests) == 1
