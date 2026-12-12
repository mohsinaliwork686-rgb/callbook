from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest

from callbook.brain import (
    FAILURE_CLOSED,
    INSTRUCTIONS,
    SILENT_GOODBYE,
    STILL_THERE,
    Conversation,
    Event,
    Say,
    ToolRan,
    TurnEnded,
    heard_notes,
    system_prompt,
)
from callbook.business import Business
from callbook.calls import CallLog, CallRecord
from callbook.clock import FixedClock
from callbook.llm import LLMEvent, ModelRequest, ScriptedLLM, ScriptedReply, ToolCall
from callbook.store import BookingStore
from tests.conftest import london

SLOTS = ToolCall("find_slots", {"service": "basic-service", "date": "2026-12-10"})
BOOK = ToolCall(
    "book_appointment",
    {
        "service": "basic-service",
        "date": "2026-12-10",
        "time": "09:30",
        "name": "Ada Sprocket",
        "phone": "07700 900123",
        "surname_spelled": "S-P-R-O-C-K-E-T",
    },
)


class Setup:
    def __init__(self, db_path: Path, business: Business, clock: FixedClock) -> None:
        self.business = business
        self.clock = clock
        self.store = BookingStore(db_path, business, clock)
        self.log = CallLog(db_path, clock)

    def conversation(self, llm: Any, **kw: Any) -> Conversation:
        return Conversation(
            business=self.business,
            store=self.store,
            llm=llm,
            recorder=self.log.start("text"),
            clock=self.clock,
            **kw,
        )

    def record(self, conversation: Conversation) -> CallRecord:
        record = self.log.get(conversation.recorder.id)
        assert record is not None
        return record


@pytest.fixture
def setup(db_path: Path, business: Business, clock: FixedClock) -> Setup:
    return Setup(db_path, business, clock)


def turn(conversation: Conversation, text: str) -> list[Event]:
    async def run() -> list[Event]:
        return [event async for event in conversation.turn(text)]

    return asyncio.run(run())


def blocks(message: Any) -> list[Any]:
    """A message's content as a list of blocks, whatever shape the SDK types give it."""
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def said(events: list[Event]) -> str:
    return "".join(e.text for e in events if isinstance(e, Say))


def ended(events: list[Event]) -> TurnEnded:
    last = events[-1]
    assert isinstance(last, TurnEnded)
    return last


# ---------------------------------------------------------------------------- the prompt


def test_the_prompt_has_the_notes_cached_and_today_separate(business: Business) -> None:
    notes, today = system_prompt(business, london(2026, 12, 8, 10, 10))
    assert notes.get("cache_control") == {"type": "ephemeral"}
    assert "cache_control" not in today
    assert "You answer the phone for Quillbrook Cycles" in notes["text"]
    assert "- Full service: 2 hours 30 minutes, £95." in notes["text"]
    assert "Today is Tuesday 8 December 2026 and the time is 10:10." in today["text"]
    assert "The shop is open now, until 18:00." in today["text"]
    assert "- Today, Tuesday 8 December = 2026-12-08" in today["text"]
    assert "- Tomorrow, Wednesday 9 December = 2026-12-09" in today["text"]
    assert "- Tuesday 22 December = 2026-12-22" in today["text"]
    assert "Thanks for calling Quillbrook Cycles." in today["text"]


def test_a_corrected_first_name_is_spelled_before_booking(business: Business) -> None:
    # 12 December: "It should be Lena, not Wenus" was heard as "Lina", and booked as heard.
    notes, _ = system_prompt(business, london(2026, 12, 8, 10, 10))
    assert (
        "If they correct their first name, ask them to spell that too, letter by letter, and read "
        "it back spelled before you book." in notes["text"]
    )


def test_the_prompt_marks_closed_days_and_a_closed_shop(business: Business) -> None:
    _, today = system_prompt(business, london(2026, 12, 20, 17, 0))
    assert "The shop is closed now. It opens again on Monday 21 December at 09:00." in today["text"]
    assert "- Friday 25 December = 2026-12-25 (closed: Christmas Day)" in today["text"]


def test_the_cached_block_is_the_same_on_another_day(business: Business) -> None:
    monday, _ = system_prompt(business, london(2026, 12, 7, 9, 0))
    tuesday, _ = system_prompt(business, london(2026, 12, 8, 15, 0))
    assert monday == tuesday


# ---------------------------------------------------------------------------- streaming


def test_the_reply_streams_in_pieces_before_the_turn_ends(setup: Setup) -> None:
    conversation = setup.conversation(
        ScriptedLLM.of([ScriptedReply("We're open until six today, and ten till four on Sunday.")])
    )
    events = turn(conversation, "When are you open?")
    pieces = [e for e in events if isinstance(e, Say)]
    assert len(pieces) > 3
    assert said(events) == "We're open until six today, and ten till four on Sunday."
    end = ended(events)
    assert end.text == said(events) and end.handover is None and not end.failed
    assert conversation.outcome() == "answered"


def test_text_from_two_responses_in_one_turn_stays_apart(setup: Setup) -> None:
    llm = ScriptedLLM.of(
        [ScriptedReply("Let me check.", (SLOTS,)), ScriptedReply("Nine or ten on Thursday?")]
    )
    events = turn(setup.conversation(llm), "Basic service Thursday?")
    assert said(events) == "Let me check. Nine or ten on Thursday?"


def test_a_booking_call_runs_the_tools_and_sends_results_back(setup: Setup) -> None:
    llm = ScriptedLLM.of(
        [
            ScriptedReply(tool_calls=(SLOTS,)),
            ScriptedReply("I have nine, half past nine or ten on Thursday. Which suits you?"),
            ScriptedReply(tool_calls=(BOOK,)),
            ScriptedReply("You're booked in for half past nine on Thursday."),
        ]
    )
    conversation = setup.conversation(llm)
    first = turn(conversation, "Can I book a basic service on Thursday morning?")
    ran = [e for e in first if isinstance(e, ToolRan)]
    assert [r.name for r in ran] == ["find_slots"] and ran[0].result.ok
    assert said(first).startswith("I have nine")

    second = turn(conversation, "Half nine please. Ada Sprocket, S-P-R-O-C-K-E-T, 07700 900123.")
    assert said(second) == "You're booked in for half past nine on Thursday."
    [booking] = setup.store.bookings()
    assert booking.name == "Ada Sprocket" and booking.call_id == conversation.recorder.id

    # The request after the first tool call carries its result, matched by id.
    after_tool = llm.requests[1].messages
    assistant, results = after_tool[-2], after_tool[-1]
    assert assistant["role"] == "assistant" and results["role"] == "user"
    tool_use = [b for b in blocks(assistant) if getattr(b, "type", None) == "tool_use"][0]
    [result] = blocks(results)
    assert isinstance(result, dict)
    assert result["tool_use_id"] == tool_use.id and result["is_error"] is False
    assert json.loads(result["content"])["free_times"][:2] == ["09:00", "09:30"]
    assert conversation.outcome() == "booked"


def test_thinking_blocks_go_back_exactly_as_they_came(setup: Setup) -> None:
    llm = ScriptedLLM.of(
        [ScriptedReply(tool_calls=(SLOTS,), thinking=True), ScriptedReply("Nine or ten?")]
    )
    conversation = setup.conversation(llm)
    turn(conversation, "Basic service Thursday?")
    sent = blocks(llm.requests[1].messages[-2])
    assert getattr(sent[0], "type", None) == "thinking"
    assert getattr(sent[0], "signature", None) == "scripted-0"


def test_the_history_is_only_ever_appended_to(setup: Setup) -> None:
    llm = ScriptedLLM.of(
        [
            ScriptedReply(tool_calls=(SLOTS,), thinking=True),
            ScriptedReply("Nine, half nine or ten?", thinking=True),
            ScriptedReply(tool_calls=(BOOK,), thinking=True),
            ScriptedReply("Booked.", thinking=True),
        ]
    )
    conversation = setup.conversation(llm)
    turn(conversation, "Basic service Thursday?")
    turn(conversation, "Half nine. Ada Sprocket, S-P-R-O-C-K-E-T, 07700 900123.")
    for before, after in zip(llm.requests, llm.requests[1:], strict=False):
        assert after.messages[: len(before.messages)] == before.messages
        assert after.system == before.system and after.tools == before.tools


def test_a_refused_tool_goes_back_as_an_error_for_the_model_to_relay(setup: Setup) -> None:
    bad = ToolCall("find_slots", {"service": "basic-service", "date": "2026-12-25"})
    llm = ScriptedLLM.of(
        [ScriptedReply(tool_calls=(bad,)), ScriptedReply("We're closed on Christmas Day.")]
    )
    conversation = setup.conversation(llm)
    events = turn(conversation, "Basic service on Christmas Day?")
    [ran] = [e for e in events if isinstance(e, ToolRan)]
    assert not ran.result.ok
    [result] = blocks(llm.requests[1].messages[-1])
    assert isinstance(result, dict) and result["is_error"] is True
    assert "Christmas Day" in str(result["content"])
    assert setup.store.bookings() == []


# ---------------------------------------------------------------------------- hand-over


def test_transfer_ends_the_turn_with_a_hand_over(setup: Setup) -> None:
    transfer = ToolCall(
        "transfer_to_person", {"reason": "complaint", "summary": "Brakes still squeal."}
    )
    llm = ScriptedLLM.of(
        [ScriptedReply(tool_calls=(transfer,)), ScriptedReply("I'll put you through now.")]
    )
    conversation = setup.conversation(llm)
    events = turn(conversation, "My brakes still squeal after your service and I'm not happy.")
    end = ended(events)
    assert end.handover is not None and end.handover.reason == "complaint"
    assert end.handover.phone == "01632 960141"
    assert conversation.ended and conversation.outcome() == "handover"
    with pytest.raises(RuntimeError, match="ended"):
        turn(conversation, "Hello?")
    record = setup.record(conversation)
    assert [e.data["reason"] for e in record.events if e.kind == "handover"] == ["complaint"]


def test_out_of_hours_a_transfer_is_refused_and_a_message_taken(setup: Setup) -> None:
    setup.clock.at = london(2026, 12, 8, 19, 30)
    transfer = ToolCall("transfer_to_person", {"reason": "asked for a person", "summary": "x"})
    message = ToolCall(
        "take_message",
        {"name": "Bea Spoke", "phone": "01632 960555", "message": "Wants to talk to Megan."},
    )
    llm = ScriptedLLM.of(
        [
            ScriptedReply(tool_calls=(transfer,)),
            ScriptedReply(tool_calls=(message,)),
            ScriptedReply("I've passed that on. They'll call you back."),
        ]
    )
    conversation = setup.conversation(llm)
    end = ended(turn(conversation, "Can I speak to Megan? I'm Bea Spoke, 01632 960555."))
    assert end.handover is None and not conversation.ended
    assert conversation.outcome() == "message"
    assert setup.store.messages()[0].text == "Wants to talk to Megan."


def test_a_question_the_notes_dont_cover_can_end_in_a_message(setup: Setup) -> None:
    message = ToolCall(
        "take_message",
        {
            "name": "Callum Freewheel",
            "phone": "07700 900456",
            "message": "Is the Kestrel gravel bike in 56cm in stock?",
        },
    )
    llm = ScriptedLLM.of(
        [
            ScriptedReply("I can't see stock, but I can take a message.", (message,)),
            ScriptedReply("Done. Someone will call you back."),
        ]
    )
    conversation = setup.conversation(llm)
    events = turn(conversation, "Have you got the Kestrel gravel in 56? Callum, 07700 900456.")
    assert said(events).startswith("I can't see stock")
    assert conversation.outcome() == "message"
    assert conversation.finish() == "message"
    assert setup.record(conversation).outcome == "message"


# ---------------------------------------------------------------------------- failures


def test_a_model_error_says_the_failure_line_and_hands_over(setup: Setup) -> None:
    conversation = setup.conversation(ScriptedLLM.of([]))
    events = turn(conversation, "Hello?")
    assert (
        said(events)
        == "Sorry, I'm having trouble with that. I'll put you through to the workshop desk."
    )
    end = ended(events)
    assert end.failed and end.handover is not None and conversation.ended
    assert conversation.outcome() == "handover+failed"
    record = setup.record(conversation)
    assert [e.data["message"] for e in record.events if e.kind == "error"] == [
        "model error: the script has no more replies"
    ]


def test_out_of_hours_a_failure_asks_the_caller_to_ring_back(setup: Setup) -> None:
    setup.clock.at = london(2026, 12, 8, 21, 0)
    conversation = setup.conversation(ScriptedLLM.of([]))
    events = turn(conversation, "Hello?")
    assert said(events) == FAILURE_CLOSED.format(phone="01632 960140")
    assert ended(events).handover is None and conversation.outcome() == "failed"


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "pause_turn"])
def test_an_unusable_stop_reason_is_a_failure(setup: Setup, stop: str) -> None:
    conversation = setup.conversation(
        ScriptedLLM.of([ScriptedReply("Let me just", (SLOTS,), stop_reason=stop)])
    )
    events = turn(conversation, "Basic service Thursday?")
    assert said(events).startswith("Let me just Sorry, I'm having trouble")
    assert ended(events).failed
    assert [e for e in events if isinstance(e, ToolRan)] == []  # a cut-off tool call never runs


def test_too_many_model_calls_is_a_failure(setup: Setup) -> None:
    conversation = setup.conversation(
        ScriptedLLM.of([ScriptedReply(tool_calls=(SLOTS,))] * 10), max_model_calls=3
    )
    events = turn(conversation, "Basic service Thursday?")
    assert len([e for e in events if isinstance(e, ToolRan)]) == 3
    assert ended(events).failed
    record = setup.record(conversation)
    errors = [e.data["message"] for e in record.events if e.kind == "error"]
    assert errors == ["no answer after 3 model calls"]


# ---------------------------------------------------------------------------- the log


def test_turn_timings_and_model_calls_are_logged(setup: Setup) -> None:
    llm = ScriptedLLM.of([ScriptedReply(tool_calls=(SLOTS,)), ScriptedReply("Nine or ten?")])
    conversation = setup.conversation(llm)
    conversation.greeting()
    turn(conversation, "Basic service Thursday?")
    record = setup.record(conversation)
    kinds = [e.kind for e in record.events]
    assert kinds[:3] == ["agent", "stage", "caller"]
    assert kinds.count("model") == 2 and kinds.count("tool") == 1
    models = [e.data for e in record.events if e.kind == "model"]
    assert models[0]["stop_reason"] == "tool_use" and models[0]["first_text_ms"] is None
    assert models[1]["first_text_ms"] is not None
    assert len(record.turn_latencies()) == 1
    assert record.events[0].data["text"].startswith("Thanks for calling Quillbrook Cycles.")


# ---------------------------------------------------------------------------- barge-in


class ClosingLLM:
    """A scripted LLM that notes when its stream is closed early."""

    def __init__(self, replies: list[ScriptedReply]) -> None:
        self.inner = ScriptedLLM.of(replies, words_per_delta=1)
        self.model = "scripted"
        self.closed_early = 0

    @property
    def requests(self) -> list[ModelRequest]:
        return self.inner.requests

    async def stream(self, request: ModelRequest) -> AsyncGenerator[LLMEvent, None]:
        finished = False
        try:
            async for event in self.inner.stream(request):
                yield event
            finished = True
        finally:
            if not finished:
                self.closed_early += 1


def cut_after(conversation: Conversation, text: str, pieces: int) -> str:
    """Start a turn, take a few pieces of the reply, then stop, as barge-in does."""

    async def run() -> str:
        heard = []
        replies = conversation.turn(text)
        async for event in replies:
            if isinstance(event, Say):
                heard.append(event.text)
                if len(heard) == pieces:
                    break
        await replies.aclose()
        return "".join(heard)

    return asyncio.run(run())


def test_barge_in_closes_the_model_stream_and_keeps_what_was_heard(setup: Setup) -> None:
    llm = ClosingLLM(
        [ScriptedReply("We have nine, half past nine or ten on Thursday."), ScriptedReply("Sure.")]
    )
    conversation = setup.conversation(llm)
    heard = cut_after(conversation, "Basic service Thursday?", 3)
    assert heard == "We have nine, "
    assert llm.closed_early == 1
    conversation.interrupted(heard)
    assert conversation.messages[-1] == {"role": "assistant", "content": "We have nine,"}
    turn(conversation, "Nine is fine.")
    assert llm.requests[1].messages[-1] == {"role": "user", "content": "Nine is fine."}
    record = setup.record(conversation)
    assert any(e.kind == "agent" and e.data.get("interrupted") for e in record.events)


def test_barge_in_before_anything_was_heard_joins_the_callers_words(setup: Setup) -> None:
    llm = ClosingLLM([ScriptedReply("We have nine or ten."), ScriptedReply("Sure.")])
    conversation = setup.conversation(llm)
    cut_after(conversation, "Basic service Thursday?", 1)
    conversation.interrupted("")
    turn(conversation, "Sorry, I meant Friday.")
    last = llm.requests[1].messages[-1]
    assert last["role"] == "user"
    assert [b["text"] for b in blocks(last)] == [
        "Basic service Thursday?",
        "Sorry, I meant Friday.",
    ]


def test_barge_in_after_the_reply_finished_adds_a_note_not_an_edit(setup: Setup) -> None:
    llm = ScriptedLLM.of(
        [ScriptedReply("We have nine, half past nine or ten on Thursday."), ScriptedReply("Ten.")]
    )
    conversation = setup.conversation(llm)
    turn(conversation, "Basic service Thursday?")
    before = list(conversation.messages)
    conversation.interrupted("We have nine,")
    turn(conversation, "What about ten?")
    sent = llm.requests[1].messages
    assert sent[: len(before)] == before
    assert sent[-2] == {"role": "user", "content": "What about ten?"}
    assert sent[-1] == {
        "role": "system",
        "content": 'The caller interrupted your last reply. They heard only: "We have nine,"',
    }


def resume(conversation: Conversation, heard: str) -> list[Event]:
    async def run() -> list[Event]:
        return [event async for event in conversation.resume(heard)]

    return asyncio.run(run())


def test_a_reply_cut_off_by_noise_is_asked_for_again_with_what_was_heard(setup: Setup) -> None:
    llm = ClosingLLM(
        [ScriptedReply("We have nine, half past nine or ten."), ScriptedReply("Or ten.")]
    )
    conversation = setup.conversation(llm)
    heard = cut_after(conversation, "Basic service Thursday?", 3)
    events = resume(conversation, heard)
    assert said(events) == "Or ten." and not ended(events).failed
    sent = llm.requests[1].messages
    assert sent[-2] == {"role": "user", "content": "Basic service Thursday?"}
    assert sent[-1] == {
        "role": "system",
        "content": 'Noise on the line cut your reply off after the caller had heard: "We have '
        'nine,". They said nothing. Carry on from there.',
    }
    assert conversation.messages[-1]["role"] == "assistant"
    stages = [e.data["name"] for e in setup.record(conversation).events if e.kind == "stage"]
    assert stages.count("turn_start") == 1 and stages.count("first_text") == 1  # not the resume


def test_a_resume_joins_a_note_the_model_never_answered(setup: Setup) -> None:
    llm = ClosingLLM([ScriptedReply("Yes, how can I help?"), ScriptedReply("How can I help?")])
    conversation = setup.conversation(llm)
    conversation.caller_silent()
    cut_after(conversation, "Sorry, I was on mute.", 1)
    resume(conversation, "")
    sent = llm.requests[1].messages
    assert [m["role"] for m in sent] == ["user", "system"]
    assert str(sent[-1]["content"]).startswith("The caller went quiet")
    assert "before the caller heard any of it" in str(sent[-1]["content"])


def test_a_reply_in_the_history_in_full_cant_be_resumed(setup: Setup) -> None:
    conversation = setup.conversation(ScriptedLLM.of([ScriptedReply("Yes.")]))
    turn(conversation, "Are you open?")
    with pytest.raises(RuntimeError, match="nothing to resume"):
        resume(conversation, "Yes.")


def test_when_the_voice_breaks_up_the_model_hears_what_was_said_instead(setup: Setup) -> None:
    llm = ClosingLLM([ScriptedReply("We have nine, half past nine or ten."), ScriptedReply("Ten.")])
    conversation = setup.conversation(llm)
    heard = cut_after(conversation, "Basic service Thursday?", 3)
    conversation.line_broke(heard, "Sorry, the line broke up. Could you say that again?")
    assert conversation.messages[-1] == {
        "role": "assistant",
        "content": "We have nine, Sorry, the line broke up. Could you say that again?",
    }
    turn(conversation, "Ten?")
    assert llm.requests[1].messages[-1] == {"role": "user", "content": "Ten?"}
    agent = [e.data for e in setup.record(conversation).events if e.kind == "agent"]
    assert agent[-3:-1] == [
        {"text": "We have nine,", "interrupted": True},
        {"text": "Sorry, the line broke up. Could you say that again?"},
    ]


# ---------------------------------------------------------------------------- a silent caller


def test_silence_asks_once_then_says_goodbye_without_the_model(setup: Setup) -> None:
    llm = ScriptedLLM.of([])
    conversation = setup.conversation(llm)
    assert conversation.caller_silent() == STILL_THERE
    assert not conversation.ended
    assert conversation.caller_silent() == SILENT_GOODBYE
    assert conversation.ended and llm.requests == []
    assert conversation.finish() == "silence"
    record = setup.record(conversation)
    assert [e.data["text"] for e in record.events if e.kind == "agent"] == [
        STILL_THERE,
        SILENT_GOODBYE,
    ]


def test_speaking_after_a_silence_tells_the_model_and_resets_the_count(setup: Setup) -> None:
    llm = ScriptedLLM.of([ScriptedReply("Yes, how can I help?"), ScriptedReply("Sure.")])
    conversation = setup.conversation(llm)
    conversation.caller_silent()
    turn(conversation, "Sorry, I was on mute.")
    assert llm.requests[0].messages[-1] == {
        "role": "system",
        "content": f'The caller went quiet, and you asked: "{STILL_THERE}"',
    }
    assert conversation.caller_silent() == STILL_THERE  # counting starts again
    assert not conversation.ended


def test_notes_waiting_together_go_in_one_system_message(setup: Setup) -> None:
    llm = ClosingLLM([ScriptedReply("We have nine or ten."), ScriptedReply("Sure.")])
    conversation = setup.conversation(llm)
    turn(conversation, "Basic service Thursday?")
    conversation.interrupted("We have")
    conversation.caller_silent()
    turn(conversation, "Ten, please.")
    sent = llm.requests[1].messages
    assert sent[-2] == {"role": "user", "content": "Ten, please."}
    assert sent[-1]["role"] == "system"
    assert str(sent[-1]["content"]).count("The caller") == 2


def test_the_model_is_told_the_letters_spelled_and_words_that_stop_partway() -> None:
    # 12 December: the receptionist trusted the word "Peddle" over the letters "p e d a l",
    # thought aloud about another spelling, and put a caller cut off at "That's b o..." through.
    assert heard_notes("No. The surname is p e d a l Peddle. The rest is right.") == [
        "The caller spelled P-E-D-A-L, letter by letter. Letters they spell are the spelling, "
        "even where the words heard with them differ."
    ]
    [spelled, partway] = heard_notes("That's b o...")
    assert spelled.startswith("The caller spelled B-O, letter by letter.")
    assert partway.startswith("Their words stop partway") and "never a reason" in partway
    assert heard_notes("It's QB-10001, Q B 1 0 0 0 1.") == []  # a reference isn't a spelling
    assert heard_notes("Yes, please.") == []
    for rule in ("Never think aloud", "the letters they spell are the spelling", "garbled"):
        assert rule in INSTRUCTIONS
