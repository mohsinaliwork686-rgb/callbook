from __future__ import annotations

import asyncio

import pytest

from callbook.llm import (
    LLMError,
    ModelRequest,
    ModelTurn,
    ScriptedLLM,
    ScriptedReply,
    TextDelta,
    ToolCall,
    Usage,
)

REQUEST = ModelRequest(
    system=[{"type": "text", "text": "You are a receptionist."}],
    messages=[{"role": "user", "content": "Hello"}],
    tools=[],
)


def collect(llm: ScriptedLLM, request: ModelRequest = REQUEST) -> list[TextDelta | ModelTurn]:
    async def run() -> list[TextDelta | ModelTurn]:
        return [event async for event in llm.stream(request)]

    return asyncio.run(run())


def test_text_streams_in_pieces_then_one_turn() -> None:
    llm = ScriptedLLM.of([ScriptedReply("I have nine or half past nine free.")])
    events = collect(llm)
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert len(deltas) > 1 and "".join(deltas) == "I have nine or half past nine free."
    turn = events[-1]
    assert isinstance(turn, ModelTurn) and turn.stop_reason == "end_turn"
    assert [b.type for b in turn.content] == ["text"] and turn.model == "scripted"
    assert turn.usage.input_tokens > 0 and turn.usage.output_tokens > 0


def test_tool_calls_come_as_tool_use_blocks_with_unique_ids() -> None:
    llm = ScriptedLLM.of(
        [
            ScriptedReply(
                "Let me check.",
                (
                    ToolCall("find_slots", {"service": "basic-service", "date": "2026-12-10"}),
                    ToolCall("find_booking", {"phone": "07700 900123"}),
                ),
                thinking=True,
            )
        ]
    )
    turn = collect(llm)[-1]
    assert isinstance(turn, ModelTurn) and turn.stop_reason == "tool_use"
    assert [b.type for b in turn.content] == ["thinking", "text", "tool_use", "tool_use"]
    ids = [b.id for b in turn.content if b.type == "tool_use"]
    assert len(set(ids)) == 2


def test_requests_are_kept_as_snapshots() -> None:
    llm = ScriptedLLM.of([ScriptedReply("One."), ScriptedReply("Two.")])
    messages = list(REQUEST.messages)
    collect(llm, ModelRequest(REQUEST.system, messages, []))
    messages.append({"role": "assistant", "content": "One."})
    assert len(llm.requests[0].messages) == 1


def test_running_out_of_replies_is_an_llm_error() -> None:
    llm = ScriptedLLM.of([])
    with pytest.raises(LLMError, match="no more replies"):
        collect(llm)


def test_usage_adds_up() -> None:
    total = Usage(10, 2, 100, 5) + Usage(1, 1, 1, 1)
    assert total == Usage(11, 3, 101, 6)
    assert total.prompt_tokens == 11 + 101 + 6
