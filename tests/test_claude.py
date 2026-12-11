from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from callbook.brain import Conversation, Say, TurnEnded
from callbook.business import Business
from callbook.calls import CallLog
from callbook.claude import ClaudeLLM, has_credentials
from callbook.clock import FixedClock
from callbook.llm import LLMError, ModelRequest, ModelTurn, TextDelta, Usage
from callbook.store import BookingStore
from callbook.tools import tool_schemas
from tests.claude_stream import Recorded, Streamed

SLOTS_ARGS = {"service": "basic-service", "date": "2026-12-10"}
TOOL_TURN = Streamed(
    [
        ("thinking", "EqQBCgIYAhIMsig-0001"),
        ("text", "Let me check Thursday."),
        ("tool_use", ("toolu_01A", "find_slots", SLOTS_ARGS)),
    ],
    stop_reason="tool_use",
    input_tokens=380,
    output_tokens=61,
    cache_read=2_400,
    cache_write=150,
)
TEXT_TURN = Streamed([("text", "I have nine, half past nine or ten. Which suits you?")])


def request(business: Business) -> ModelRequest:
    return ModelRequest(
        system=[
            {"type": "text", "text": "notes", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "today"},
        ],
        messages=[{"role": "user", "content": "Can I book a basic service on Thursday?"}],
        tools=tool_schemas([s.id for s in business.services]),
    )


def run(llm: ClaudeLLM, req: ModelRequest) -> list[TextDelta | ModelTurn]:
    async def go() -> list[TextDelta | ModelTurn]:
        return [event async for event in llm.stream(req)]

    return asyncio.run(go())


def test_a_request_with_no_tools_leaves_them_out(business: Business) -> None:
    recorded = Recorded([TEXT_TURN])
    run(ClaudeLLM(recorded.client()), ModelRequest(request(business).system, [], []))
    [body] = recorded.bodies
    assert "tools" not in body


def test_the_request_has_the_planned_settings(business: Business) -> None:
    recorded = Recorded([TEXT_TURN])
    run(ClaudeLLM(recorded.client()), request(business))
    [body] = recorded.bodies
    assert body["model"] == "claude-haiku-5-5"
    assert body["stream"] is True
    assert body["max_tokens"] == 2048
    assert body["output_config"] == {"effort": "low"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in body  # adaptive, the model's default
    for unwanted in ("temperature", "top_p", "top_k", "tool_choice"):
        assert unwanted not in body
    assert [t["name"] for t in body["tools"]][0] == "find_slots"
    assert all(t["strict"] is True for t in body["tools"])
    assert body["messages"] == [
        {"role": "user", "content": "Can I book a basic service on Thursday?"}
    ]


def test_thinking_can_be_turned_off_and_effort_raised(business: Business) -> None:
    recorded = Recorded([TEXT_TURN])
    run(ClaudeLLM(recorded.client(), thinking="disabled", effort="medium"), request(business))
    assert recorded.bodies[0]["thinking"] == {"type": "disabled"}
    assert recorded.bodies[0]["output_config"] == {"effort": "medium"}


def test_bad_settings_are_refused_before_any_request() -> None:
    with pytest.raises(ValueError, match="effort"):
        ClaudeLLM(Recorded([]).client(), effort="max")
    with pytest.raises(ValueError, match="thinking"):
        ClaudeLLM(Recorded([]).client(), thinking="enabled")


def test_text_streams_then_the_whole_message_with_usage(business: Business) -> None:
    events = run(ClaudeLLM(Recorded([TOOL_TURN]).client()), request(business))
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert deltas == ["Let ", "me ", "check ", "Thursday."]
    turn = events[-1]
    assert isinstance(turn, ModelTurn)
    assert [b.type for b in turn.content] == ["thinking", "text", "tool_use"]
    tool_use = turn.content[2]
    assert tool_use.type == "tool_use" and tool_use.input == SLOTS_ARGS
    assert tool_use.id == "toolu_01A"
    assert turn.stop_reason == "tool_use" and turn.model == "claude-haiku-5-5"
    assert turn.usage == Usage(
        input_tokens=380, output_tokens=61, cache_read_tokens=2_400, cache_write_tokens=150
    )


def test_an_api_error_becomes_an_llm_error(business: Business) -> None:
    overloaded = (
        529,
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    with pytest.raises(LLMError, match="529"):
        run(ClaudeLLM(Recorded([overloaded]).client()), request(business))


def test_a_whole_turn_through_the_engine_and_the_sdk(
    db_path: Path, business: Business, clock: FixedClock
) -> None:
    recorded = Recorded([TOOL_TURN, TEXT_TURN])
    log = CallLog(db_path, clock)
    conversation = Conversation(
        business=business,
        store=BookingStore(db_path, business, clock),
        llm=ClaudeLLM(recorded.client()),
        recorder=log.start("text"),
        clock=clock,
    )

    async def go() -> list[object]:
        return [e async for e in conversation.turn("Can I book a basic service on Thursday?")]

    events = asyncio.run(go())
    assert "".join(e.text for e in events if isinstance(e, Say)) == (
        "Let me check Thursday. I have nine, half past nine or ten. Which suits you?"
    )
    assert isinstance(events[-1], TurnEnded)

    # The second request sends the first response back as it came, thinking block and all,
    # followed by the tool's result for the same id.
    second = recorded.bodies[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assistant = second[1]["content"]
    assert assistant[0] == {"type": "thinking", "thinking": "", "signature": "EqQBCgIYAhIMsig-0001"}
    assert assistant[2]["type"] == "tool_use" and assistant[2]["input"] == SLOTS_ARGS
    [result] = second[2]["content"]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_01A"
    assert result["is_error"] is False and '"free_times": ["09:00"' in result["content"]
    assert recorded.bodies[1]["system"] == recorded.bodies[0]["system"]

    record = log.get(conversation.recorder.id)
    assert record is not None
    assert record.totals.model_calls == 2 and record.totals.model_cost is not None
    assert record.totals.usage.cache_read_tokens == 2_400


def test_credentials_are_found_in_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert not has_credentials()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert has_credentials()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    (tmp_path / "anthropic").mkdir()
    assert has_credentials()
