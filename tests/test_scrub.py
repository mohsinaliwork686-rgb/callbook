"""Scrubbing: no account identifier from a live run reaches the repository (plan, section 4g's
recordings, and every results file)."""

from __future__ import annotations

import json
from typing import Any

from callbook.scrub import REMOVED, scrub, scrub_sse, scrubbed

DG_REQUEST = "5b0e3c56-4a8e-4e8f-b0a2-1f2e3d4c5b6a"
MODEL_UUID = "40bd3654-e622-47c4-a111-63a61b23bd5b"


def test_deepgrams_request_ids_go_and_the_rest_stays() -> None:
    results: dict[str, Any] = {
        "type": "Results",
        "is_final": True,
        "channel": {"alternatives": [{"transcript": "Ten o'clock, please."}]},
        "metadata": {
            "request_id": DG_REQUEST,
            "model_info": {"name": "general-nova-3", "version": "2025-04-17.21547"},
            "model_uuid": MODEL_UUID,
        },
    }
    clean, removed = scrub(results)
    assert clean["metadata"]["request_id"] == REMOVED
    assert clean["metadata"]["model_uuid"] == REMOVED
    assert clean["channel"] == results["channel"] and clean["is_final"] is True
    assert clean["metadata"]["model_info"] == results["metadata"]["model_info"]
    assert removed == 2
    assert results["metadata"]["request_id"] == DG_REQUEST  # the original is left alone


def test_the_closing_metadata_and_auras_metadata() -> None:
    closing = {
        "type": "Metadata",
        "transaction_key": "deprecated",
        "request_id": DG_REQUEST,
        "sha256": "ab" * 32,
        "models": [MODEL_UUID],
        "model_info": {MODEL_UUID: {"name": "general-nova-3"}},
    }
    clean = scrubbed(closing)
    assert clean["request_id"] == clean["transaction_key"] == REMOVED
    assert clean["models"] == [REMOVED] and clean["model_info"] == {
        REMOVED: {"name": "general-nova-3"}
    }
    assert clean["sha256"] == "ab" * 32  # a hash of the audio, not of the account
    aura = {"type": "Metadata", "request_id": DG_REQUEST, "model_name": "aura-2-thalia-en"}
    assert scrubbed(aura) == {
        "type": "Metadata",
        "request_id": REMOVED,
        "model_name": "aura-2-thalia-en",
    }


def test_identifier_keys_in_any_case_or_spelling() -> None:
    headers = {
        "Request-Id": "req_011CTn3pLwG9xYz",
        "dg-project-id": "8a7b6c5d",
        "anthropic-organization-id": "org-1",
        "AccountSid": "AC0123",
        "content-type": "text/event-stream",
    }
    clean, removed = scrub(headers)
    assert removed == 4
    assert clean["content-type"] == "text/event-stream"
    assert {k for k, v in clean.items() if v == REMOVED} == set(headers) - {"content-type"}


def test_ids_inside_text_go_where_they_stand() -> None:
    error = (
        "model error: 529 OverloadedError: Overloaded (request_id: req_011CTn3pLwG9xYzAbC, "
        "path: /v1/messages)"
    )
    clean, removed = scrub({"message": error})
    assert removed == 1
    assert clean["message"] == (
        f"model error: 529 OverloadedError: Overloaded (request_id: {REMOVED}, path: /v1/messages)"
    )
    assert scrubbed(f"HTTP 401: invalid credentials, dg-request-id {DG_REQUEST}").endswith(REMOVED)
    # Short words that only look a little like ids, and empty values, are left alone.
    assert scrubbed("msg_01 and req_test") == "msg_01 and req_test"
    assert scrub({"request_id": None, "project_id": ""}) == (
        {"request_id": None, "project_id": ""},
        0,
    )


def test_tool_ids_and_thinking_signatures_stay_for_the_replay() -> None:
    block = {"type": "tool_use", "id": "toolu_01ABCdefGHIjklMNOpqr", "name": "find_slots"}
    thinking = {"type": "thinking", "thinking": "", "signature": "EqQBCgIYAhIMsig0001xyz"}
    assert scrubbed([block, thinking]) == [block, thinking]


def test_a_streamed_response_keeps_its_events_and_loses_its_message_id() -> None:
    start = {
        "type": "message_start",
        "message": {"id": "msg_01XFDUDYJgAACzvnptvVoYEL", "model": "claude-haiku-5-5"},
    }
    body = (
        "event: message_start\n"
        f"data: {json.dumps(start)}\n\n"
        "event: ping\n"
        'data: {"type": "ping"}\n\n'
        "event: content_block_delta\n"
        'data: {"type": "content_block_delta", "index": 0, '
        '"delta": {"type": "text_delta", "text": "Hi"}}\n\n'
    )
    clean, removed = scrub_sse(body)
    assert removed == 1
    lines = clean.split("\n")
    assert lines[0] == "event: message_start" and lines[3] == "event: ping"
    first = json.loads(lines[1][len("data: ") :])
    assert first["message"] == {"id": REMOVED, "model": "claude-haiku-5-5"}
    assert json.loads(lines[7][len("data: ") :])["delta"]["text"] == "Hi"
    assert clean.endswith("\n\n")
