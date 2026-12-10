"""Calls recorded from the live services (`callbook eval --voice --yes` records a few into
tests/fixtures/recorded/), replayed with no network: real caller audio from eval/audio, Deepgram's
real messages, Claude's real response streams through the SDK, and Aura's real messages through
the voice client. A call nobody talked over replays as a whole call too, to the same end state.

Until the first live run there are none, and these tests say so; test_voice_eval.py runs the same
replays on a call recorded from stand-ins, so the replay itself is always tested."""

from __future__ import annotations

from pathlib import Path

import pytest

from callbook.business import Business
from callbook.recording import RECORDED, caller_audio, read_recorded_call, recorded_calls
from callbook.scripts import load_scripts
from tests.replay_kit import (
    can_replay_whole,
    heard_turns,
    replay_claude,
    replay_listen,
    replay_speak,
    replay_whole,
)

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = recorded_calls(ROOT / RECORDED)
CALLS = [pytest.param(folder, id=folder.name) for folder in FOLDERS] or [
    pytest.param(None, marks=pytest.mark.skip(reason="no live recordings yet"))
]


@pytest.mark.parametrize("folder", CALLS)
def test_a_live_recording_replays_stream_by_stream(folder: Path, business: Business) -> None:
    recorded = read_recorded_call(folder)
    audio = caller_audio(recorded, ROOT / "eval" / "audio")
    heard = recorded.call["heard"]
    assert heard_turns(recorded) == heard
    assert replay_listen(recorded, audio) == heard
    for streamed, written, _ in replay_claude(recorded, business):
        assert streamed == written
    for now, then in replay_speak(recorded):
        assert now == then


@pytest.mark.parametrize("folder", CALLS)
def test_a_live_recording_replays_as_a_whole_call(
    folder: Path, business: Business, tmp_path: Path
) -> None:
    recorded = read_recorded_call(folder)
    if not can_replay_whole(recorded):
        pytest.skip("someone talked over a reply, or a silence prompt played: streams only")
    [script] = [s for s in load_scripts(ROOT / "eval" / "calls", business) if s.id == folder.name]
    ended = replay_whole(recorded, script, business, ROOT / "eval" / "audio", tmp_path)
    assert ended["outcome"] == recorded.call["outcome"]
