"""The voice run end to end, with no network: the caller's generated audio down a simulated line
in (faster than) real time, the real Deepgram clients over sockets that answer like Deepgram, the
real Claude adapter over a mock transport, the spend meter, the results file and a recorded
call, then that recording replayed stream by stream and as a whole call."""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest

from callbook.audio import BROWSER
from callbook.business import Business
from callbook.caller import OWN_LINE_SECONDS
from callbook.config import Settings
from callbook.evals import LiveServices, VoiceRunOptions, run_voice_eval
from callbook.recording import RecordingTransport, caller_audio, read_recorded_call
from callbook.scripts import CallScript, load_scripts, parse_script, pick_scripts
from callbook.scrub import REMOVED
from callbook.voices import Synthesize, run_voices
from tests.claude_stream import Recorded, Streamed
from tests.replay_kit import (
    can_replay_whole,
    heard_turns,
    replay_claude,
    replay_listen,
    replay_speak,
    replay_whole,
)
from tests.test_caller_brain import BOOK, SPELL
from tests.voice_kit import IDENTIFIERS, Deepgram, claude_for, message_id, tone_voice

CALLS = Path(__file__).resolve().parents[1] / "eval" / "calls"
TODAY = date(2026, 12, 10)
CHOSEN = [
    "book-basic-service-thursday",
    "book-caller-interrupts",
    "handover-asks-for-person",
    "silence",
]


def keeps_to_the_lines() -> Recorded:
    """The caller's model, always happy with the fixed line."""
    return Recorded([Streamed([("text", "<say>NEXT</say>")], output_tokens=5)] * 60)


def make_audio(scripts: list[CallScript], root: Path, only: list[str] = CHOSEN) -> None:
    synthesize, _ = tone_voice()
    assert (
        run_voices(
            scripts,
            root,
            api_key=None,
            yes=True,
            only=only,
            voice=None,
            max_deepgram=1.0,
            out=io.StringIO(),
            err=io.StringIO(),
            today=TODAY,
            synthesize=synthesize,
        )
        == 0
    )


@pytest.fixture
def scripts(business: Business) -> list[CallScript]:
    return load_scripts(CALLS, business)


def run(
    scripts: list[CallScript],
    chosen: list[CallScript],
    business: Business,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    caller: Recorded | None = None,
    claude: Recorded | None = None,
    heard: list[str] | None = None,
    record: tuple[str, ...] = ("book-basic-service-thursday", "book-caller-interrupts"),
    deepgram: Deepgram | None = None,
    synthesize: Synthesize | None = None,
    own_line_seconds: float = OWN_LINE_SECONDS,
    **kw: float,
) -> tuple[int, str, Deepgram, Path]:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-no-key")
    make_audio(scripts, tmp_path / "audio", [s.id for s in chosen])
    settings = Settings(db_path=tmp_path / "log.db", deepgram_api_key="dg-test-key")
    deepgram = deepgram or Deepgram(chosen, BROWSER)
    if heard is not None:
        deepgram.queue[0] = heard
    if synthesize is None:
        synthesize, _ = tone_voice()
    services = LiveServices(
        settings,
        connect=deepgram.connect(),
        transport=RecordingTransport((claude or claude_for(chosen)).transport()),
        caller_transport=(caller or keeps_to_the_lines()).transport(),
        synthesize=synthesize,
    )
    out = io.StringIO()
    code = run_voice_eval(
        chosen,
        settings,
        business,
        out,
        yes=True,
        sample=True,
        options=VoiceRunOptions(
            audio=tmp_path / "audio",
            record=record,
            record_to=tmp_path / "recorded",
            recordings=tmp_path / "recordings",
            silence_seconds=1.0,
            max_call_seconds=60,
            speed=25.0,
            own_line_seconds=own_line_seconds,
        ),
        results=tmp_path / "results",
        today=TODAY,
        services=services,
        max_claude=kw.get("max_claude", 0.50),
        max_deepgram=kw.get("max_deepgram", 2.00),
    )
    return code, out.getvalue(), deepgram, tmp_path / "results" / "voice-2026-12-10-sample.json"


def test_scripted_calls_by_voice_reach_their_end_states_measured_and_scrubbed(
    scripts: list[CallScript],
    business: Business,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chosen = pick_scripts(scripts, CHOSEN)
    code, out, deepgram, path = run(scripts, chosen, business, tmp_path, monkeypatch)
    data = json.loads(path.read_text())
    assert code == 0, out
    assert data["summary"]["passed"] == 4 and data["summary"]["calls"] == 4
    calls = {c["id"]: c for c in data["calls"]}
    assert calls["book-basic-service-thursday"]["outcome"] == "booked"
    assert calls["handover-asks-for-person"]["ended_by"] == "handover"
    assert calls["silence"]["outcome"] == "silence" and calls["silence"]["silence_prompts"] == 2

    booking = calls["book-basic-service-thursday"]
    # Every caller line was heard as one turn, and every turn has its stages timed.
    assert [t["heard"] for t in booking["turns"]] == [
        t.caller for t in chosen[0].turns if t.caller.strip()
    ]
    for turn in booking["turns"]:
        assert turn["by"] == "speech_final"
        assert 0 < turn["first_text_ms"] <= turn["first_audio_ms"] <= turn["reply_played_ms"]
    # The caller's view of each wait was measured on the same clock, from their last word.
    assert all(line["wait_ms"] and line["wait_ms"] > 0 for line in booking["lines"])
    # Speech in and out is priced from what was really sent, and Claude from its usage.
    assert booking["stt_seconds"] > 5 and booking["tts_characters"] > 100
    assert booking["cost_usd"]["speech"] > 0 and booking["cost_usd"]["claude"] > 0
    summary = data["summary"]
    assert summary["time_to_first_sound_ms"]["n"] == summary["turns_heard"] == 8
    assert summary["caller_wait_ms"]["n"] == summary["lines_said"] == 8
    assert data["spend"]["spent_usd"]["deepgram"] > 0 and data["spend"]["spent_usd"]["claude"] > 0
    # Deepgram was asked for the browser's format, with the planned turn settings and the key.
    assert "encoding=linear16" in deepgram.urls[0] and "endpointing=300" in deepgram.urls[0]
    assert deepgram.headers[0] == {"Authorization": "Token dg-test-key"}
    assert "voice, browser format" in out and "right end state: 4 of 4" in out
    # Nothing went wrong with the voice, so nothing was tried again.
    assert summary["speech_retries"] == summary["speech_fallbacks"] == 0
    assert "speech tried again 0 times" in out
    # The caller's model was asked after the questions, kept to the fixed lines, and said none.
    assert summary["caller_model"]["asked"] > 0 and summary["caller_model"]["lines_added"] == 0
    assert not any(line["generated"] for c in data["calls"] for line in c["lines"])

    # Every call was recorded in a folder named after the results file; only the two asked for
    # went over their replay fixtures.
    run_folder = tmp_path / "recordings" / path.stem
    assert sorted(p.name for p in run_folder.iterdir()) == sorted(CHOSEN)
    assert booking["recorded"] == (run_folder / booking["id"]).as_posix()
    assert sorted(p.name for p in (tmp_path / "recorded").iterdir()) == CHOSEN[:2]
    # Nothing written keeps an identifier of the account: not the results, not the manifest,
    # not the recorded calls, though every provider stream carried them.
    written = [p for p in tmp_path.rglob("*") if p.suffix in (".json", ".jsonl")]
    assert len(written) == 1 + 1 + 4 * 4 + 2 * 4
    for path in written:
        text = path.read_text()
        for identifier in IDENTIFIERS:
            assert identifier not in text, (identifier, path)
    folder = tmp_path / "recorded" / "book-basic-service-thursday"
    for name in ("listen.jsonl", "claude.jsonl", "speak.jsonl"):
        assert REMOVED in (folder / name).read_text(), name


def test_a_recorded_call_replays_stream_by_stream_and_as_a_whole(
    scripts: list[CallScript],
    business: Business,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chosen = pick_scripts(scripts, ["book-basic-service-thursday"])
    code, out, deepgram, _ = run(scripts, chosen, business, tmp_path, monkeypatch)
    assert code == 0, out
    recorded = read_recorded_call(tmp_path / "recorded" / "book-basic-service-thursday")

    # The caller's audio rebuilt from eval/audio is exactly what speech-to-text was sent.
    audio = caller_audio(recorded, tmp_path / "audio")
    assert audio == bytes(deepgram.ears[0].audio)
    # Deepgram's messages give the same turns, and only as that audio arrives.
    lines = [t.caller for t in chosen[0].turns]
    assert heard_turns(recorded) == recorded.call["heard"] == lines
    assert replay_listen(recorded, audio) == lines
    # Claude's recorded streams read the same through the real SDK and the adapter.
    replayed = replay_claude(recorded, business)
    assert len(replayed) == 6 and all(now == then for now, then, _ in replayed)
    assert [stop for *_, stop in replayed].count("tool_use") == 2
    # Aura's recorded messages give each sentence the same audio through the real client.
    spoken = replay_speak(recorded)
    assert spoken and all(now == then > 0 for now, then in spoken)
    # And the whole call again, through the browser socket, to the same booking.
    assert can_replay_whole(recorded)
    ended = replay_whole(recorded, chosen[0], business, tmp_path / "audio", tmp_path)
    assert ended["outcome"] == recorded.call["outcome"] == "booked"


def test_the_deepgram_cap_stops_the_run_before_it_passes(
    scripts: list[CallScript],
    business: Business,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chosen = pick_scripts(scripts, ["book-basic-service-thursday", "handover-asks-for-person"])
    code, out, _, path = run(scripts, chosen, business, tmp_path, monkeypatch, max_deepgram=0.001)
    data = json.loads(path.read_text())
    assert code == 1
    assert data["stopped"].startswith("stopped before a deepgram request")
    assert data["calls"] == []  # the call it stopped in isn't scored
    assert data["spend"]["spent_usd"]["deepgram"] <= 0.001
    assert "stopped early" in out


class CtrlC(Deepgram):
    """Deepgram, until the second call opens its speech-to-text: Ctrl+C there."""

    def connect(self) -> Callable[[str, Mapping[str, str]], Any]:
        inner = super().connect()

        async def connect(url: str, headers: Mapping[str, str]) -> Any:
            if "/v1/listen" in url and self.ears:
                raise KeyboardInterrupt
            return await inner(url, headers)

        return connect


def test_ctrl_c_stops_the_run_cleanly_and_keeps_the_calls_it_finished(
    scripts: list[CallScript],
    business: Business,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    chosen = pick_scripts(scripts, ["handover-asks-for-person", "book-basic-service-thursday"])
    code, out, _, path = run(
        scripts, chosen, business, tmp_path, monkeypatch, deepgram=CtrlC(chosen, BROWSER)
    )
    data = json.loads(path.read_text())
    assert code == 130
    assert data["stopped"] == "interrupted (Ctrl+C) after 1 call of 2"
    assert [c["id"] for c in data["calls"]] == [chosen[0].id]  # the call it was in isn't scored
    assert "stopped early: interrupted (Ctrl+C) after 1 call of 2" in out
    err = capsys.readouterr().err
    assert err == "callbook: stopped: interrupted (Ctrl+C) after 1 call of 2\n"


def test_without_yes_only_the_estimate_is_printed(
    scripts: list[CallScript], business: Business, tmp_path: Path
) -> None:
    make_audio(scripts, tmp_path / "audio")
    out = io.StringIO()
    chosen = pick_scripts(scripts, CHOSEN)
    settings = Settings(db_path=tmp_path / "log.db")
    code = run_voice_eval(
        chosen,
        settings,
        business,
        out,
        yes=False,
        options=VoiceRunOptions(audio=tmp_path / "audio"),
        results=tmp_path / "results",
    )
    text = out.getvalue()
    assert code == 0 and "nothing was sent" in text
    assert "Claude (claude-haiku-5-5)" in text and "Deepgram: about" in text
    assert "hard cap $2.00 (--max-deepgram)" in text
    # Three of the four calls have caller facts: a line of the caller's own expected in each.
    assert "about 3 lines of its own expected (at most 4 a call, and 2 more once" in text
    assert "about 90 characters of lines the caller's model adds" in text
    assert "records every call's provider streams in" in text
    assert not (tmp_path / "results").exists() and not (tmp_path / "log.db").exists()


def test_missing_caller_audio_is_reported_before_anything_is_sent(
    scripts: list[CallScript], business: Business, tmp_path: Path
) -> None:
    out = io.StringIO()
    code = run_voice_eval(
        pick_scripts(scripts, ["handover-asks-for-person"]),
        Settings(db_path=tmp_path / "log.db"),
        business,
        out,
        yes=True,
        options=VoiceRunOptions(audio=tmp_path / "nowhere"),
    )
    assert code == 2 and "run `callbook voices --yes` first" in out.getvalue()


def test_the_callers_model_answers_by_voice_and_its_line_is_recorded(
    business: Business, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = parse_script(SPELL, business, source="spell")
    first, last = (t.caller for t in script.turns)
    claude = Recorded(
        [
            Streamed([("text", "Sure. How do you spell your surname?")]),
            Streamed(
                [("text", "Thanks. Thursday at ten for Zoe Pedal, P-E-D-A-L. Shall I book it?")]
            ),
            Streamed([("tool_use", ("toolu_1", BOOK.name, BOOK.input))], stop_reason="tool_use"),
            Streamed([("text", "Booked.")]),
        ],
        message_id=message_id,
    )
    caller = Recorded(
        [Streamed([("text", "<say>P-E-D-A-L.</say>")]), *keeps_to_the_lines().responses]
    )
    code, out, deepgram, path = run(
        [script],
        [script],
        business,
        tmp_path,
        monkeypatch,
        caller=caller,
        claude=claude,
        heard=[first, "P-E-D-A-L.", last],
        record=(script.id,),
    )
    assert code == 0, out
    [call] = json.loads(path.read_text())["calls"]
    assert call["outcome"] == "booked" and call["passed"]
    assert [(line["said"], line["generated"]) for line in call["lines"]] == [
        (first, False),
        ("P-E-D-A-L, Pedal.", True),  # a line that ends in a spelling gets the word too
        (last, False),
    ]
    assert all(line["wait_ms"] > 0 for line in call["lines"])
    # The line of the caller's own was started while the question played, and timed.
    [made] = [line for line in call["lines"] if line["generated"]]
    assert made["made_ms"] >= 0 and made["late_ms"] >= 0
    assert made["made_ms"] == pytest.approx(made["model_ms"] + made["speech_ms"], abs=0.2)
    assert all(line["made_ms"] is None for line in call["lines"] if not line["generated"])
    assert call["caller_problems"] == []
    model = call["caller_model"]
    assert model["asked"] == len(caller.bodies) == 2 and model["lines_added"] == 1
    assert model["speech_characters"] == len("P-E-D-A-L, Pedal.")
    assert model["speech_cost_usd"] > 0
    # The receptionist heard the spelling as a turn of its own, and booked under it. A turn that
    # ends in a letter waits for UtteranceEnd, in case more letters follow.
    assert [t["heard"] for t in call["turns"]] == [first, "P-E-D-A-L.", last]
    assert [t["by"] for t in call["turns"]] == ["speech_final", "utterance_end", "speech_final"]
    assert "<caller_facts>" in caller.bodies[0]["messages"][0]["content"]
    assert len(claude.bodies) == 4  # the caller's model went through its own client
    assert "Aura spoke them at run time, 17 characters" in out

    # The recording keeps the added line's audio, so the caller's stream rebuilds exactly and
    # the whole call replays to the same booking.
    folder = tmp_path / "recorded" / script.id
    recorded = read_recorded_call(folder)
    added = [line for line in recorded.call["caller"]["lines"] if line.get("generated")]
    assert added == [
        {
            "turn": None,
            "at_bytes": added[0]["at_bytes"],
            "generated": True,
            "said": "P-E-D-A-L, Pedal.",
            "audio": "caller-added-1.wav",
        }
    ]
    assert (folder / "caller-added-1.wav").exists()
    audio = caller_audio(recorded, tmp_path / "audio")
    assert audio == bytes(deepgram.ears[0].audio)
    assert can_replay_whole(recorded)
    ended = replay_whole(recorded, script, business, tmp_path / "audio", tmp_path)
    assert ended["outcome"] == "booked"


READ_BACK = "Thanks. Thursday at ten for Zoe Pedal, P-E-D-A-L. Shall I book it?"


def asked_after_the_script(
    business: Business,
) -> tuple[CallScript, Recorded, Recorded, list[str]]:
    """A caller with one fixed line, so the spelling and then the read-back at the end are
    answered by the caller's model with no fixed line left, as in four of the calls on 12
    December. Returns the script, the receptionist, the caller's model and what is heard."""
    turns = cast(list[dict[str, str]], SPELL["turns"])
    script = parse_script({**SPELL, "turns": turns[:1]}, business, source="spell")
    [first] = (t.caller for t in script.turns)
    claude = Recorded(
        [
            Streamed([("text", "Sure. How do you spell your surname?")]),
            Streamed([("text", READ_BACK)]),
            Streamed([("tool_use", ("toolu_1", BOOK.name, BOOK.input))], stop_reason="tool_use"),
            Streamed([("text", "Booked.")]),
        ],
        message_id=message_id,
    )
    caller = Recorded(
        [
            Streamed([("text", "<say>P-E-D-A-L.</say>")]),
            Streamed([("text", "<say>Yes, please.</say>")]),
            *keeps_to_the_lines().responses,
        ]
    )
    return script, claude, caller, [first, "P-E-D-A-L.", "Yes, please."]


@pytest.mark.parametrize("share", [0.5, 1.0], ids=["audio stops partway", "no end mark"])
def test_a_read_back_that_stalls_at_the_end_is_answered_once_it_goes_quiet(
    share: float, business: Business, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 12 December, third run: the read-back's audio stalled (book-basic-service-thursday), or
    # was said twice (book-wont-fit-before-closing), its end mark never came, and the caller
    # waited 45 s and gave up on it, though the receptionist was right.
    script, claude, caller, heard = asked_after_the_script(business)
    deepgram = Deepgram([script], BROWSER, stall="Shall I book it?", share=share)
    code, out, deepgram, path = run(
        [script],
        [script],
        business,
        tmp_path,
        monkeypatch,
        caller=caller,
        claude=claude,
        heard=heard,
        record=(),
        deepgram=deepgram,
    )
    assert code == 0, out
    [call] = json.loads(path.read_text())["calls"]
    assert call["outcome"] == "booked" and call["passed"]
    assert [line["said"] for line in call["lines"]] == [heard[0], "P-E-D-A-L, Pedal.", heard[2]]
    assert not call["caller_gave_up"] and call["caller_problems"] == []
    # The read-back stalled, and the caller answered it once it went quiet, well before the
    # session's 5 s with no audio would have tried it again: the answer cut it off.
    assert [m.stalled for m in deepgram.mouths] == [[READ_BACK.removeprefix("Thanks. ")]]
    assert call["speech_retries"] == 0 and call["barge_ins"] == 1
    # And the results say so, beside the call and in the run's summary.
    assert call["harness"]["gone_quiet"] == 1 and call["harness"]["own_lines_late"] == 0
    assert json.loads(path.read_text())["summary"]["harness"]["gone_quiet"] == 1
    assert "1 reply went quiet before the end mark and counted as finished" in out
    assert call["transcript"][-3:] == [
        "caller: Yes, please.",
        f"tool: book_appointment {json.dumps(BOOK.input)} -> ok",
        "receptionist: Booked.",
    ]


def test_a_late_line_of_their_own_at_the_final_question_is_waited_for(
    business: Business, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 12 December, third run: lines of the caller's own were often still at Aura after 6.5 s.
    # With no fixed line left, the caller waits for theirs and says it, not hang up on the
    # question.
    script, claude, caller, heard = asked_after_the_script(business)
    synthesize, _ = tone_voice(slow={"Yes, please.": 0.4})
    code, out, deepgram, path = run(
        [script],
        [script],
        business,
        tmp_path,
        monkeypatch,
        caller=caller,
        claude=claude,
        heard=heard,
        record=(),
        synthesize=synthesize,
        own_line_seconds=0.05,
    )
    assert code == 0, out
    [call] = json.loads(path.read_text())["calls"]
    assert call["outcome"] == "booked" and call["passed"]
    assert [line["said"] for line in call["lines"]] == [heard[0], "P-E-D-A-L, Pedal.", heard[2]]
    late = call["lines"][2]
    assert late["generated"] and late["late_ms"] > 50 and late["speech_ms"] >= 400
    [problem] = call["caller_problems"]
    assert problem.startswith("a line of the caller's own was ready only ")
    assert problem.endswith("with no fixed line left, the caller waited for it")
    assert not call["caller_gave_up"]
    assert call["harness"]["own_lines_waited"] == 1 and call["harness"]["gone_quiet"] == 0
