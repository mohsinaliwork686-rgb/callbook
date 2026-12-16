"""The results files and the numbers `callbook results` prints from them."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from callbook.business import Business
from callbook.cli import main
from callbook.results import (
    describe_run,
    expected_text,
    latest_results,
    markdown,
    percentile,
    results_name,
    spread,
    summarise,
    write_results,
)
from callbook.scripts import load_scripts
from callbook.scrub import REMOVED

CALLS = Path(__file__).resolve().parents[1] / "eval" / "calls"


def test_percentiles_are_linear_between_the_nearest_values() -> None:
    values = [100.0, 200.0, 300.0, 400.0, 1000.0]
    assert percentile(values, 50) == 300.0
    assert percentile(values, 90) == pytest.approx(760.0)  # 400 + 0.6 of the way to 1000
    assert percentile([5.0], 90) == 5.0 and percentile([], 50) is None
    assert spread([None, 100.0, 300.0]) == {"n": 2, "p50": 200.0, "p90": 280.0, "max": 300.0}


def test_names_say_the_kind_the_day_the_settings_and_a_sample() -> None:
    day = date(2026, 12, 10)
    assert results_name("text", day) == "text-2026-12-10.json"
    assert results_name("voice-phone", day, variant=["endpointing-500"], sample=True) == (
        "voice-phone-2026-12-10-endpointing-500-sample.json"
    )


def test_the_expected_end_state_in_one_line(business: Business) -> None:
    scripts = {s.id: s for s in load_scripts(CALLS, business)}
    assert expected_text(scripts["book-basic-service-thursday"].expect) == (
        "booked; booking basic-service 2026-12-10 10:00 Tom Cassette 07700900201"
    )
    assert expected_text(scripts["not-covered-stock"].expect) == "message or handover"
    assert expected_text(scripts["handover-asks-for-person"].expect) == (
        "handover; hand-over for 'asked for a person'"
    )


def call(id: str, category: str, passed: bool, cost: float, **extra: Any) -> dict[str, Any]:
    return {
        "id": id,
        "category": category,
        "outcome": "booked" if passed else "answered",
        "passed": passed,
        "problems": [] if passed else ["expected booking not found: basic-service ..."],
        "model_calls": 3,
        "tokens": {"input": 900, "cache_read": 9000, "cache_write": 3000, "output": 300},
        "cost_usd": {
            "claude": cost,
            "speech": extra.pop("speech", 0.0),
            "total": cost + extra.get("speech_total", 0.0),
        },
        **extra,
    }


def text_run() -> dict[str, Any]:
    calls = [
        call("a", "booking", True, 0.001, first_text_ms=[500.0, 700.0]),
        call("b", "booking", False, 0.003, first_text_ms=[900.0]),
        call("c", "answered", True, 0.002, first_text_ms=[400.0]),
    ]
    return {
        "kind": "text",
        "channel": None,
        "measured": "2026-12-10",
        "variant": [],
        "sample": False,
        "settings": {"model": "claude-haiku-5-5", "effort": "low", "thinking": "adaptive"},
        "spend": {"spent_usd": {"claude": 0.006}},
        "stopped": None,
        "calls": calls,
        "summary": summarise(calls, voice=False),
    }


def voice_run() -> dict[str, Any]:
    turns = [
        {
            "by": "speech_final",
            "first_text_ms": 400.0,
            "first_sentence_ms": 500.0,
            "first_audio_ms": 700.0,
        },
        {
            "by": "speech_final",
            "first_text_ms": 600.0,
            "first_sentence_ms": 800.0,
            "first_audio_ms": 1100.0,
        },
    ]
    calls = [
        {
            **call("a", "booking", True, 0.002, speech=0.02, speech_total=0.02),
            "turns": turns,
            "lines": [{"wait_ms": 1000.0}, {"wait_ms": 1500.0}],
            "stt_seconds": 40.0,
            "tts_characters": 600,
            "barge_ins": 1,
        }
    ]
    return {
        **text_run(),
        "kind": "voice",
        "channel": "browser",
        "settings": {
            "model": "claude-haiku-5-5",
            "effort": "low",
            "thinking": "adaptive",
            "stt_model": "nova-3",
            "tts_voice": "aura-2-thalia-en",
            "endpointing_ms": 300,
            "utterance_end_ms": 1000,
        },
        "calls": calls,
        "summary": summarise(calls, voice=True),
    }


def test_a_text_summary_is_worked_out_from_its_calls() -> None:
    s = text_run()["summary"]
    assert (s["passed"], s["calls"]) == (2, 3)
    assert s["by_category"] == {
        "booking": {"passed": 1, "calls": 2},
        "answered": {"passed": 1, "calls": 1},
    }
    assert s["cost_per_call_usd"] == {
        "n": 3,
        "median": 0.002,
        "mean": 0.002,
        "max": 0.003,
        "total": 0.006,
    }
    assert s["first_text_ms"]["n"] == 4 and s["first_text_ms"]["p50"] == 600.0


def test_a_voice_summary_has_the_time_to_first_sound_and_the_callers_wait() -> None:
    s = voice_run()["summary"]
    assert s["time_to_first_sound_ms"] == {"n": 2, "p50": 900.0, "p90": 1060.0, "max": 1100.0}
    assert s["caller_wait_ms"]["p50"] == 1250.0
    assert s["first_text_ms"]["p50"] == 500.0 and s["first_sentence_ms"]["p50"] == 650.0
    assert (s["lines_said"], s["turns_heard"], s["barge_ins"]) == (2, 2, 1)
    assert s["speech_per_call_usd"]["median"] == 0.02


def test_the_printed_numbers() -> None:
    text = "\n".join(describe_run(text_run()))
    assert "right end state: 2 of 3" in text and "booking 1/2, answered 1/1" in text
    assert "failed: b (got answered)" in text
    assert "cost per call: median $0.0020, highest $0.0030; all 3 calls $0.0060" in text
    assert "time to first text: median 0.60 s, 90th percentile 0.84 s" in text
    voice = "\n".join(describe_run(voice_run()))
    assert "voice, browser format" in voice and "endpointing 300 ms" in voice
    assert "time to first sound (from the caller finishing" in voice
    assert "median 0.90 s, 90th percentile 1.06 s, slowest 1.10 s (2 turns)" in voice
    assert "2 lines said, heard as 2 turns; 1 barge-ins" in voice


def test_what_the_line_did_is_counted_and_shown_beside_a_failure() -> None:
    # 12 December, third run: three calls failed on a slow connection, with nothing in the
    # results to tell them from the receptionist's failures.
    run = voice_run()
    slow = {"slow_audio": 3, "gone_quiet": 1, "own_lines_late": 1, "own_lines_waited": 0}
    stalled = {**run["calls"][0], "id": "b", "passed": False, "outcome": "answered"}
    calls = [{**run["calls"][0], "harness": dict.fromkeys(slow, 0)}, {**stalled, "harness": slow}]
    calls[0]["harness"]["slow_audio"] = 1
    run.update(calls=calls, summary=summarise(calls, voice=True))
    assert run["summary"]["harness"] == {**slow, "slow_audio": 4}
    text = "\n".join(describe_run(run))
    assert (
        "      on the line: audio slower than it plays in 3 replies; 1 reply went quiet before "
        "the end mark and counted as finished; 1 line of the caller's own late (the fixed line "
        "went)"
    ) in text
    assert "  the line, as the test caller met it: audio slower than it plays in 4 replies" in text
    # A run with nothing on the line says so; one from before these were counted says nothing.
    quiet = voice_run()
    assert "the line, as the test caller met it: nothing slow or stalled" in "\n".join(
        describe_run(quiet)
    )
    del quiet["summary"]["harness"]
    assert "the line, as the test caller met it" not in "\n".join(describe_run(quiet))


def test_the_readme_tables() -> None:
    table = "\n".join(markdown(voice_run()))
    assert "| **all** | **1 of 1** |" in table
    assert "| caller finished → first sound | 0.90 s | 1.06 s | 1.10 s | 2 |" in table
    assert "| caller's last word → first sound | 1.25 s |" in table
    assert "| caller's words → first text |" in "\n".join(markdown(text_run()))


def test_a_results_file_is_scrubbed_and_the_newest_full_run_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    older, newer = text_run(), text_run()
    older["measured"] = "2026-12-09"
    older["calls"][0]["transcript"] = ["error: 529 (request_id: req_011CTn3pLwG9xYzAbC)"]
    assert write_results(tmp_path / "text-2026-12-09.json", older) == 1
    assert REMOVED in (tmp_path / "text-2026-12-09.json").read_text()
    write_results(tmp_path / "text-2026-12-10.json", newer)
    write_results(tmp_path / "text-2026-12-10-sample.json", {**newer, "sample": True})
    write_results(tmp_path / "voice-2026-12-10.json", voice_run())
    (tmp_path / "notes.json").write_text(json.dumps({"not": "a results file"}))
    assert latest_results(tmp_path) == [
        tmp_path / "text-2026-12-10.json",
        tmp_path / "voice-2026-12-10.json",
    ]
    assert main(["results", "--folder", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "measured 2026-12-10" in out and "2026-12-09" not in out and "voice, browser" in out
    assert main(["results", "--markdown", str(tmp_path / "text-2026-12-09.json")]) == 0
    assert "#### Text mode, claude-haiku-5-5, measured 2026-12-09" in capsys.readouterr().out
