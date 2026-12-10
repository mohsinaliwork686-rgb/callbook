from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import pytest

from callbook.brain import Conversation
from callbook.business import Business
from callbook.calls import CallLog
from callbook.chat import TerminalPrinter, converse
from callbook.cli import main
from callbook.clock import FixedClock
from callbook.config import Settings, SettingsError
from callbook.llm import ScriptedLLM, ScriptedReply, ToolCall
from callbook.store import BookingStore


def test_chat_fake_plays_the_demo_and_logs_it(
    db_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--db", str(db_path), "chat", "--fake"]) == 0
    out = capsys.readouterr().out
    assert "receptionist> Thanks for calling Quillbrook Cycles." in out
    assert "caller> Half nine, please." in out
    assert '    [book_appointment {"service": "full-service"' in out
    assert "booked, the end state matches the script]" in out

    assert main(["--db", str(db_path), "calls"]) == 0
    listing = capsys.readouterr().out
    call_id = listing.split()[0]
    assert "booked" in listing and len(call_id) == 12

    assert main(["--db", str(db_path), "show", call_id[:5]]) == 0
    shown = capsys.readouterr().out
    assert f"call {call_id}  text" in shown and "outcome: booked" in shown
    assert "tool          book_appointment" in shown


def test_the_fake_demo_is_the_same_every_time(
    db_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for _ in range(3):  # a fresh diary each run, so the slot is never already taken
        assert main(["--db", str(db_path), "chat", "--fake"]) == 0
    assert capsys.readouterr().out.count("the end state matches the script") == 3


def test_show_an_unknown_call(db_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(db_path), "show", "nope"]) == 1
    assert "No call 'nope'" in capsys.readouterr().err


def test_calls_with_none_yet(db_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(db_path), "calls"]) == 0
    assert capsys.readouterr().out.strip() == "No calls yet."


def test_chat_without_credentials_says_what_is_missing(
    db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert main(["--db", str(db_path), "chat"]) == 2
    err = capsys.readouterr().err
    assert "needs ANTHROPIC_API_KEY" in err and "callbook chat --fake" in err


def test_a_bad_setting_is_reported(
    db_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CALLBOOK_EFFORT", "max")
    assert main(["--db", str(db_path), "calls"]) == 2
    assert "CALLBOOK_EFFORT must be one of low, medium, high" in capsys.readouterr().err


def test_a_missing_script_file_is_reported(
    db_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--db", str(db_path), "chat", "--fake", str(tmp_path / "nope.json")]) == 2
    assert "nope.json" in capsys.readouterr().err


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "chat" in capsys.readouterr().out


def test_settings_come_from_the_environment() -> None:
    assert Settings.from_env({}) == Settings()
    settings = Settings.from_env(
        {
            "CALLBOOK_DB": "/tmp/x.db",
            "CALLBOOK_EFFORT": "Medium",
            "CALLBOOK_THINKING": "disabled",
            "CALLBOOK_MODEL": "claude-haiku-5-5",
            "CALLBOOK_BUSINESS": "",
        }
    )
    assert settings.db_path == Path("/tmp/x.db") and settings.effort == "medium"
    assert settings.thinking == "disabled" and settings.business_path is None
    with pytest.raises(SettingsError, match="CALLBOOK_THINKING"):
        Settings.from_env({"CALLBOOK_THINKING": "sometimes"})


def test_typed_chat_streams_replies_and_stops_on_a_hand_over(
    db_path: Path, business: Business, clock: FixedClock
) -> None:
    transfer = ToolCall("transfer_to_person", {"reason": "asked for a person", "summary": "x"})
    llm = ScriptedLLM.of(
        [
            ScriptedReply("We're open until six today."),
            ScriptedReply(tool_calls=(transfer,)),
            ScriptedReply("Putting you through now."),
        ]
    )
    conversation = Conversation(
        business=business,
        store=BookingStore(db_path, business, clock),
        llm=llm,
        recorder=CallLog(db_path, clock).start("text"),
        clock=clock,
    )
    lines = iter(["When do you close?", "Can I talk to a person?", "never read"])

    async def read_line() -> str | None:
        return next(lines)

    out = io.StringIO()
    asyncio.run(converse(conversation, TerminalPrinter(out), read_line))
    text = out.getvalue()
    assert "receptionist> We're open until six today.\n" in text
    assert "    [transfer_to_person" in text
    assert "    [putting the call through to the workshop desk on 01632 960141" in text
    assert next(lines) == "never read"


def test_typed_chat_ends_on_an_empty_line(
    db_path: Path, business: Business, clock: FixedClock
) -> None:
    conversation = Conversation(
        business=business,
        store=BookingStore(db_path, business, clock),
        llm=ScriptedLLM.of([]),
        recorder=CallLog(db_path, clock).start("text"),
        clock=clock,
    )

    async def read_line() -> str | None:
        return ""

    asyncio.run(converse(conversation, TerminalPrinter(io.StringIO()), read_line))
    assert conversation.finish() == "answered"


def test_voice_and_web_settings_come_from_the_environment() -> None:
    settings = Settings.from_env(
        {
            "DEEPGRAM_API_KEY": "dg-secret",
            "CALLBOOK_DEMO_TOKEN": "demo-secret",
            "TWILIO_AUTH_TOKEN": "tw-secret",
            "CALLBOOK_ENDPOINTING_MS": "500",
            "CALLBOOK_CALLS_PER_HOUR": "5",
            "CALLBOOK_PUBLIC_URL": "https://callbook.example/",
        }
    )
    assert settings.deepgram_api_key == "dg-secret" and settings.endpointing_ms == 500
    assert settings.calls_per_hour == 5 and settings.public_url == "https://callbook.example"
    shown = repr(settings)
    assert "secret" not in shown  # keys and tokens never end up in a log line


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"CALLBOOK_ENDPOINTING_MS": "soon"}, "CALLBOOK_ENDPOINTING_MS must be a whole number"),
        ({"CALLBOOK_UTTERANCE_END_MS": "500"}, "between 1,000 and 5,000"),
        ({"CALLBOOK_PUBLIC_URL": "http://insecure.example"}, "must start with https://"),
    ],
)
def test_bad_voice_and_web_settings_are_refused(env: dict[str, str], message: str) -> None:
    with pytest.raises(SettingsError, match=message):
        Settings.from_env(env)


def test_eval_fake_runs_every_scripted_call(
    db_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = Path(__file__).resolve().parents[1] / "eval" / "calls"
    assert main(["--db", str(db_path), "eval", "--fake", str(calls)]) == 0
    out = capsys.readouterr().out
    assert "30 of 30 scripted calls reached the expected end state" in out
    assert out.count("\npass  ") + out.startswith("pass  ") == 30
    assert main(["--db", str(db_path), "calls", "--limit", "100"]) == 0
    assert capsys.readouterr().out.count("\n") >= 29


def test_eval_reports_a_failing_call_and_exits_nonzero(
    db_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    demo = json.loads(
        (Path(__file__).resolve().parents[1] / "src/callbook/data/demo_call.json").read_text()
    )
    demo["expect"]["outcome"] = "cancelled"
    (tmp_path / "wrong.json").write_text(json.dumps(demo))
    assert main(["--db", str(db_path), "eval", "--fake", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "expected outcome 'cancelled', got 'booked'" in out
    assert "0 of 1 scripted calls" in out


def test_eval_on_an_empty_folder_says_so(
    db_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--db", str(db_path), "eval", "--fake", str(tmp_path)]) == 2
    assert "no scripted calls" in capsys.readouterr().err


def test_eval_with_claude_prints_the_estimate_and_needs_yes_and_a_key(
    db_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    calls = Path(__file__).resolve().parents[1] / "eval" / "calls"
    assert main(["--db", str(db_path), "eval", str(calls)]) == 0
    out = capsys.readouterr().out
    assert "text eval: 30 scripted calls" in out and "nothing was sent" in out
    assert "hard cap $0.50 (--max-claude)" in out
    assert main(["--db", str(db_path), "eval", "--yes", str(calls)]) == 2
    assert "callbook eval" in capsys.readouterr().err


def test_eval_picks_calls_by_id_and_refuses_unknown_ones(
    db_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = Path(__file__).resolve().parents[1] / "eval" / "calls"
    args = ["--db", str(db_path), "eval", "--fake", str(calls)]
    assert main([*args, "--only", "silence", "--only", "spam-robocall"]) == 0
    assert "2 of 2 scripted calls" in capsys.readouterr().out
    assert main([*args, "--only", "no-such-call"]) == 2
    assert "no scripted call called no-such-call" in capsys.readouterr().err


def test_the_voice_run_isnt_faked(db_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(db_path), "eval", "--voice", "--fake"]) == 2
    assert "callbook serve --fake" in capsys.readouterr().err


def test_voices_and_the_voice_run_print_estimates_without_yes(
    db_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    audio = tmp_path / "audio"
    assert main(["--db", str(db_path), "voices", "--out", str(audio)]) == 0
    out = capsys.readouterr().out
    assert "caller voices: 73 lines, 146 to generate" in out and "nothing was sent" in out
    assert not audio.exists()
    assert main(["--db", str(db_path), "eval", "--voice", "--audio", str(audio)]) == 2
    out = capsys.readouterr().out
    assert "voice eval: 30 scripted calls" in out and "callbook voices --yes" in out


def test_results_with_none_yet_says_where_they_come_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["results", "--folder", str(tmp_path)]) == 1
    assert "callbook eval --yes" in capsys.readouterr().err
