"""The text-mode measured run against Claude, through the real SDK over a mock transport: the
estimate, `--yes`, the cap, and the results file."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from callbook.business import Business
from callbook.caller_brain import needs_answer
from callbook.config import Settings
from callbook.evals import claude_estimate, run_text_eval, variant
from callbook.llm import Usage
from callbook.prices import model_cost
from callbook.scripts import CallScript, load_scripts, pick_scripts
from callbook.scrub import REMOVED
from tests.claude_stream import Recorded, Streamed
from tests.voice_kit import ANTHROPIC_IDS, claude_for

CALLS = Path(__file__).resolve().parents[1] / "eval" / "calls"
TODAY = date(2026, 12, 10)


@pytest.fixture
def scripts(business: Business) -> list[CallScript]:
    return load_scripts(CALLS, business)


def run(
    chosen: list[CallScript],
    business: Business,
    tmp_path: Path,
    recorded: Recorded,
    *,
    settings: Settings | None = None,
    max_claude: float = 0.50,
) -> tuple[int, str]:
    out = io.StringIO()
    code = run_text_eval(
        chosen,
        settings or Settings(db_path=tmp_path / "log.db"),
        business,
        out,
        fake=False,
        yes=True,
        sample=True,
        max_claude=max_claude,
        results=tmp_path / "results",
        today=TODAY,
        client=recorded.client(),
    )
    return code, out.getvalue()


def test_a_text_run_writes_every_call_with_its_tokens_cost_and_timings(
    scripts: list[CallScript], business: Business, tmp_path: Path
) -> None:
    chosen = pick_scripts(scripts, ["question-sunday-hours", "handover-asks-for-person"])
    recorded = claude_for(chosen)
    code, out = run(chosen, business, tmp_path, recorded)
    assert code == 0, out
    data = json.loads((tmp_path / "results" / "text-2026-12-10-sample.json").read_text())
    assert data["kind"] == "text" and data["sample"] is True and data["stopped"] is None
    assert data["settings"] == {
        "model": "claude-haiku-5-5",
        "effort": "low",
        "thinking": "adaptive",
        "max_tokens": 2048,
    }
    sunday, handover = data["calls"]
    assert (sunday["outcome"], sunday["passed"], sunday["model_calls"]) == ("answered", True, 2)
    assert sunday["tokens"] == {"input": 824, "cache_read": 6000, "cache_write": 400, "output": 74}
    one = model_cost("claude-haiku-5-5", Usage(412, 37, 3000, 200))
    assert one is not None
    assert sunday["cost_usd"]["claude"] == pytest.approx(2 * one, abs=1e-6)
    assert len(sunday["first_text_ms"]) == 2
    assert sunday["transcript"][1] == "caller: Are you open this Sunday, and until when?"
    assert handover["outcome"] == "handover" and handover["expected"].startswith("handover")
    assert any(line.startswith("tool: transfer_to_person") for line in handover["transcript"])
    summary = data["summary"]
    assert summary["passed"] == summary["calls"] == 2 and summary["model_calls"] == 4
    assert summary["first_text_ms"]["n"] == 3
    # The meter counted what the call log priced, call by call.
    assert data["spend"]["spent_usd"]["claude"] == pytest.approx(4 * one, abs=1e-6)
    assert len(recorded.bodies) == 4
    assert "right end state: 2 of 2" in out and "text-2026-12-10-sample.json" in out


def test_the_cap_stops_the_run_before_a_call_that_could_pass_it(
    scripts: list[CallScript], business: Business, tmp_path: Path
) -> None:
    chosen = pick_scripts(scripts, ["question-sunday-hours"])
    recorded = claude_for(chosen)
    code, out = run(chosen, business, tmp_path, recorded, max_claude=0.0001)
    data = json.loads((tmp_path / "results" / "text-2026-12-10-sample.json").read_text())
    assert code == 1
    assert recorded.bodies == []  # nothing was sent
    assert data["calls"] == [] and data["stopped"].startswith("stopped before a claude request")
    assert "stopped early" in out


def test_an_api_error_fails_the_call_and_its_request_id_is_not_written(
    scripts: list[CallScript], business: Business, tmp_path: Path
) -> None:
    chosen = pick_scripts(scripts, ["question-sunday-hours"])
    error = {
        "type": "error",
        "error": {"type": "overloaded_error", "message": "Overloaded"},
        "request_id": ANTHROPIC_IDS[1],
    }
    recorded = Recorded([(529, error)], request_id=ANTHROPIC_IDS[1])
    code, out = run(chosen, business, tmp_path, recorded)
    path = tmp_path / "results" / "text-2026-12-10-sample.json"
    data = json.loads(path.read_text())
    assert code == 1
    [call] = data["calls"]
    assert not call["passed"] and "failed" in call["outcome"]
    [error_line] = [line for line in call["transcript"] if line.startswith("error:")]
    assert REMOVED in error_line
    assert ANTHROPIC_IDS[1] not in path.read_text()


def test_a_run_with_other_settings_says_so_in_its_name(
    scripts: list[CallScript], business: Business, tmp_path: Path
) -> None:
    chosen = pick_scripts(scripts, ["question-sunday-hours"])
    settings = Settings(db_path=tmp_path / "log.db", thinking="disabled")
    assert variant(settings, voice=False) == ["thinking-disabled"]
    code, _ = run(chosen, business, tmp_path, claude_for(chosen), settings=settings)
    assert code == 0
    name = "text-2026-12-10-thinking-disabled-sample.json"
    assert json.loads((tmp_path / "results" / name).read_text())["settings"]["thinking"] == (
        "disabled"
    )


def test_without_yes_nothing_is_sent(
    scripts: list[CallScript], business: Business, tmp_path: Path
) -> None:
    recorded = Recorded([Streamed([("text", "never sent")])])
    out = io.StringIO()
    code = run_text_eval(
        scripts,
        Settings(db_path=tmp_path / "log.db"),
        business,
        out,
        fake=False,
        yes=False,
        results=tmp_path / "results",
        client=recorded.client(),
    )
    assert code == 0 and recorded.bodies == [] and "nothing was sent" in out.getvalue()
    assert not (tmp_path / "results").exists()


def test_a_text_run_asks_the_callers_model_and_marks_what_it_added(
    scripts: list[CallScript], business: Business, tmp_path: Path
) -> None:
    chosen = pick_scripts(scripts, ["book-basic-service-thursday"])
    # The last answer forgot the tag: it counts as a failure, and the fixed line goes.
    answers = ["<say>NEXT</say>", "<say>NEXT</say>", "Nothing else is asked, so NEXT"]
    caller = Recorded([Streamed([("text", answer)]) for answer in answers])
    out = io.StringIO()
    code = run_text_eval(
        chosen,
        Settings(db_path=tmp_path / "log.db"),
        business,
        out,
        fake=False,
        yes=True,
        sample=True,
        results=tmp_path / "results",
        today=TODAY,
        client=claude_for(chosen).client(),
        caller_client=caller.client(),
    )
    assert code == 0, out.getvalue()
    data = json.loads((tmp_path / "results" / "text-2026-12-10-sample.json").read_text())
    [call] = data["calls"]
    # Asked after each reply with a question in it: the times, the read-back, anything else.
    assert call["caller_model"]["asked"] == len(caller.bodies) == 3
    assert call["caller_model"]["lines_added"] == 0 and call["caller_model"]["cost_usd"] > 0
    assert [line["generated"] for line in call["lines"]] == [False] * 4
    assert data["summary"]["caller_model"]["asked"] == 3
    # Its spend is on the same meter, but not in the call's own cost.
    meter = data["spend"]["spent_usd"]["claude"]
    assert meter == pytest.approx(call["cost_usd"]["claude"] + call["caller_model"]["cost_usd"])
    assert call["caller_model"]["failures"] == data["summary"]["caller_model"]["failures"] == 1
    assert call["caller_problems"] == [
        "the caller's model: no <say> tag in the caller model's answer: "
        "'Nothing else is asked, so NEXT'"
    ]
    assert (
        "the caller's model: asked 3 times, added 0 lines, 1 answer it couldn't use "
        "(the fixed line went)" in out.getvalue()
    )


def test_the_estimate_follows_the_scripts_and_errs_high(
    scripts: list[CallScript], business: Business
) -> None:
    est = claude_estimate(scripts, business)
    replies = sum(max(1, len(t.replies)) for s in scripts for t in s.turns if t.caller.strip())
    # A model call for each scripted reply, and one for each line the caller's model is expected
    # to add: one a call that has caller facts.
    with_facts = sum(1 for s in scripts if s.caller is not None)
    assert replies == 120 and with_facts == est.added_lines == 28
    assert est.model_calls == replies + with_facts
    # Every prompt is the system prompt and the tools at least: a few thousand tokens.
    assert est.input_tokens > est.model_calls * 3000
    assert 0 < est.cost < est.uncached_cost < est.worst_cost
    # The caller's model is asked after the replies that ask something, and costs little: its
    # prompt is short and has no tools.
    asking = sum(
        1
        for s in scripts
        if s.caller is not None
        for n, t in enumerate(s.turns)
        if t.caller.strip()
        and needs_answer(" ".join(r.text for r in t.replies))
        and not (n + 1 < len(s.turns) and not s.turns[n + 1].caller.strip())
    )
    assert est.caller_calls == asking + with_facts
    assert 0 < est.caller_cost < est.cost / 3
    bare = claude_estimate([replace(s, caller=None) for s in scripts], business)
    assert bare.model_calls == replies and bare.caller_calls == 0
    assert bare.worst_cost < 2.0 < est.worst_cost  # the lines it may add make the worst case
