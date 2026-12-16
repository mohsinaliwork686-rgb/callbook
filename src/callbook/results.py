"""The measured runs' results files, and the numbers the README quotes from them.

`callbook eval --yes` writes eval/results/text-<date>.json and `callbook eval --voice --yes`
writes eval/results/voice-<date>.json (voice-phone-<date>.json for the phone format). A run with
settings other than the defaults says so in its name (text-<date>-thinking-disabled.json), and a
run of only some calls is a sample (text-<date>-sample.json), which `callbook results` leaves out.

Each file has the settings, the estimate, what the spend meter counted, every call (its expected
and actual end state, the problems, tokens, cost, timings and transcript) and a summary. Every
number in the summary is worked out from the calls in the same file. Files are scrubbed
(scrub.py) as they are written. A voice call also counts what the test caller's side met on the
line (`HARNESS`), so a call that failed on a slow or stalled connection says so, and isn't read
as the receptionist's failure alone.

Percentiles are linear between the two nearest values (numpy's default), over every turn of
every call."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from callbook.calls import CallRecord
from callbook.scripts import Expectation
from callbook.scrub import scrub

RESULTS = Path("eval/results")
SECONDS_STAGES = ("first_text", "first_sentence", "first_audio", "reply_played")
# What the test caller's side met on a voice call's line (caller.py), counted per call: replies
# whose audio came in slower than it plays, replies that went quiet before their end mark came
# and were taken as finished, and lines of the caller's own not ready in time (the fixed line
# went) or waited for, late, with no fixed line left.
HARNESS = ("slow_audio", "gone_quiet", "own_lines_late", "own_lines_waited")


# ---------------------------------------------------------------------------- numbers


def percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    at = (len(ordered) - 1) * p / 100
    low, high = math.floor(at), math.ceil(at)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def spread(values: Iterable[float | None]) -> dict[str, Any]:
    """Median, 90th percentile and the slowest, rounded to a tenth."""
    known = [float(v) for v in values if v is not None]

    def r(v: float | None) -> float | None:
        return None if v is None else round(v, 1)

    return {
        "n": len(known),
        "p50": r(percentile(known, 50)),
        "p90": r(percentile(known, 90)),
        "max": r(max(known)) if known else None,
    }


def money_spread(values: Iterable[float | None]) -> dict[str, Any]:
    known = [float(v) for v in values if v is not None]
    return {
        "n": len(known),
        "median": round(statistics.median(known), 6) if known else None,
        "mean": round(statistics.fmean(known), 6) if known else None,
        "max": round(max(known), 6) if known else None,
        "total": round(sum(known), 6),
    }


# ---------------------------------------------------------------------------- one call


def expected_text(expect: Expectation) -> str:
    """The end state a script expects, in one line."""
    parts = []
    if isinstance(expect.outcome, tuple):
        parts.append(" or ".join(expect.outcome))
    elif expect.outcome is not None:
        parts.append(expect.outcome)
    for booking in expect.bookings or ():
        parts.append(f"booking {booking.describe()}")
    if expect.cancelled:
        parts.append(f"{expect.cancelled} cancelled")
    if expect.messages:
        parts.append(f"{expect.messages} message{'s' if expect.messages > 1 else ''}")
    if isinstance(expect.handover, str):
        parts.append(f"hand-over for {expect.handover!r}")
    return "; ".join(parts)


def transcript(record: CallRecord, *, generated: Sequence[bool] = ()) -> list[str]:
    """The call, line by line. `generated` marks the caller's lines their model added, in the
    order the caller said them (text runs, where each line is one turn)."""
    lines = []
    said = 0
    for event in record.events:
        data = event.data
        if event.kind == "caller":
            added = said < len(generated) and generated[said]
            said += 1
            lines.append(f"caller{' (generated)' if added else ''}: {data['text']}")
        elif event.kind == "agent":
            cut = " [cut off]" if data.get("interrupted") else ""
            lines.append(f"receptionist: {data['text']}{cut}")
        elif event.kind == "tool":
            verdict = "ok" if data["ok"] else f"refused: {data['result'].get('error')}"
            args = json.dumps(data["arguments"], ensure_ascii=False)
            lines.append(f"tool: {data['name']} {args} -> {verdict}")
        elif event.kind == "handover":
            lines.append(f"hand-over to {data['to']} ({data['reason']}): {data['summary']}")
        elif event.kind == "error":
            lines.append(f"error: {data['message']}")
    return lines


def voice_turns(record: CallRecord) -> list[dict[str, Any]]:
    """Each caller turn of a voice call: how it ended, what was heard, and the stage times in
    milliseconds from the caller finishing (session.py)."""
    turns: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for event in record.events:
        name = event.data.get("name") if event.kind == "stage" else None
        if name == "caller_finished":
            current = {"by": event.data.get("by"), "heard": None}
            turns.append(current)
        elif current is not None and event.kind == "caller" and current["heard"] is None:
            current["heard"] = event.data["text"]
        elif current is not None and name in SECONDS_STAGES and "ms" in event.data:
            current.setdefault(f"{name}_ms", float(event.data["ms"]))
    return turns


def call_numbers(record: CallRecord) -> dict[str, Any]:
    """Tokens, costs and lengths from the call log."""
    t = record.totals
    seconds = max((e.t_ms for e in record.events), default=0.0) / 1000
    model, speech = t.model_cost, t.speech_cost
    return {
        "call_id": record.id,
        "seconds": round(seconds, 2),
        "model_calls": t.model_calls,
        "tool_calls": t.tool_calls,
        "tokens": {
            "input": t.usage.input_tokens,
            "cache_read": t.usage.cache_read_tokens,
            "cache_write": t.usage.cache_write_tokens,
            "output": t.usage.output_tokens,
        },
        "cost_usd": {
            "claude": None if model is None else round(model, 6),
            "speech": None if speech is None else round(speech, 6),
            "total": None if model is None or speech is None else round(model + speech, 6),
        },
        "stt_seconds": round(t.stt_seconds, 2),
        "tts_characters": t.tts_characters,
    }


# ---------------------------------------------------------------------------- the summary


def summarise(calls: Sequence[dict[str, Any]], *, voice: bool) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    for call in calls:
        tally = by_category.setdefault(call["category"], {"passed": 0, "calls": 0})
        tally["calls"] += 1
        tally["passed"] += bool(call["passed"])
    summary: dict[str, Any] = {
        "calls": len(calls),
        "passed": sum(1 for c in calls if c["passed"]),
        "by_category": by_category,
        "cost_per_call_usd": money_spread(c["cost_usd"]["total"] for c in calls),
        "claude_per_call_usd": money_spread(c["cost_usd"]["claude"] for c in calls),
        "model_calls": sum(c["model_calls"] for c in calls),
        "tokens": {
            k: sum(c["tokens"][k] for c in calls)
            for k in ("input", "cache_read", "cache_write", "output")
        },
        # The model playing the caller: not part of a call's cost, which is the receptionist's.
        "caller_model": {
            "asked": sum(c.get("caller_model", {}).get("asked", 0) for c in calls),
            "lines_added": sum(c.get("caller_model", {}).get("lines_added", 0) for c in calls),
            "failures": sum(c.get("caller_model", {}).get("failures", 0) for c in calls),
            "cost_usd": round(sum(c.get("caller_model", {}).get("cost_usd", 0) for c in calls), 6),
        },
    }
    if not voice:
        summary["first_text_ms"] = spread(ms for c in calls for ms in c["first_text_ms"])
        return summary
    turns = [t for c in calls for t in c["turns"]]
    summary["time_to_first_sound_ms"] = spread(t.get("first_audio_ms") for t in turns)
    summary["caller_wait_ms"] = spread(line.get("wait_ms") for c in calls for line in c["lines"])
    for stage in ("first_text", "first_sentence"):
        summary[f"{stage}_ms"] = spread(t.get(f"{stage}_ms") for t in turns)
    summary["speech_per_call_usd"] = money_spread(c["cost_usd"]["speech"] for c in calls)
    summary["stt_seconds"] = round(sum(c["stt_seconds"] for c in calls), 1)
    summary["tts_characters"] = sum(c["tts_characters"] for c in calls)
    summary["lines_said"] = sum(len(c["lines"]) for c in calls)
    for key in ("speech_characters", "speech_cost_usd"):
        total = sum(c.get("caller_model", {}).get(key, 0) for c in calls)
        summary["caller_model"][key] = round(total, 6) if key.endswith("usd") else total
    summary["turns_heard"] = len(turns)
    summary["barge_ins"] = sum(c["barge_ins"] for c in calls)
    for key in ("resumed", "stray_words", "speech_retries", "speech_fallbacks"):
        summary[key] = sum(c.get(key, 0) for c in calls)
    summary["harness"] = {k: sum(c.get("harness", {}).get(k, 0) for c in calls) for k in HARNESS}
    return summary


def harness_text(counts: Mapping[str, int]) -> str:
    """What the test caller's side met on the line, in words; empty if nothing."""

    def n(count: int, one: str, many: str) -> str:
        return f"{count} {one if count == 1 else many}"

    slow, quiet = counts.get("slow_audio", 0), counts.get("gone_quiet", 0)
    late, waited = counts.get("own_lines_late", 0), counts.get("own_lines_waited", 0)
    parts = []
    if slow:
        parts.append(f"audio slower than it plays in {n(slow, 'reply', 'replies')}")
    if quiet:
        parts.append(
            f"{n(quiet, 'reply', 'replies')} went quiet before the end mark and counted as finished"
        )
    if late:
        parts.append(f"{n(late, 'line', 'lines')} of the caller's own late (the fixed line went)")
    if waited:
        parts.append(f"{n(waited, 'line', 'lines')} of the caller's own waited for, late")
    return "; ".join(parts)


# ---------------------------------------------------------------------------- files


def results_name(
    kind: str, today: date, *, variant: Sequence[str] = (), sample: bool = False
) -> str:
    """text-2026-12-10.json, voice-phone-2026-12-10-endpointing-500.json, ...-sample.json"""
    parts = [kind, today.isoformat(), *variant]
    if sample:
        parts.append("sample")
    return "-".join(parts) + ".json"


def write_results(path: Path, data: dict[str, Any]) -> int:
    """Write a results file, scrubbed. Returns how many identifiers were removed."""
    clean, removed = scrub(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return removed


def latest_results(folder: Path) -> list[Path]:
    """The newest full run of each kind and settings in a folder (samples left out)."""
    newest: dict[str, tuple[str, Path]] = {}
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("sample") or "summary" not in data:
            continue
        key = json.dumps([data.get("kind"), data.get("channel"), data.get("variant")])
        when = str(data.get("measured", ""))
        if key not in newest or when >= newest[key][0]:
            newest[key] = (when, path)
    return sorted(path for _, path in newest.values())


# ---------------------------------------------------------------------------- as text


def _s(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.2f} s"


def _usd(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.4f}"


def describe_run(data: dict[str, Any], path: Path | None = None) -> list[str]:
    """The numbers the README quotes, from one results file."""
    s = data["summary"]
    settings = data["settings"]
    title = "text" if data["kind"] == "text" else f"voice, {data['channel']} format"
    lines = [
        f"{title}: {settings['model']} (effort {settings['effort']}, thinking "
        f"{settings['thinking']}), measured {data['measured']}" + (f"  [{path}]" if path else "")
    ]
    if data["kind"] == "voice":
        lines.append(
            f"  speech: {settings['stt_model']} (endpointing {settings['endpointing_ms']} ms, "
            f"utterance end {settings['utterance_end_ms']} ms), voice {settings['tts_voice']}"
        )
    if data.get("stopped"):
        lines.append(f"  STOPPED EARLY: {data['stopped']}")
    lines.append(f"  right end state: {s['passed']} of {s['calls']}")
    lines.append(
        "    "
        + ", ".join(f"{cat} {t['passed']}/{t['calls']}" for cat, t in s["by_category"].items())
    )
    failed = [c for c in data["calls"] if not c["passed"]]
    for call in failed:
        lines.append(f"  failed: {call['id']} (got {call['outcome']})")
        for problem in call["problems"]:
            lines.append(f"      {problem}")
        met = harness_text(call.get("harness", {}))
        if met:
            lines.append(f"      on the line: {met}")
    cost = s["cost_per_call_usd"]
    lines.append(
        f"  cost per call: median {_usd(cost['median'])}, highest {_usd(cost['max'])}; "
        f"all {s['calls']} calls {_usd(cost['total'])}"
    )
    if data["kind"] == "text":
        f = s["first_text_ms"]
        lines.append(
            f"  time to first text: median {_s(f['p50'])}, 90th percentile {_s(f['p90'])}, "
            f"slowest {_s(f['max'])} ({f['n']} turns)"
        )
    else:
        claude, speech = s["claude_per_call_usd"], s["speech_per_call_usd"]
        lines.append(
            f"    of which Claude median {_usd(claude['median'])}, Deepgram median "
            f"{_usd(speech['median'])} ({s['stt_seconds']:.0f} s of audio heard, "
            f"{s['tts_characters']:,} characters spoken in all)"
        )
        t = s["time_to_first_sound_ms"]
        lines.append(
            f"  time to first sound (from the caller finishing, as speech-to-text saw it): median "
            f"{_s(t['p50'])}, 90th percentile {_s(t['p90'])}, slowest {_s(t['max'])} "
            f"({t['n']} turns)"
        )
        w = s["caller_wait_ms"]
        lines.append(
            f"  the caller's wait (from their last word to the first sound): median "
            f"{_s(w['p50'])}, 90th percentile {_s(w['p90'])}, slowest {_s(w['max'])} "
            f"({w['n']} lines)"
        )
        lines.append(
            f"  medians from the caller finishing: first text {_s(s['first_text_ms']['p50'])}, "
            f"first sentence {_s(s['first_sentence_ms']['p50'])}, first sound {_s(t['p50'])}"
        )
        lines.append(
            f"  {s['lines_said']} lines said, heard as {s['turns_heard']} turns; "
            f"{s['barge_ins']} barge-ins"
        )
        if "speech_retries" in s:
            lines.append(
                f"  carried on after a barge-in that led nowhere {s['resumed']} times; "
                f"{s['stray_words']} unsure words ignored; speech tried again "
                f"{s['speech_retries']} times, the fallback line said {s['speech_fallbacks']} times"
            )
        if "harness" in s:
            met = harness_text(s["harness"]) or "nothing slow or stalled"
            lines.append(f"  the line, as the test caller met it: {met}")
    caller = s.get("caller_model")
    if caller and caller["asked"]:
        spoken = ""
        if caller.get("speech_characters"):
            spoken = (
                f"; Aura spoke them at run time, {caller['speech_characters']} characters, "
                f"{_usd(caller['speech_cost_usd'])}"
            )
        unused = ""
        if caller.get("failures"):
            count = int(caller["failures"])
            unused = (
                f", {count} answer{'' if count == 1 else 's'} it couldn't use (the fixed line went)"
            )
        lines.append(
            f"  the caller's model: asked {caller['asked']} times, added {caller['lines_added']} "
            f"lines{unused}, {_usd(caller['cost_usd'])}{spoken}"
        )
    spent = data.get("spend", {}).get("spent_usd", {})
    if spent:
        lines.append("  the meter counted: " + ", ".join(f"{k} ${v:.4f}" for k, v in spent.items()))
    return lines


def markdown(data: dict[str, Any]) -> list[str]:
    """Tables for the README, from one results file. The prose around them is written by hand."""
    s = data["summary"]
    title = "Text mode" if data["kind"] == "text" else f"Voice mode ({data['channel']} format)"
    out = [
        f"#### {title}, {data['settings']['model']}, measured {data['measured']}",
        "",
        "| calls | right end state |",
        "|---|---:|",
    ]
    for cat, t in s["by_category"].items():
        out.append(f"| {cat} | {t['passed']} of {t['calls']} |")
    out += [f"| **all** | **{s['passed']} of {s['calls']}** |", ""]
    cost = s["cost_per_call_usd"]
    out += [
        "| cost per call | median | highest |",
        "|---|---:|---:|",
        f"| all | {_usd(cost['median'])} | {_usd(cost['max'])} |",
    ]
    if data["kind"] == "voice":
        claude, speech = s["claude_per_call_usd"], s["speech_per_call_usd"]
        out += [
            f"| Claude | {_usd(claude['median'])} | {_usd(claude['max'])} |",
            f"| Deepgram (speech in and out) | {_usd(speech['median'])} | {_usd(speech['max'])} |",
            "",
            "| time, per turn | median | 90th percentile | slowest | turns |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, key in (
            ("caller finished → first text", "first_text_ms"),
            ("caller finished → first sentence", "first_sentence_ms"),
            ("caller finished → first sound", "time_to_first_sound_ms"),
            ("caller's last word → first sound", "caller_wait_ms"),
        ):
            v = s[key]
            out.append(f"| {label} | {_s(v['p50'])} | {_s(v['p90'])} | {_s(v['max'])} | {v['n']} |")
    else:
        f = s["first_text_ms"]
        out += [
            "",
            "| time, per turn | median | 90th percentile | slowest | turns |",
            "|---|---:|---:|---:|---:|",
            f"| caller's words → first text | {_s(f['p50'])} | {_s(f['p90'])} | "
            f"{_s(f['max'])} | {f['n']} |",
        ]
    return out
