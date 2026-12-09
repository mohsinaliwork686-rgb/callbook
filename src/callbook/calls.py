"""The call log: every call's transcript, tool calls, model calls, timings and cost.

Each event is written as it happens, so a call that crashes halfway is still logged up to the
crash. Totals are always worked out from the events, so they can't disagree with them."""

from __future__ import annotations

import json
import sqlite3
import time as timer
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from callbook.clock import Clock
from callbook.llm import Usage
from callbook.prices import model_cost, phone_cost, stt_cost, tts_cost

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id          TEXT PRIMARY KEY,
    channel     TEXT NOT NULL,
    caller      TEXT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    outcome     TEXT
);

CREATE TABLE IF NOT EXISTS call_events (
    call_id     TEXT NOT NULL REFERENCES calls (id),
    seq         INTEGER NOT NULL,
    t_ms        REAL NOT NULL,
    kind        TEXT NOT NULL,
    data        TEXT NOT NULL,
    PRIMARY KEY (call_id, seq)
);
"""

CHANNELS = ("text", "browser", "phone")


@dataclass(frozen=True)
class CallEvent:
    seq: int
    t_ms: float
    kind: str
    data: dict[str, Any]


@dataclass(frozen=True)
class CallTotals:
    model_calls: int = 0
    usage: Usage = Usage()
    model_cost: float | None = 0.0
    tool_calls: int = 0
    stt_seconds: float = 0.0
    tts_characters: int = 0
    speech_cost: float | None = 0.0
    phone_cost: float | None = 0.0

    @property
    def total_cost(self) -> float | None:
        parts = (self.model_cost, self.speech_cost, self.phone_cost)
        return None if any(p is None for p in parts) else sum(p for p in parts if p is not None)


@dataclass(frozen=True)
class CallRecord:
    id: str
    channel: str
    caller: str | None
    started_at: str
    ended_at: str | None
    outcome: str | None
    events: list[CallEvent] = field(default_factory=list)

    @property
    def totals(self) -> CallTotals:
        return totals(self.events, self.channel)

    def turn_latencies(self) -> list[float]:
        """Per caller turn: milliseconds from the turn starting to the first text of the reply."""
        out = []
        started: float | None = None
        for event in self.events:
            if event.kind == "stage" and event.data.get("name") == "turn_start":
                started = event.t_ms
            elif (
                event.kind == "stage"
                and event.data.get("name") == "first_text"
                and started is not None
            ):
                out.append(event.t_ms - started)
                started = None
        return out

    def first_sound_latencies(self) -> list[float]:
        """Per caller turn of a voice call: milliseconds from the caller finishing (as the
        speech-to-text said so) to the first reply audio sent back, the time to first sound."""
        return [
            float(event.data["ms"])
            for event in self.events
            if event.kind == "stage" and event.data.get("name") == "first_audio"
        ]

    def barge_ins(self) -> int:
        return sum(1 for e in self.events if e.kind == "stage" and e.data.get("name") == "barge_in")


class CallLog:
    def __init__(
        self,
        path: Path | str,
        clock: Clock,
        *,
        monotonic: Callable[[], float] = timer.perf_counter,
    ) -> None:
        self.path = Path(path)
        self.clock = clock
        self.monotonic = monotonic
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def start(self, channel: str, *, caller: str | None = None) -> CallRecorder:
        if channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}")
        call_id = uuid.uuid4().hex[:12]
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO calls (id, channel, caller, started_at) VALUES (?, ?, ?, ?)",
                (call_id, channel, caller, self.clock.now().isoformat(timespec="seconds")),
            )
        return CallRecorder(self, call_id, channel, self.monotonic())

    def get(self, call_id: str) -> CallRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM calls WHERE id = ? OR id LIKE ? ORDER BY started_at DESC LIMIT 1",
                (call_id, f"{call_id}%"),
            ).fetchone()
            if row is None:
                return None
            events = conn.execute(
                "SELECT * FROM call_events WHERE call_id = ? ORDER BY seq", (row["id"],)
            ).fetchall()
        return CallRecord(
            id=row["id"],
            channel=row["channel"],
            caller=row["caller"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            outcome=row["outcome"],
            events=[
                CallEvent(e["seq"], e["t_ms"], e["kind"], json.loads(e["data"])) for e in events
            ],
        )

    def recent(self, limit: int = 20) -> list[CallRecord]:
        with self._connection() as conn:
            ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM calls ORDER BY started_at DESC, rowid DESC LIMIT ?", (limit,)
                )
            ]
        return [record for i in ids if (record := self.get(i)) is not None]

    def _append(self, call_id: str, seq: int, t_ms: float, kind: str, data: dict[str, Any]) -> None:
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO call_events (call_id, seq, t_ms, kind, data) VALUES (?, ?, ?, ?, ?)",
                (call_id, seq, round(t_ms, 1), kind, json.dumps(data, ensure_ascii=False)),
            )

    def _end(self, call_id: str, outcome: str) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE calls SET ended_at = ?, outcome = ? WHERE id = ?",
                (self.clock.now().isoformat(timespec="seconds"), outcome, call_id),
            )


class CallRecorder:
    """Writes one call's events. Times are milliseconds since the call started."""

    def __init__(self, log: CallLog, call_id: str, channel: str, started: float) -> None:
        self.log = log
        self.id = call_id
        self.channel = channel
        self.started = started
        self.seq = 0
        self.ended = False

    def elapsed_ms(self) -> float:
        return (self.log.monotonic() - self.started) * 1000

    def event(self, kind: str, **data: Any) -> None:
        if self.ended:
            raise RuntimeError(f"call {self.id} has ended")
        self.seq += 1
        self.log._append(self.id, self.seq, self.elapsed_ms(), kind, data)

    def caller_said(self, text: str) -> None:
        self.event("caller", text=text)

    def agent_said(self, text: str, *, interrupted: bool = False) -> None:
        if interrupted:
            self.event("agent", text=text, interrupted=True)
        else:
            self.event("agent", text=text)

    def tool_ran(
        self, name: str, arguments: object, result: dict[str, Any], ok: bool, ms: float
    ) -> None:
        self.event("tool", name=name, arguments=arguments, result=result, ok=ok, ms=round(ms, 1))

    def model_call(
        self,
        *,
        model: str,
        usage: Usage,
        stop_reason: str | None,
        first_text_ms: float | None,
        total_ms: float,
    ) -> None:
        self.event(
            "model",
            model=model,
            stop_reason=stop_reason,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            cost=model_cost(model, usage),
            first_text_ms=None if first_text_ms is None else round(first_text_ms, 1),
            total_ms=round(total_ms, 1),
        )

    def stage(self, name: str, **data: Any) -> None:
        self.event("stage", name=name, **data)

    def speech(
        self,
        *,
        stt_seconds: float = 0.0,
        tts_characters: int = 0,
        stt_model: str = "nova-3",
        tts_voice: str = "aura-2",
    ) -> None:
        self.event(
            "speech",
            stt_seconds=stt_seconds,
            tts_characters=tts_characters,
            stt_model=stt_model,
            tts_voice=tts_voice,
        )

    def handover(self, reason: str, summary: str, to: str) -> None:
        self.event("handover", reason=reason, summary=summary, to=to)

    def error(self, message: str) -> None:
        self.event("error", message=message)

    def end(self, outcome: str) -> None:
        if self.ended:
            return
        self.event("stage", name="call_end")  # its time is the length of the call
        self.ended = True
        self.log._end(self.id, outcome)


# ---------------------------------------------------------------------------- totals


def totals(events: list[CallEvent], channel: str) -> CallTotals:
    usage = Usage()
    model_calls = tool_calls = 0
    cost: float | None = 0.0
    stt_seconds, tts_characters = 0.0, 0
    speech: float | None = 0.0
    seconds = 0.0
    for event in events:
        data = event.data
        if event.kind == "model":
            model_calls += 1
            usage = usage + Usage(
                data["input_tokens"],
                data["output_tokens"],
                data["cache_read_tokens"],
                data["cache_write_tokens"],
            )
            cost = None if cost is None or data["cost"] is None else cost + data["cost"]
        elif event.kind == "tool":
            tool_calls += 1
        elif event.kind == "speech":
            stt_seconds += data["stt_seconds"]
            tts_characters += data["tts_characters"]
            parts = (
                stt_cost(data["stt_seconds"], data["stt_model"]),
                tts_cost(data["tts_characters"], data["tts_voice"]),
            )
            if speech is None or any(p is None for p in parts):
                speech = None
            else:
                speech += sum(p for p in parts if p is not None)
        seconds = max(seconds, event.t_ms / 1000)
    phone: float | None = 0.0
    if channel == "phone":
        phone = phone_cost(seconds, ("uk-local-inbound", "media-streams"))
    return CallTotals(
        model_calls=model_calls,
        usage=usage,
        model_cost=cost,
        tool_calls=tool_calls,
        stt_seconds=stt_seconds,
        tts_characters=tts_characters,
        speech_cost=speech,
        phone_cost=phone,
    )


# ---------------------------------------------------------------------------- as text


def describe_call(record: CallRecord) -> str:
    """One call as plain text, for `callbook show`."""
    lines = [
        f"call {record.id}  {record.channel}  started {record.started_at}"
        f"  outcome: {record.outcome or 'not ended'}",
        "",
    ]
    for event in record.events:
        at = f"{event.t_ms / 1000:7.2f}s"
        data = event.data
        if event.kind == "agent":
            cut = "  (interrupted)" if data.get("interrupted") else ""
            lines.append(f"{at}  receptionist  {data['text']}{cut}")
        elif event.kind == "caller":
            lines.append(f"{at}  caller        {data['text']}")
        elif event.kind == "tool":
            args = json.dumps(data["arguments"], ensure_ascii=False)
            verdict = "ok" if data["ok"] else f"refused: {data['result'].get('error')}"
            lines.append(f"{at}  tool          {data['name']} {args} -> {verdict}")
        elif event.kind == "handover":
            lines.append(
                f"{at}  hand-over     to {data['to']} ({data['reason']}): {data['summary']}"
            )
        elif event.kind == "error":
            lines.append(f"{at}  error         {data['message']}")
    t = record.totals
    lines += [
        "",
        f"model calls: {t.model_calls}, tokens in {t.usage.prompt_tokens:,} "
        f"(cache read {t.usage.cache_read_tokens:,}, cache write {t.usage.cache_write_tokens:,}),"
        f" out {t.usage.output_tokens:,}; tool calls: {t.tool_calls}",
    ]
    latencies = record.turn_latencies()
    if latencies:
        firsts = ", ".join(f"{ms / 1000:.2f}s" for ms in latencies)
        lines.append(f"time to first text, per turn: {firsts}")
    sounds = record.first_sound_latencies()
    if sounds:
        firsts = ", ".join(f"{ms / 1000:.2f}s" for ms in sounds)
        lines.append(f"time to first sound, per turn: {firsts}")
    if record.barge_ins():
        lines.append(f"barge-ins: {record.barge_ins()}")
    lines.append(
        f"cost: {money(t.total_cost)} (model {money(t.model_cost)}, "
        f"speech {money(t.speech_cost)}, phone {money(t.phone_cost)})"
    )
    return "\n".join(lines)


def describe_calls(records: list[CallRecord]) -> str:
    if not records:
        return "No calls yet."
    lines = []
    for r in records:
        t = r.totals
        lines.append(
            f"{r.id}  {r.started_at}  {r.channel:<7}  {r.outcome or 'not ended':<18}"
            f"  {t.model_calls} model calls  {money(t.total_cost)}"
        )
    return "\n".join(lines)


def money(value: float | None) -> str:
    if value is None:
        return "unknown"
    return f"${value:.4f}"
