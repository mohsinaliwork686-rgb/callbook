"""The callers' voices: each scripted call's caller lines spoken by Deepgram Aura once, and kept
under eval/audio/, so every voice run hears exactly the same audio (plan, section 5i).

Aura's REST endpoint (POST /v1/speak, raw audio with `container=none`) is asked for every line in
both of the formats the pipeline takes: 16-bit PCM at 16 kHz for the browser path, μ-law at 8 kHz
for the phone path (section 5g). Two voices take turns from one call to the next, and neither is
the receptionist's, so a recording is easy to follow.

People read numbers out a digit at a time, so the text Aura gets writes phone numbers and booking
references that way ("0 7 7 0 0, 9 0 0, 2 0 1", "Q B, 1 0 0 0 1"); the script keeps the written
form. Aura bills by the character, so that spoken text is what the estimate counts.

A line is generated only when its file is missing or its words or voice have changed, so a smoke
test and then the full run pay for each line once, and a run stopped by its cap picks up where it
stopped. `manifest.json` lists every line: the script's words, what Aura was given, the voice, the
characters billed, and each file's length and where its speech ends (for the caller's view of the
wait).

A line the caller's model adds during a voice run (caller_brain.py) can't be made in advance: it
is spoken through the same REST endpoint when it is needed, in the call's caller voice, and
priced against the same cap first (`SpokenLines`). Every line goes over one HTTPS connection,
kept open between lines (`AuraRest`), rather than a new one each time."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, TextIO

import httpx2

from callbook.audio import (
    BROWSER,
    PHONE,
    AudioChunk,
    AudioFormat,
    as_pcm,
    in_format,
    read_wav,
    speech_span,
    wav_data,
    write_ulaw_wav,
    write_wav,
)
from callbook.prices import CHECKED, TTS_PER_1000_CHARACTERS
from callbook.scripts import CallScript
from callbook.scrub import scrubbed
from callbook.sockets import tls_context
from callbook.speak import DEEPGRAM_SPEAK_REST, SpeakError, speak_rest_url
from callbook.spend import Budget, BudgetStop, speech_cost

AUDIO = Path("eval/audio")
MANIFEST = "manifest.json"
CHANNELS: dict[str, AudioFormat] = {"browser": BROWSER, "phone": PHONE}
CALLER_VOICES = ("aura-2-apollo-en", "aura-2-andromeda-en")
# For the estimate of the files' size only: Aura speaks about 14 characters a second.
CHARACTERS_PER_SECOND = 14.0
# How long a connection to Aura's REST endpoint is kept with nothing on it: the caller's model
# adds a line every 10 to 30 seconds of a call, and the HTTP client's own default is 5 seconds.
KEEP_ALIVE_SECONDS = 120.0

_PHONE = re.compile(r"(?<!\d)(0\d{4})\s?(\d{5,6})(?!\d)")
_REFERENCE = re.compile(r"\bQB-(\d{5})\b")
# Two or more letters said one at a time, at the very end of a line: "B-R-A-K-E.", "s p o k e"
_TRAILING_SPELLING = re.compile(r"(?<![A-Za-z'’])((?:[A-Za-z][\s,-]+)+[A-Za-z])([.!?]*)\s*$")

Synthesize = Callable[[str, str, AudioFormat], bytes]


def word_after_spelling(text: str) -> str:
    """A line that ends in a spelling, with the word said after it: "that's B-R-A-K-E." becomes
    "that's B-R-A-K-E, Brake.", as people often spell. Aura's REST voice cuts the end off a line
    that ends in spelled letters: on the second live voice run of 12 December all five lines the
    caller's model ended with a spelling lost their last one to three letters (B-R-A-K-E was
    heard as "b o", S-P-O-K-E as "SPO"), and none of the fifteen that didn't. With a word after
    the letters, they all come through; lines spelled mid-way through did."""
    match = _TRAILING_SPELLING.search(text)
    if match is None:
        return text
    letters = "".join(ch for ch in match.group(1) if ch.isalpha())
    return f"{text[: match.end(1)].rstrip(' ,-')}, {letters.capitalize()}{match.group(2) or '.'}"


def spoken_form(text: str) -> str:
    """The caller's line as it is read out: phone numbers and booking references digit by
    digit, in the groups people say them in."""

    def digits(group: str) -> str:
        return " ".join(group)

    def phone(match: re.Match[str]) -> str:
        area, rest = match.groups()
        threes = [rest[i : i + 3] for i in range(0, len(rest), 3)]
        return ", ".join([digits(area), *(digits(g) for g in threes)])

    def reference(match: re.Match[str]) -> str:
        return f"Q B, {digits(match.group(1))}"

    return _REFERENCE.sub(reference, _PHONE.sub(phone, text))


@dataclass(frozen=True)
class CallerLine:
    call: str
    turn: int  # 1 is the caller's first line
    text: str
    spoken: str
    voice: str

    @property
    def characters(self) -> int:
        return len(self.spoken)

    def path(self, channel: str) -> str:
        """Where its audio is kept, relative to the audio folder."""
        return f"{channel}/{self.call}-{self.turn}.wav"


def caller_lines(
    scripts: Sequence[CallScript], voices: Sequence[str] = CALLER_VOICES
) -> list[CallerLine]:
    """Every caller line with words in it, in script order. A silence has no audio: the voice
    run sends silence for it, as a quiet line would."""
    lines = []
    for index, script in enumerate(scripts):
        voice = voices[index % len(voices)]
        for turn, step in enumerate(script.turns, start=1):
            if step.caller.strip():
                text = step.caller.strip()
                lines.append(CallerLine(script.id, turn, text, spoken_form(text), voice))
    return lines


# ---------------------------------------------------------------------------- the manifest


def read_manifest(root: Path) -> dict[str, Any]:
    path = root / MANIFEST
    if not path.exists():
        return {"lines": []}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def write_manifest(root: Path, manifest: dict[str, Any]) -> None:
    manifest["lines"].sort(key=lambda e: (e["call"], e["turn"]))
    text = json.dumps(scrubbed(manifest), indent=2, ensure_ascii=False) + "\n"
    (root / MANIFEST).write_text(text, encoding="utf-8")


def _entry(manifest: dict[str, Any], line: CallerLine) -> dict[str, Any] | None:
    for entry in manifest["lines"]:
        if entry["call"] == line.call and entry["turn"] == line.turn:
            return dict(entry)
    return None


def _matches(entry: dict[str, Any] | None, line: CallerLine) -> bool:
    return entry is not None and (entry["spoken"], entry["voice"]) == (line.spoken, line.voice)


def pending(
    lines: Sequence[CallerLine], root: Path, channels: Sequence[str] = tuple(CHANNELS)
) -> list[tuple[CallerLine, str]]:
    """The (line, channel) pairs whose audio is missing or out of date."""
    manifest = read_manifest(root)
    todo = []
    for line in lines:
        entry = _entry(manifest, line)
        for channel in channels:
            have = _matches(entry, line) and channel in (entry or {}).get("files", {})
            if not (have and (root / line.path(channel)).exists()):
                todo.append((line, channel))
    return todo


# ---------------------------------------------------------------------------- the estimate


@dataclass(frozen=True)
class VoicesEstimate:
    requests: int
    characters: int
    cost: float
    seconds: float
    bytes: int


def estimate(todo: Sequence[tuple[CallerLine, str]]) -> VoicesEstimate:
    characters = sum(line.characters for line, _ in todo)
    seconds = sum(line.characters / CHARACTERS_PER_SECOND for line, _ in todo)
    size = sum(
        round(line.characters / CHARACTERS_PER_SECOND * CHANNELS[channel].bytes_per_second)
        for line, channel in todo
    )
    cost = sum(speech_cost(line.characters, line.voice) for line, _ in todo)
    return VoicesEstimate(len(todo), characters, cost, seconds, size)


def describe(est: VoicesEstimate, lines: int, cap: float) -> list[str]:
    rate = TTS_PER_1000_CHARACTERS["aura-2"]
    return [
        f"caller voices: {lines} lines, {est.requests} to generate (16 kHz PCM for the browser, "
        "8 kHz μ-law for the phone)",
        f"  characters: {est.characters:,}, billed by Aura at ${rate:.3f} per 1,000 "
        f"(checked {CHECKED})",
        f"  cost:       ${est.cost:.4f} of Deepgram credit; the run stops before any line that "
        f"would take it past ${cap:.2f} (--max-deepgram)",
        f"  audio:      about {est.seconds / 60:.1f} minutes, about {est.bytes / 1e6:.1f} MB "
        "of WAV files",
    ]


# ---------------------------------------------------------------------------- Aura


class AuraRest:
    """Aura's REST endpoint: the line's text in, raw audio in the format asked for out. Only the
    audio is kept; the response headers (which carry the request and project ids) are not.

    One HTTPS client for every line, which keeps its connection open between them. A new
    connection for each line, as before, cost a TCP and a TLS handshake every time, two round
    trips more before Aura even had the text: on the slow connection of 12 December, a line of
    the caller's own was often still at Aura 6.5 seconds after the answer it was for had ended.
    The client may be used from several threads at once, as the voice run's lines are."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 30.0,
        base: str = DEEPGRAM_SPEAK_REST,
        keep_alive: float = KEEP_ALIVE_SECONDS,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        self.base = base
        self.tls = tls_context()
        self.client = httpx2.Client(
            headers={"Authorization": f"Token {api_key}"},
            verify=self.tls,
            timeout=timeout,
            limits=httpx2.Limits(keepalive_expiry=keep_alive),
            transport=transport,
        )

    def __call__(self, text: str, voice: str, audio_format: AudioFormat) -> bytes:
        url = speak_rest_url(
            voice=voice,
            encoding=audio_format.encoding,
            sample_rate=audio_format.sample_rate,
            base=self.base,
        )
        try:
            response = self.client.post(url, json={"text": text})
        except httpx2.TransportError as exc:  # timeouts too
            raise SpeakError(f"couldn't reach Aura: {exc or type(exc).__name__}") from None
        if response.status_code >= 400:
            detail = response.content.decode("utf-8", "replace")[:300]
            raise SpeakError(f"Aura said HTTP {response.status_code}: {scrubbed(detail)}")
        return response.content

    def close(self) -> None:
        self.client.close()


def aura_rest(api_key: str, *, timeout: float = 30.0) -> AuraRest:
    """Aura's REST endpoint, for a run: close it when the run is done."""
    return AuraRest(api_key, timeout=timeout)


def _clean_audio(body: bytes, audio_format: AudioFormat, what: str) -> bytes:
    data = wav_data(body)  # container=none should mean no header; drop one if it comes anyway
    if len(data) % audio_format.sample_width:
        data = data[:-1]
    if audio_format.seconds(len(data)) < 0.2:
        raise SpeakError(f"Aura sent {len(data)} bytes for {what}")
    return data


def generate(
    todo: Sequence[tuple[CallerLine, str]],
    root: Path,
    synthesize: Synthesize,
    budget: Budget,
    *,
    out: TextIO,
    today: date,
) -> int:
    """Speak each pending line and save it, the manifest after every file, so a run that stops
    keeps what it paid for. Returns how many files were written."""
    manifest = read_manifest(root)
    manifest.setdefault("lines", [])
    manifest["price_per_1000_characters"] = TTS_PER_1000_CHARACTERS["aura-2"]
    written = 0
    for line, channel in todo:
        audio_format = CHANNELS[channel]
        budget.spend("deepgram", speech_cost(line.characters, line.voice))
        body = synthesize(line.spoken, line.voice, audio_format)
        data = _clean_audio(body, audio_format, f"{line.call} line {line.turn}")
        path = root / line.path(channel)
        path.parent.mkdir(parents=True, exist_ok=True)
        if audio_format.encoding == "mulaw":
            write_ulaw_wav(path, data, audio_format.sample_rate)
        else:
            write_wav(path, AudioChunk(data, audio_format.sample_rate))
        span = speech_span(as_pcm(data, audio_format), audio_format.sample_rate)
        entry = _entry(manifest, line)
        if not _matches(entry, line):
            entry = None
        entry = entry or {
            "call": line.call,
            "turn": line.turn,
            "text": line.text,
            "spoken": line.spoken,
            "voice": line.voice,
            "characters": line.characters,
            "files": {},
        }
        entry["files"] = {
            **entry["files"],
            channel: {
                "path": line.path(channel),
                "seconds": round(audio_format.seconds(len(data)), 3),
                "speech_ends_s": None if span is None else round(span[1], 3),
                "bytes": path.stat().st_size,
                "made": today.isoformat(),
            },
        }
        manifest["lines"] = [
            e for e in manifest["lines"] if (e["call"], e["turn"]) != (line.call, line.turn)
        ] + [entry]
        write_manifest(root, manifest)
        written += 1
        seconds = audio_format.seconds(len(data))
        out.write(f"  {line.path(channel):<48} {line.characters:>4} chars  {seconds:5.1f} s\n")
        out.flush()
    return written


def run_voices(
    scripts: Sequence[CallScript],
    root: Path,
    *,
    api_key: str | None,
    yes: bool,
    only: Sequence[str] | None = None,
    voice: str | None,
    max_deepgram: float,
    out: TextIO,
    err: TextIO,
    today: date,
    synthesize: Synthesize | None = None,
) -> int:
    """Voices go to calls by their place among all the scripts, so a run of a few (`only`) gives
    them the same voices as the full run, and the full run doesn't pay for them twice."""
    lines = caller_lines(scripts, (voice,) if voice else CALLER_VOICES)
    if only:
        lines = [line for line in lines if line.call in only]
    todo = pending(lines, root)
    est = estimate(todo)
    out.write("\n".join(describe(est, len(lines), max_deepgram)) + "\n")
    if not todo:
        out.write("every line already has its audio; nothing to send\n")
        return 0
    if not yes:
        out.write("nothing was sent; run again with --yes to generate them\n")
        return 0
    aura: AuraRest | None = None  # closed when done, if it is opened here
    if synthesize is None:
        if not api_key:
            err.write(
                "callbook voices needs DEEPGRAM_API_KEY in the environment (read it into the "
                "shell with `read -s`, never from a file)\n"
            )
            return 2
        synthesize = aura = aura_rest(api_key)
    budget = Budget({"deepgram": max_deepgram})
    stopped: str | None = None
    try:
        written = generate(todo, root, synthesize, budget, out=out, today=today)
        out.write(f"wrote {written} files\n")
    except BudgetStop as stop:
        stopped = str(stop)
    except SpeakError as exc:
        stopped = f"Aura refused a line: {exc}"
    finally:
        if aura is not None:
            aura.close()
    if stopped:
        err.write(f"callbook: {stopped}\n")
    spent = budget.spent.get("deepgram", 0.0)
    total = sum(p.stat().st_size for p in root.rglob("*.wav")) if root.exists() else 0
    out.write(
        f"spent about ${spent:.4f} of Deepgram credit; {root} now holds {total / 1e6:.1f} MB "
        "of caller audio\n"
    )
    return 0 if stopped is None else 1


def caller_voice(root: Path, call: str) -> str:
    """The voice a call's caller lines were made in, for any line said in it at run time."""
    for entry in read_manifest(root)["lines"]:
        if entry["call"] == call:
            return str(entry["voice"])
    return CALLER_VOICES[0]


@dataclass
class SpokenLines:
    """The lines the caller's model adds during a voice call, spoken by Aura's REST endpoint
    there and then in the call's caller voice. Each is priced and checked against the cap before
    it is asked for, from the same spoken form as the fixed lines."""

    synthesize: Synthesize
    voice: str
    audio_format: AudioFormat
    budget: Budget
    characters: int = 0
    cost: float = 0.0

    async def __call__(self, text: str) -> tuple[bytes, float | None]:
        """The line's audio in the call's format, and where its speech ends in seconds."""
        spoken = spoken_form(text)
        cost = speech_cost(len(spoken), self.voice)
        self.budget.spend("deepgram", cost)
        self.characters += len(spoken)
        self.cost += cost
        body = await asyncio.to_thread(self.synthesize, spoken, self.voice, self.audio_format)
        data = _clean_audio(body, self.audio_format, "a line the caller's model added")
        span = speech_span(as_pcm(data, self.audio_format), self.audio_format.sample_rate)
        return data, None if span is None else span[1]


def line_audio(
    root: Path, call: str, turn: int, audio_format: AudioFormat
) -> tuple[bytes, float | None]:
    """One caller line's audio in a call's format, and where its speech ends in seconds. The
    file made for that format is used when there is one; otherwise the other one, converted."""
    preferred = "phone" if audio_format.encoding == "mulaw" else "browser"
    for channel in (preferred, *(c for c in CHANNELS if c != preferred)):
        path = root / f"{channel}/{call}-{turn}.wav"
        if path.exists():
            chunk = read_wav(path)
            data = in_format(chunk, audio_format)
            span = speech_span(as_pcm(data, audio_format), audio_format.sample_rate)
            return data, None if span is None else span[1]
    raise FileNotFoundError(
        f"no caller audio for {call} line {turn} in {root}: run `callbook voices` first"
    )
