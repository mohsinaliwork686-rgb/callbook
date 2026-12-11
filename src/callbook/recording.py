"""Recording a live call's provider streams once, so the tests can replay real provider output
instead of hand-written fixtures (plan, section 4g).

Three streams, each kept as the provider sent it:

- **Deepgram's speech-to-text messages**, in the format the listener already records: one
  `{"audio_s": ..., "message": {...}}` per line, with how much audio had been sent when each
  arrived (listen.py). With it goes the caller's side of the line: where each recorded line
  started in the audio stream, so the exact audio can be rebuilt from eval/audio/ (silence
  everywhere else, as the microphone sent it).
- **Claude's server-sent events**, the body of every Messages API response as it arrived, read
  off the HTTP transport underneath the Anthropic SDK. The recording asks for an uncompressed
  body so what is kept is the stream itself; no request or response header is kept.
- **Aura's messages** on its WebSocket: every JSON message both ways, and each audio frame as its
  size (the audio itself would be most of the file and tells a replay nothing more).

Everything is scrubbed (scrub.py) as it is written, so no request, project or message id from the
account reaches the repository. A recorded call is a folder: call.json, listen.jsonl,
claude.jsonl and speak.jsonl, and a caller-added-N.wav for each line the caller's model added,
which isn't in eval/audio."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2

from callbook.audio import (
    AudioChunk,
    AudioFormat,
    in_format,
    read_wav,
    silence,
    write_ulaw_wav,
    write_wav,
)
from callbook.listen import Recorded, read_recording
from callbook.scrub import scrub, scrub_sse
from callbook.sockets import Socket
from callbook.voices import line_audio

RECORDED = Path("tests/fixtures/recorded")


# ---------------------------------------------------------------------------- Claude


class RecordingTransport(httpx2.AsyncBaseTransport):
    """Passes every request through unchanged, except for asking for an uncompressed body, and
    keeps each response's body as it arrived in `sink` while one is set."""

    def __init__(self, inner: httpx2.AsyncBaseTransport | None = None) -> None:
        self.inner = inner or httpx2.AsyncHTTPTransport()
        self.sink: list[dict[str, Any]] | None = None

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        sink = self.sink
        if sink is None:
            return await self.inner.handle_async_request(request)
        request.headers["Accept-Encoding"] = "identity"
        response = await self.inner.handle_async_request(request)
        entry: dict[str, Any] = {
            "status": response.status_code,
            "content_type": response.headers.get("content-type", ""),
            "body": "",
            "complete": False,
        }
        sink.append(entry)
        stream = response.stream
        assert isinstance(stream, httpx2.AsyncByteStream)
        return httpx2.Response(
            response.status_code,
            headers=response.headers,
            stream=_Tee(stream, entry),
            extensions=response.extensions,
            request=request,
        )

    async def aclose(self) -> None:
        await self.inner.aclose()


class _Tee(httpx2.AsyncByteStream):
    def __init__(self, inner: httpx2.AsyncByteStream, entry: dict[str, Any]) -> None:
        self.inner = inner
        self.entry = entry
        self.parts: list[bytes] = []

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self.inner:
            self.parts.append(chunk)
            self._keep()
            yield chunk
        self.entry["complete"] = True

    async def aclose(self) -> None:
        self._keep()
        await self.inner.aclose()

    def _keep(self) -> None:
        self.entry["body"] = b"".join(self.parts).decode("utf-8", "replace")


# ---------------------------------------------------------------------------- Aura


class RecordingSocket:
    """A provider socket that notes everything passing through it, in order."""

    def __init__(self, inner: Socket, log: list[dict[str, Any]]) -> None:
        self.inner = inner
        self.log = log

    async def send(self, message: str | bytes) -> None:
        self.log.append(_note("out", message))
        await self.inner.send(message)

    async def recv(self) -> str | bytes:
        message = await self.inner.recv()
        self.log.append(_note("in", message))
        return message

    async def close(self) -> None:
        await self.inner.close()


def _note(direction: str, message: str | bytes) -> dict[str, Any]:
    if isinstance(message, bytes):
        return {f"{direction}_audio": len(message)}
    try:
        return {direction: json.loads(message)}
    except json.JSONDecodeError:
        return {direction: {"text": message}}


# ---------------------------------------------------------------------------- a recorded call


@dataclass(frozen=True)
class RecordedCall:
    folder: Path
    call: dict[str, Any]  # the script, format, caller's lines, settings and what happened
    listen: list[Recorded]
    claude: list[dict[str, Any]]
    speak: list[dict[str, Any]]

    @property
    def format(self) -> AudioFormat:
        f = self.call["format"]
        return AudioFormat(str(f["encoding"]), int(f["sample_rate"]))


def write_recorded_call(
    folder: Path,
    *,
    call: dict[str, Any],
    listen: Iterable[Recorded],
    claude: Iterable[dict[str, Any]],
    speak: Iterable[dict[str, Any]],
    audio: Mapping[str, bytes] | None = None,
) -> int:
    """Write one recorded call, scrubbed. Returns how many identifiers were removed. `audio`
    is the lines the caller's model added, by file name, in the call's format."""
    folder.mkdir(parents=True, exist_ok=True)
    audio_format = AudioFormat(str(call["format"]["encoding"]), int(call["format"]["sample_rate"]))
    for name, data in (audio or {}).items():
        if audio_format.encoding == "mulaw":
            write_ulaw_wav(folder / name, data, audio_format.sample_rate)
        else:
            write_wav(folder / name, AudioChunk(data, audio_format.sample_rate))
    removed = 0
    data, n = scrub(call)
    removed += n
    (folder / "call.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = []
    for r in listen:
        message, n = scrub(r.message)
        removed += n
        lines.append(json.dumps({"audio_s": r.audio_s, "message": message}, ensure_ascii=False))
    _write_lines(folder / "listen.jsonl", lines)
    lines = []
    for entry in claude:
        body, n = scrub_sse(str(entry.get("body", "")))
        rest, m = scrub({k: v for k, v in entry.items() if k != "body"})
        removed += n + m
        lines.append(json.dumps({**rest, "body": body}, ensure_ascii=False))
    _write_lines(folder / "claude.jsonl", lines)
    lines = []
    for entry in speak:
        clean, n = scrub(entry)
        removed += n
        lines.append(json.dumps(clean, ensure_ascii=False))
    _write_lines(folder / "speak.jsonl", lines)
    return removed


def read_recorded_call(folder: Path) -> RecordedCall:
    call = json.loads((folder / "call.json").read_text(encoding="utf-8"))
    return RecordedCall(
        folder=folder,
        call=call,
        listen=read_recording(folder / "listen.jsonl"),
        claude=_read_lines(folder / "claude.jsonl"),
        speak=_read_lines(folder / "speak.jsonl"),
    )


def recorded_calls(root: Path = RECORDED) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "call.json").exists()) if root.exists() else []


def caller_audio(recorded: RecordedCall, audio_root: Path) -> bytes:
    """The caller's audio stream exactly as the live call sent it: each recorded line where it
    started, silence everywhere else, as long as the call's audio was. A line the caller's model
    added is in the recording's own folder; any other is in eval/audio."""
    audio_format = recorded.format
    total = int(recorded.call["caller"]["audio_bytes"])
    stream = bytearray(silence(audio_format, total))
    for line in recorded.call["caller"]["lines"]:
        if line.get("audio"):
            audio = in_format(read_wav(recorded.folder / str(line["audio"])), audio_format)
        else:
            script = recorded.call["script"]
            audio, _ = line_audio(audio_root, script, int(line["turn"]), audio_format)
        start = int(line["at_bytes"])
        piece = audio[: max(0, min(len(audio), total - start))]
        stream[start : start + len(piece)] = piece
    return bytes(stream)


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def _read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
