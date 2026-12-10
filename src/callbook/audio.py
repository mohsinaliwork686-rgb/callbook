"""Audio in one format: 16-bit little-endian PCM, mono, with its sample rate.

Phone audio arrives as μ-law at 8 kHz (one byte a sample, 160 bytes per 20 ms); the browser sends
16 kHz PCM. μ-law is ITU-T G.711: a logarithmic curve that keeps more precision for quiet
sounds. Python 3.13 removed the `audioop` module that used to convert it, so it is done here with
the same algorithm, and a test checks the result against `audioop` where it still exists.

The live paths need no resampling (Deepgram takes and gives μ-law 8 kHz for the phone, and 16 kHz
PCM for the browser, which captures at 16 kHz itself). `resample` is for tests and recordings:
turning the 8 kHz caller recordings into browser-rate audio, for example."""

from __future__ import annotations

import sys
import wave
from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

PHONE_RATE = 8000
BROWSER_RATE = 16000
FRAME_MS = 20

_BIAS = 0x84
_CLIP = 8159
_SEGMENT_ENDS = (0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF)


@dataclass(frozen=True)
class AudioFormat:
    """How one call's audio travels, both ways: the phone's μ-law at 8 kHz, or the browser's
    16-bit PCM at 16 kHz. Deepgram is asked for the same format in and out (plan, section 5g)."""

    encoding: str  # Deepgram's names: "mulaw" or "linear16"
    sample_rate: int

    @property
    def sample_width(self) -> int:
        return 1 if self.encoding == "mulaw" else 2

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.sample_width

    @property
    def frame_bytes(self) -> int:
        """One 20 ms frame: 160 bytes for the phone, 640 for the browser."""
        return frame_bytes(self.sample_rate, FRAME_MS, self.sample_width)

    def seconds(self, size: int) -> float:
        return size / self.bytes_per_second


PHONE = AudioFormat("mulaw", PHONE_RATE)
BROWSER = AudioFormat("linear16", BROWSER_RATE)


@dataclass(frozen=True)
class AudioChunk:
    pcm: bytes
    rate: int

    @property
    def samples(self) -> int:
        return len(self.pcm) // 2

    @property
    def duration_ms(self) -> float:
        return self.samples * 1000 / self.rate


# ---------------------------------------------------------------------------- μ-law


def _encode_sample(sample: int) -> int:
    """One 16-bit sample to a μ-law byte, as G.711 (and audioop's lin2ulaw) does it."""
    value = sample >> 2  # 14-bit
    if value < 0:
        value, mask = -value, 0x7F
    else:
        mask = 0xFF
    value = min(value, _CLIP) + (_BIAS >> 2)
    for segment, end in enumerate(_SEGMENT_ENDS):
        if value <= end:
            return ((segment << 4) | ((value >> (segment + 1)) & 0x0F)) ^ mask
    return 0x7F ^ mask


def _decode_byte(byte: int) -> int:
    value = ~byte & 0xFF
    t = (((value & 0x0F) << 3) + _BIAS) << ((value & 0x70) >> 4)
    return (_BIAS - t) if value & 0x80 else (t - _BIAS)


_ENCODE = bytes(_encode_sample(s if s < 32768 else s - 65536) for s in range(65536))
_DECODE = [_decode_byte(b) for b in range(256)]


def ulaw_to_pcm(data: bytes) -> bytes:
    """μ-law bytes to 16-bit little-endian PCM (twice as many bytes)."""
    samples = array("h", (_DECODE[b] for b in data))
    return _little_endian(samples)


def pcm_to_ulaw(pcm: bytes) -> bytes:
    """16-bit little-endian PCM to μ-law bytes (half as many bytes)."""
    return bytes(_ENCODE[s & 0xFFFF] for s in _samples(pcm))


# ---------------------------------------------------------------------------- resampling


def resample(pcm: bytes, from_rate: int, to_rate: int) -> bytes:
    """Change the sample rate by linear interpolation. Going down, each output sample is the
    average of the input samples it covers, a cheap filter against aliasing."""
    if from_rate <= 0 or to_rate <= 0:
        raise ValueError("sample rates must be positive")
    samples = _samples(pcm)
    if from_rate == to_rate or not samples:
        return pcm
    count = len(samples) * to_rate // from_rate
    out = array("h")
    step = from_rate / to_rate
    if to_rate < from_rate:
        for i in range(count):
            start = int(i * step)
            end = max(start + 1, min(len(samples), int((i + 1) * step)))
            block = samples[start:end]
            out.append(round(sum(block) / len(block)))
    else:
        last = len(samples) - 1
        for i in range(count):
            position = i * step
            left = int(position)
            right = min(left + 1, last)
            fraction = position - left
            out.append(round(samples[left] + (samples[right] - samples[left]) * fraction))
    return _little_endian(out)


# ---------------------------------------------------------------------------- framing


def frame_bytes(rate: int, ms: int = FRAME_MS, sample_width: int = 2) -> int:
    """Bytes in one frame: 20 ms of 8 kHz μ-law is 160; of 16 kHz PCM, 640."""
    return rate * ms // 1000 * sample_width


def frames(data: bytes, size: int) -> Iterator[bytes]:
    """Split audio into frames of `size` bytes; the last one may be shorter."""
    if size <= 0:
        raise ValueError("frame size must be positive")
    for start in range(0, len(data), size):
        yield data[start : start + size]


class Framer:
    """Turns audio arriving in pieces of any size into frames of exactly `size` bytes."""

    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError("frame size must be positive")
        self.size = size
        self.pending = bytearray()

    def push(self, data: bytes) -> list[bytes]:
        self.pending.extend(data)
        whole = len(self.pending) // self.size * self.size
        out = [bytes(self.pending[i : i + self.size]) for i in range(0, whole, self.size)]
        del self.pending[:whole]
        return out

    def flush(self) -> bytes:
        rest = bytes(self.pending)
        self.pending.clear()
        return rest


# ---------------------------------------------------------------------------- files and checks


def is_wav(data: bytes) -> bool:
    """A RIFF/WAVE header. Sent to a phone as audio, its 44 bytes are an audible click."""
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def read_wav(path: Path | str) -> AudioChunk:
    """A mono 16-bit PCM or μ-law WAV file, as PCM."""
    raw = Path(path).read_bytes()
    chunks = _riff_chunks(raw)
    fmt, data = chunks.get(b"fmt "), chunks.get(b"data")
    if fmt is None or data is None or len(fmt) < 16:
        raise ValueError(f"{path}: not a WAV file with audio in it")
    tag = int.from_bytes(fmt[0:2], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    rate = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if channels != 1:
        raise ValueError(f"{path}: expected mono audio")
    if tag == 7 and bits == 8:  # WAVE_FORMAT_MULAW, which the wave module can't read
        return AudioChunk(ulaw_to_pcm(data), rate)
    if tag == 1 and bits == 16:
        return AudioChunk(data, rate)
    raise ValueError(f"{path}: expected 16-bit PCM or 8-bit μ-law")


def write_wav(path: Path | str, chunk: AudioChunk) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(chunk.rate)
        wav.writeframes(chunk.pcm)


def write_ulaw_wav(path: Path | str, data: bytes, rate: int = PHONE_RATE) -> None:
    """μ-law bytes as they are, in a WAV file (format 7), which the wave module can't write."""
    fmt = (
        (7).to_bytes(2, "little")  # WAVE_FORMAT_MULAW
        + (1).to_bytes(2, "little")  # mono
        + rate.to_bytes(4, "little")
        + rate.to_bytes(4, "little")  # bytes a second: one a sample
        + (1).to_bytes(2, "little")  # block align
        + (8).to_bytes(2, "little")  # bits a sample
    )
    pad = b"\x00" if len(data) % 2 else b""
    body = b"WAVE" + b"fmt " + len(fmt).to_bytes(4, "little") + fmt
    body += b"data" + len(data).to_bytes(4, "little") + data + pad
    Path(path).write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)


def wav_data(raw: bytes) -> bytes:
    """The audio in a WAV file's bytes, or the bytes as they are if they have no header."""
    data = _riff_chunks(raw).get(b"data")
    return raw if data is None else data


def in_format(chunk: AudioChunk, audio_format: AudioFormat) -> bytes:
    """PCM at any rate as one call's audio: resampled, and μ-law for the phone."""
    pcm = resample(chunk.pcm, chunk.rate, audio_format.sample_rate)
    return pcm_to_ulaw(pcm) if audio_format.encoding == "mulaw" else pcm


def as_pcm(data: bytes, audio_format: AudioFormat) -> bytes:
    """One call's audio as 16-bit PCM at its own rate."""
    return ulaw_to_pcm(data) if audio_format.encoding == "mulaw" else data


def silence(audio_format: AudioFormat, size: int) -> bytes:
    """`size` bytes of silence in a call's format: μ-law's zero is 0xFF, PCM's is 0."""
    return (b"\xff" if audio_format.encoding == "mulaw" else b"\x00") * size


def speech_span(pcm: bytes, rate: int, *, threshold: int = 600) -> tuple[float, float] | None:
    """Where the speech is, in seconds: from the first 20 ms frame louder than `threshold` to the
    end of the last one, or None if nothing is that loud. Synthetic speech has clean silence
    around it, so a plain peak threshold finds the caller's first and last word."""
    size = frame_bytes(rate)
    loud = [i for i, frame in enumerate(frames(pcm, size)) if peak(frame) > threshold]
    if not loud:
        return None
    seconds = FRAME_MS / 1000
    return loud[0] * seconds, min((loud[-1] + 1) * seconds, len(pcm) / 2 / rate)


def peak(pcm: bytes) -> int:
    samples = _samples(pcm)
    return max((abs(s) for s in samples), default=0)


# ---------------------------------------------------------------------------- internals


def _samples(pcm: bytes) -> array[int]:
    if len(pcm) % 2:
        raise ValueError("16-bit PCM must have an even number of bytes")
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _little_endian(samples: array[int]) -> bytes:
    if sys.byteorder == "big":
        samples = array("h", samples)
        samples.byteswap()
    return samples.tobytes()


def _riff_chunks(raw: bytes) -> dict[bytes, bytes]:
    if not is_wav(raw):
        return {}
    chunks: dict[bytes, bytes] = {}
    position = 12
    while position + 8 <= len(raw):
        chunk_id = raw[position : position + 4]
        size = int.from_bytes(raw[position + 4 : position + 8], "little")
        chunks.setdefault(chunk_id, raw[position + 8 : position + 8 + size])
        position += 8 + size + (size % 2)
    return chunks
