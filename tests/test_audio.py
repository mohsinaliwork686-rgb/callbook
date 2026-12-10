from __future__ import annotations

import math
import struct
import warnings
from array import array
from pathlib import Path
from types import ModuleType

import pytest

from callbook.audio import (
    BROWSER,
    PHONE,
    AudioChunk,
    Framer,
    as_pcm,
    frame_bytes,
    frames,
    in_format,
    is_wav,
    pcm_to_ulaw,
    peak,
    read_wav,
    resample,
    silence,
    speech_span,
    ulaw_to_pcm,
    wav_data,
    write_ulaw_wav,
    write_wav,
)

EVERY_SAMPLE = array("h", range(-32768, 32768)).tobytes()


def sine(freq: float, rate: int, seconds: float, amplitude: int = 12_000) -> bytes:
    n = int(rate * seconds)
    return array(
        "h", (round(amplitude * math.sin(2 * math.pi * freq * i / rate)) for i in range(n))
    ).tobytes()


def zero_crossings(pcm: bytes) -> int:
    samples = array("h")
    samples.frombytes(pcm)
    return sum(1 for a, b in zip(samples, samples[1:], strict=False) if (a < 0) != (b < 0))


def quantisation_step(sample: int) -> int:
    """The size of one μ-law step at this sample's loudness, in 16-bit units: 8 for the
    quietest segment, doubling with each of the eight segments."""
    value = sample >> 2  # as the encoder does: floor first, then the magnitude
    value = min(-value if value < 0 else value, 8159) + 33
    for segment, end in enumerate((0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF)):
        if value <= end:
            return 1 << (segment + 3)
    return 1 << 10


def audioop_module() -> ModuleType:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        module: ModuleType = pytest.importorskip(
            "audioop", reason="audioop was removed in Python 3.13"
        )
        return module


# ---------------------------------------------------------------------------- μ-law


def test_every_ulaw_byte_survives_a_round_trip() -> None:
    codes = bytes(range(256))
    back = pcm_to_ulaw(ulaw_to_pcm(codes))
    # 0x7F is "negative zero"; it decodes to 0, which encodes as 0xFF.
    assert back == codes.replace(b"\x7f", b"\xff")


def test_pcm_round_trips_within_one_quantisation_step() -> None:
    original = array("h")
    original.frombytes(EVERY_SAMPLE)
    decoded = array("h")
    decoded.frombytes(ulaw_to_pcm(pcm_to_ulaw(EVERY_SAMPLE)))
    for x, y in zip(original, decoded, strict=True):
        assert abs(x - y) <= quantisation_step(x), (x, y)


def test_ulaw_matches_audioop_exactly_where_it_exists() -> None:
    audioop = audioop_module()
    assert pcm_to_ulaw(EVERY_SAMPLE) == audioop.lin2ulaw(EVERY_SAMPLE, 2)
    assert ulaw_to_pcm(bytes(range(256))) == audioop.ulaw2lin(bytes(range(256)), 2)


def test_ulaw_is_half_the_size_of_pcm() -> None:
    twenty_ms = bytes(160)
    assert len(ulaw_to_pcm(twenty_ms)) == 320
    assert len(pcm_to_ulaw(bytes(320))) == 160


def test_silence_stays_silent() -> None:
    assert peak(ulaw_to_pcm(pcm_to_ulaw(bytes(320)))) == 0
    assert pcm_to_ulaw(bytes(4)) == b"\xff\xff"


def test_odd_length_pcm_is_refused() -> None:
    with pytest.raises(ValueError, match="even number"):
        pcm_to_ulaw(b"\x00\x01\x02")


# ---------------------------------------------------------------------------- resampling


@pytest.mark.parametrize(
    ("src", "dst"), [(8000, 16000), (16000, 8000), (48000, 16000), (24000, 16000), (8000, 24000)]
)
def test_resampling_keeps_the_length_and_the_pitch(src: int, dst: int) -> None:
    tone = sine(440, src, 0.5)
    out = resample(tone, src, dst)
    assert len(out) // 2 == len(tone) // 2 * dst // src
    # 440 Hz for half a second crosses zero about 440 times, whatever the rate.
    assert abs(zero_crossings(out) - 440) <= 3


def test_downsampling_damps_a_tone_above_the_new_limit() -> None:
    # 7 kHz can't exist at 8 kHz (its limit is 4 kHz); averaging should cut it down a lot.
    high = sine(7000, 48000, 0.2)
    assert peak(resample(high, 48000, 8000)) < peak(high) / 3


def test_resampling_at_the_same_rate_or_nothing_is_a_no_op() -> None:
    tone = sine(440, 8000, 0.1)
    assert resample(tone, 8000, 8000) == tone
    assert resample(b"", 8000, 16000) == b""
    with pytest.raises(ValueError):
        resample(tone, 0, 8000)


# ---------------------------------------------------------------------------- frames


def test_frame_sizes() -> None:
    assert frame_bytes(8000, sample_width=1) == 160  # 20 ms of phone μ-law
    assert frame_bytes(8000) == 320
    assert frame_bytes(16000) == 640


def test_frames_split_audio_and_keep_the_tail() -> None:
    parts = list(frames(bytes(500), 160))
    assert [len(p) for p in parts] == [160, 160, 160, 20]
    with pytest.raises(ValueError):
        list(frames(b"x", 0))


def test_the_framer_turns_pieces_of_any_size_into_exact_frames() -> None:
    framer = Framer(160)
    data = bytes(range(256)) * 3
    out: list[bytes] = []
    for piece in (data[:100], data[100:400], data[400:650], data[650:]):
        out += framer.push(piece)
    assert all(len(f) == 160 for f in out) and len(out) == len(data) // 160
    assert b"".join(out) + framer.flush() == data
    assert framer.flush() == b""


def test_chunk_duration() -> None:
    assert AudioChunk(bytes(320), 8000).duration_ms == 20
    assert AudioChunk(bytes(640), 16000).samples == 320


# ---------------------------------------------------------------------------- files


def test_wav_files_round_trip_and_are_recognised(tmp_path: Path) -> None:
    chunk = AudioChunk(sine(300, 8000, 0.1), 8000)
    path = tmp_path / "tone.wav"
    write_wav(path, chunk)
    assert read_wav(path) == chunk
    assert is_wav(path.read_bytes())
    assert not is_wav(chunk.pcm)


def ulaw_wav(data: bytes, rate: int = 8000, channels: int = 1) -> bytes:
    fmt = struct.pack("<HHIIHH", 7, channels, rate, rate * channels, channels, 8)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_a_ulaw_wav_is_read_as_pcm(tmp_path: Path) -> None:
    codes = pcm_to_ulaw(sine(300, 8000, 0.05))
    path = tmp_path / "phone.wav"
    path.write_bytes(ulaw_wav(codes))
    assert read_wav(path) == AudioChunk(ulaw_to_pcm(codes), 8000)


def test_stereo_or_non_wav_files_are_refused(tmp_path: Path) -> None:
    stereo = tmp_path / "stereo.wav"
    stereo.write_bytes(ulaw_wav(bytes(10), channels=2))
    with pytest.raises(ValueError, match="mono"):
        read_wav(stereo)
    raw = tmp_path / "raw.pcm"
    raw.write_bytes(bytes(100))
    with pytest.raises(ValueError, match="not a WAV"):
        read_wav(raw)


def test_a_ulaw_wav_is_written_as_it_came_and_read_back(tmp_path: Path) -> None:
    codes = pcm_to_ulaw(sine(300, 8000, 0.051))  # an odd number of bytes, padded in the file
    path = tmp_path / "phone.wav"
    write_ulaw_wav(path, codes)
    raw = path.read_bytes()
    assert is_wav(raw) and raw[20:22] == b"\x07\x00" and len(raw) % 2 == 0
    assert read_wav(path) == AudioChunk(ulaw_to_pcm(codes), 8000)
    assert wav_data(raw) == codes and wav_data(codes) == codes


def test_audio_in_a_calls_format_and_its_silence() -> None:
    chunk = AudioChunk(sine(300, 16000, 0.1), 16000)
    phone = in_format(chunk, PHONE)
    assert len(phone) == 800 and as_pcm(phone, PHONE) == ulaw_to_pcm(phone)
    assert in_format(chunk, BROWSER) == chunk.pcm and as_pcm(chunk.pcm, BROWSER) == chunk.pcm
    assert silence(PHONE, 160) == b"\xff" * 160 and silence(BROWSER, 640) == bytes(640)
    assert ulaw_to_pcm(silence(PHONE, 4)) == bytes(8)


def test_where_the_speech_is() -> None:
    quiet = bytes(2 * 1600)  # 0.1 s at 16 kHz
    speech = sine(200, 16000, 0.5)
    span = speech_span(quiet + speech + quiet + quiet, 16000)
    assert span is not None
    start, end = span
    assert start == pytest.approx(0.1, abs=0.02) and end == pytest.approx(0.6, abs=0.02)
    assert speech_span(quiet, 16000) is None
