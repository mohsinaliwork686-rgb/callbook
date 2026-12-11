"""Deepgram streaming messages in the documented shapes, for tests and hand-written replays."""

from __future__ import annotations

from typing import Any


def results(
    text: str,
    *,
    final: bool,
    speech_final: bool = False,
    start: float = 0.0,
    end: float = 1.0,
    confidence: float = 0.98,
) -> dict[str, Any]:
    """A `Results` message: the transcript, its words with times, and the two flags."""
    words = text.split()
    span = (end - start) / max(1, len(words))
    return {
        "type": "Results",
        "channel_index": [0, 1],
        "start": start,
        "duration": end - start,
        "is_final": final,
        "speech_final": speech_final,
        "channel": {
            "alternatives": [
                {
                    "transcript": text,
                    "confidence": confidence,
                    "words": [
                        {
                            "word": w.lower().strip(",.?!"),
                            "start": start + i * span,
                            "end": start + (i + 1) * span,
                            "confidence": 0.98,
                            "punctuated_word": w,
                        }
                        for i, w in enumerate(words)
                    ],
                }
            ]
        },
    }


def utterance_end(last_word_end: float) -> dict[str, Any]:
    return {"type": "UtteranceEnd", "channel": [0, 1], "last_word_end": last_word_end}


def speech_started(timestamp: float) -> dict[str, Any]:
    return {"type": "SpeechStarted", "channel": [0], "timestamp": timestamp}
