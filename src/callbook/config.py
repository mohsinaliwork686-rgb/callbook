"""Settings, from environment variables. Every one has a default; see .env.example."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from callbook.claude import DEFAULT_MODEL, EFFORTS, THINKING


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    db_path: Path = Path("callbook.db")
    business_path: str | None = None
    model: str = DEFAULT_MODEL
    effort: str = "low"
    thinking: str = "adaptive"
    # Voice. Secrets stay out of the repr, so a settings object can be printed or logged.
    deepgram_api_key: str | None = field(default=None, repr=False)
    stt_model: str = "nova-3"
    tts_voice: str = "aura-2-thalia-en"
    endpointing_ms: int = 300
    utterance_end_ms: int = 1000
    # The web side.
    demo_token: str | None = field(default=None, repr=False)
    calls_per_hour: int = 20
    max_call_seconds: int = 300
    twilio_auth_token: str | None = field(default=None, repr=False)
    public_url: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        settings = cls(
            db_path=Path(env.get("CALLBOOK_DB") or "callbook.db"),
            business_path=env.get("CALLBOOK_BUSINESS") or None,
            model=env.get("CALLBOOK_MODEL") or DEFAULT_MODEL,
            effort=(env.get("CALLBOOK_EFFORT") or "low").lower(),
            thinking=(env.get("CALLBOOK_THINKING") or "adaptive").lower(),
            deepgram_api_key=env.get("DEEPGRAM_API_KEY") or None,
            stt_model=env.get("DEEPGRAM_STT_MODEL") or "nova-3",
            tts_voice=env.get("DEEPGRAM_TTS_VOICE") or "aura-2-thalia-en",
            endpointing_ms=_number(env, "CALLBOOK_ENDPOINTING_MS", 300, 10, 10_000),
            utterance_end_ms=_number(env, "CALLBOOK_UTTERANCE_END_MS", 1000, 1000, 5000),
            demo_token=env.get("CALLBOOK_DEMO_TOKEN") or None,
            calls_per_hour=_number(env, "CALLBOOK_CALLS_PER_HOUR", 20, 1, 10_000),
            max_call_seconds=_number(env, "CALLBOOK_MAX_CALL_SECONDS", 300, 10, 3600),
            twilio_auth_token=env.get("TWILIO_AUTH_TOKEN") or None,
            public_url=(env.get("CALLBOOK_PUBLIC_URL") or "").rstrip("/") or None,
        )
        if settings.effort not in EFFORTS:
            raise SettingsError(f"CALLBOOK_EFFORT must be one of {', '.join(EFFORTS)}")
        if settings.thinking not in THINKING:
            raise SettingsError(f"CALLBOOK_THINKING must be one of {', '.join(THINKING)}")
        if settings.public_url and not settings.public_url.startswith("https://"):
            raise SettingsError("CALLBOOK_PUBLIC_URL must start with https://")
        return settings


def _number(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    text = env.get(name) or ""
    if not text:
        return default
    try:
        value = int(text)
    except ValueError:
        raise SettingsError(f"{name} must be a whole number") from None
    if not low <= value <= high:
        raise SettingsError(f"{name} must be between {low:,} and {high:,}")
    return value
