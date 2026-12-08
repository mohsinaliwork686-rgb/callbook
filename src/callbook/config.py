"""Settings, from environment variables. Every one has a default; see .env.example."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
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

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        settings = cls(
            db_path=Path(env.get("CALLBOOK_DB") or "callbook.db"),
            business_path=env.get("CALLBOOK_BUSINESS") or None,
            model=env.get("CALLBOOK_MODEL") or DEFAULT_MODEL,
            effort=(env.get("CALLBOOK_EFFORT") or "low").lower(),
            thinking=(env.get("CALLBOOK_THINKING") or "adaptive").lower(),
        )
        if settings.effort not in EFFORTS:
            raise SettingsError(f"CALLBOOK_EFFORT must be one of {', '.join(EFFORTS)}")
        if settings.thinking not in THINKING:
            raise SettingsError(f"CALLBOOK_THINKING must be one of {', '.join(THINKING)}")
        return settings
