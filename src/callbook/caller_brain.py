"""What a scripted caller knows, for answering the questions their fixed lines don't.

Each scripted call has the caller's lines, written to give everything up front and to work in any
order. But the receptionist sometimes asks what the next line doesn't answer: is this read-back
right, how is the surname spelled, a message or a person? Thursday's voice run lost five calls
that way, and that measured the script, not the receptionist (plan, section 10, fourth row). So a
script also says what the caller knows: their name and its spelling, number, booking reference,
bike, what they want and which they'd prefer, a message or a person. Only these may be said."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from callbook.tools import spelled_letters

FACT_FIELDS = ("name", "spelling", "phone", "reference", "bike", "wants", "prefers", "other")


@dataclass(frozen=True)
class CallerFacts:
    wants: str  # what they're calling for, with the day and time if they have one in mind
    name: str | None = None
    spelling: str | None = None  # the surname, letter by letter: S-P-R-O-C-K-E-T
    phone: str | None = None
    reference: str | None = None
    bike: str | None = None
    prefers: str | None = None  # a message or a person, if the receptionist offers both
    other: tuple[str, ...] = ()

    def text(self) -> str:
        """One fact a line, as the model playing the caller is given them."""
        lines = []
        if self.name:
            spelled = f", the surname spelled {self.spelling}" if self.spelling else ""
            lines.append(f"Name: {self.name}{spelled}")
        if self.phone:
            lines.append(f"Phone number: {self.phone}")
        if self.reference:
            lines.append(f"Booking reference: {self.reference}")
        if self.bike:
            lines.append(f"Bike: {self.bike}")
        lines.append(f"Wants: {self.wants}")
        if self.prefers:
            lines.append(f"Prefers: {self.prefers}")
        lines += [f"Also: {item}" for item in self.other]
        return "\n".join(lines)


def parse_facts(data: dict[str, Any]) -> CallerFacts:
    """A script's `caller` object. The spelling has to be the name's, letter by letter."""
    unknown = sorted(set(data) - set(FACT_FIELDS))
    if unknown:
        raise ValueError(f"unknown caller fact {unknown[0]!r}")

    def optional(key: str) -> str | None:
        value = data.get(key)
        return None if value is None else str(value)

    facts = CallerFacts(
        wants=str(data["wants"]),
        name=optional("name"),
        spelling=optional("spelling"),
        phone=optional("phone"),
        reference=optional("reference"),
        bike=optional("bike"),
        prefers=optional("prefers"),
        other=tuple(str(item) for item in data.get("other", [])),
    )
    if facts.spelling is not None:
        surname = (facts.name or "").split()[-1:] or [""]
        letters = spelled_letters(facts.spelling)
        if letters != "".join(ch for ch in surname[0] if ch.isalpha()).upper():
            raise ValueError(f"the spelling {facts.spelling!r} isn't the name {facts.name!r}")
    return facts
