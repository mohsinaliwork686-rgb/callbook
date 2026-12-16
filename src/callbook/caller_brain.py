"""What a scripted caller knows, for answering the questions their fixed lines don't.

Each scripted call has the caller's lines, written to give everything up front and to work in any
order. But the receptionist sometimes asks what the next line doesn't answer: is this read-back
right, how is the surname spelled, a message or a person? Thursday's voice run lost five calls
that way, and that measured the script, not the receptionist (plan, section 10, fourth row). So a
script also says what the caller knows: their name and its spelling, number, booking reference,
bike, what they want and which they'd prefer, a message or a person. Only these may be said.

After a reply that asks something, a model playing the caller (`ModelCaller`: Claude Haiku 5.5 at
low effort, whatever the receptionist runs on, so runs stay comparable) gets those facts, the
call so far and the next fixed line, and answers in one `<say>` tag: NEXT, for the fixed line, or
the caller's words instead. Only the tag is read. At low effort the model often writes its
reasoning as plain text, and on the first live voice run of 12 December that reasoning was
spoken to the receptionist ("The receptionist asked me to confirm and spell my surname. The next
scripted line ..."), so text outside the tag is never said, and an answer with no tag counts as
a failure. The fixed lines stay the backbone: the model only fills a gap, and at most
`MAX_EXTRA_LINES` times a call. Once no fixed line is left, a question has nothing else to
answer it, so the model may add `MAX_CLOSING_LINES` more. Only lines that are said count: on the
third live voice run of 12 December two callers' lines that weren't ready in time, and gave way
to the fixed line, still used up the limit, and the model wasn't asked about the read-back at the
end, with no fixed line left, so the caller hung up on it. If the model fails, the fixed line
goes. The text run and the voice run use the same `FollowUps`, and with `--fake` the caller is
`NextLine`, which always takes the fixed line.

In a voice run the caller's line has to be ready soon after the answer ends, and on the second
live run of 12 December one took 3 to 8 seconds to make (the model, then Aura), about 5 at the
median. The model's part of that is mostly what it writes, and nothing but the tag is used: so
thinking is off, it is asked for the tag alone, and `CALLER_MAX_TOKENS` is far above a tag of
two short sentences but cuts short an answer that runs on. One cut off inside its tag is a
failure, not words to say."""

from __future__ import annotations

import re
from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Protocol

from callbook.claude import DEFAULT_MODEL
from callbook.llm import LLM, LLMError, ModelRequest, TextDelta
from callbook.prices import model_cost
from callbook.tools import spelled_letters

MAX_EXTRA_LINES = 4  # lines the caller's model may add to one call
MAX_CLOSING_LINES = 2  # and more, once no fixed line is left to answer a question
CALLER_MODEL = DEFAULT_MODEL
CALLER_EFFORT = "low"
CALLER_THINKING = "disabled"
CALLER_MAX_TOKENS = 256
NEXT = "NEXT"

CALLER_INSTRUCTIONS = """\
You are playing a caller in a test of an automated phone receptionist for a bike repair shop. \
The caller's lines are scripted. After each reply from the receptionist, decide whether the \
caller's next scripted line answers it.

Write only your answer, in one <say> tag, with nothing before or after it: no reasoning, notes \
or explanation. Only what is inside the tag is said down the line; anything outside it is never \
heard.
- If the next scripted line answers what the receptionist just asked, or follows on naturally, \
write <say>NEXT</say>
- Otherwise put what the caller says instead in the tag, for example <say>Yes, that's \
right.</say>: plain spoken words, one or two short sentences, with no quotation marks, stage \
directions or reasons. The scripted line still comes after yours.
- Use only the caller's facts. Never make up anything that isn't in them: no other names, \
numbers, references, days, times, bikes or problems. If you're asked for something the facts \
don't have, say you don't know.
- You may say yes or no, spell the surname or the first name letter by letter, repeat the phone \
number or the booking reference, correct anything the receptionist got wrong (a misheard name, \
spelling, number, day or time), and choose between a message and being put through as the facts \
say. Check every name and spelling the receptionist says against the facts, the first name as \
well as the surname: Anna for Ana, or A-N-N-A, is wrong and needs correcting.
- When no scripted line is left, still answer a real question in the caller's words: say whether \
a read-back is right, give or confirm a spelling, choose between what is offered. Write \
<say>NEXT</say>, and the caller hangs up, only when the receptionist asks whether there's \
anything else, or says goodbye."""

# The receptionist saying goodbye.
_GOODBYE = re.compile(r"\b(?:good-?\s?bye|bye)\b", re.IGNORECASE)
# A reply that asks something: a question, or a request to spell, repeat or confirm.
_ASKS = re.compile(
    r"\?|\b(spell\w*|repeat|confirm|could you|can you|would you|please (?:give|tell|say))\b",
    re.IGNORECASE,
)
# The caller's words: the last <say> tag, closed or not.
_SAY = re.compile(r"<say>(.*?)(?:</say>|$)", re.IGNORECASE | re.DOTALL)
# A last <say> tag that is never closed.
_OPEN_TAG = re.compile(r"<say>(?:(?!</say>).)*$", re.IGNORECASE | re.DOTALL)

# What has been said on the call, in order: ("caller" or "receptionist", the words).
Said = Sequence[tuple[str, str]]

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
            spelled = [f"the first name spelled {first}" for first in self._first_spelled()]
            if self.spelling:
                spelled.append(f"the surname spelled {self.spelling}")
            lines.append(", ".join([f"Name: {self.name}", *spelled]))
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

    def _first_spelled(self) -> list[str]:
        """The first name letter by letter, as it is in the name, when there is a surname too.
        On 12 December the receptionist spelled Ana as "Anna, A-N-N-A", and the caller's model,
        given only the surname's spelling, let it pass; the booking was then under the wrong
        name."""
        words = (self.name or "").split()
        if len(words) < 2:
            return []
        return ["-".join(ch.upper() for ch in word if ch.isalpha()) for word in words[:1]]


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


def needs_answer(reply: str) -> bool:
    """Whether a reply asks the caller something, so the next fixed line may not fit it."""
    return bool(_ASKS.search(reply))


def hangs_up(facts: CallerFacts | None, reply: str) -> bool:
    """Whether the caller hangs up on this reply, with any lines left unsaid: a caller who is a
    person (one with facts; the robocall has none, and plays on) does once the receptionist says
    goodbye. On the text run of 12 December two callers went on after a goodbye with lines left
    over, and a booked call ended with the receptionist unsure what the caller wanted."""
    return facts is not None and bool(_GOODBYE.search(reply))


def caller_prompt(facts: CallerFacts, said: Said, next_line: str | None) -> str:
    call = "\n".join(f"{who.capitalize()}: {words}" for who, words in said)
    following = next_line if next_line else "(none: the script has ended)"
    return (
        f"<caller_facts>\n{facts.text()}\n</caller_facts>\n\n"
        f"<call_so_far>\n{call}\n</call_so_far>\n\n"
        f"<next_scripted_line>{following}</next_scripted_line>"
    )


def caller_request(facts: CallerFacts, said: Said, next_line: str | None) -> ModelRequest:
    """One question to the caller's model: a plain request, no tools, nothing cached."""
    return ModelRequest(
        system=[{"type": "text", "text": CALLER_INSTRUCTIONS}],
        messages=[{"role": "user", "content": caller_prompt(facts, said, next_line)}],
        tools=[],
    )


class NoAnswer(ValueError):
    """The model's answer had no <say> tag, so nothing in it can be said."""


def read_answer(text: str, *, cut_off: bool = False) -> str | None:
    """The caller's words from the model's answer, or None for the next fixed line (NEXT). Only
    the last <say> tag counts; reasoning around it is dropped. NoAnswer if there's no tag, or
    nothing in it, or the answer was `cut_off` (at max_tokens) inside it."""
    tags = _SAY.findall(text)
    if not tags:
        raise NoAnswer(f"no <say> tag in the caller model's answer: {_preview(text)}")
    if cut_off and _OPEN_TAG.search(text):
        raise NoAnswer(f"the caller model's answer was cut off in its <say> tag: {_preview(text)}")
    words = " ".join(tags[-1].split())
    if words.lower().startswith("caller:"):
        words = words[len("caller:") :].strip()
    words = words.strip("\"'“”")
    if not words.strip(" .:!,"):
        raise NoAnswer("an empty <say> tag in the caller model's answer")
    return None if words.strip(" .:!,").upper() == NEXT else words


def _preview(text: str, limit: int = 80) -> str:
    text = " ".join(text.split())
    return repr(text if len(text) <= limit else text[: limit - 3] + "...")


class CallerBrain(Protocol):
    async def answer(self, facts: CallerFacts, said: Said, next_line: str | None) -> str | None:
        """What the caller says to the receptionist's last reply in place of `next_line`, or
        None for that line."""
        ...


class NextLine:
    """The caller for --fake runs: always the fixed line, at no cost."""

    def __init__(self) -> None:
        self.asked = 0

    async def answer(self, facts: CallerFacts, said: Said, next_line: str | None) -> str | None:
        self.asked += 1
        return None


class ModelCaller:
    """A model playing the caller. Its spend goes through whatever meter wraps `llm`; it isn't
    part of the receptionist's call log."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.asked = 0
        self.cost = 0.0
        self.failures: list[str] = []

    async def answer(self, facts: CallerFacts, said: Said, next_line: str | None) -> str | None:
        self.asked += 1
        request = caller_request(facts, said, next_line)
        parts: list[str] = []
        stop: str | None = None
        try:
            async with aclosing(self.llm.stream(request)) as events:
                async for event in events:
                    if isinstance(event, TextDelta):
                        parts.append(event.text)
                    else:
                        self.cost += model_cost(event.model, event.usage) or 0.0
                        stop = event.stop_reason
        except LLMError as exc:
            self.failures.append(str(exc))
            return None  # the fixed line, then
        try:
            return read_answer("".join(parts), cut_off=stop == "max_tokens")
        except NoAnswer as exc:
            self.failures.append(str(exc))
            return None


@dataclass
class FollowUps:
    """One call's use of the caller's model: asked only after a reply that asks something, and
    adding at most `limit` lines, and `closing` more once no fixed line is left (`next_line` is
    None). A line given up unsaid is handed back (`unsaid`), so it doesn't count."""

    brain: CallerBrain
    facts: CallerFacts | None
    limit: int = MAX_EXTRA_LINES
    closing: int = MAX_CLOSING_LINES
    asked: int = 0
    added: int = 0

    async def answer(self, said: Said, reply: str, next_line: str | None) -> str | None:
        limit = self.limit + (self.closing if next_line is None else 0)
        if self.facts is None or self.added >= limit or not needs_answer(reply):
            return None
        if hangs_up(self.facts, reply):
            return None
        self.asked += 1
        line = await self.brain.answer(self.facts, said, next_line)
        if line and next_line is not None and _words(line) == _words(next_line):
            return None  # the fixed line itself, written out: say it, from its own audio
        if line:
            self.added += 1
        return line

    def unsaid(self) -> None:
        """A line `answer` gave was never said (in a voice call, it wasn't ready in time, the
        answer it was for was cut off, or Aura couldn't say it): it doesn't count."""
        self.added = max(0, self.added - 1)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())
