"""The 30 scripted calls, measured: in text against Claude, and by voice through the live
pipeline (plan, section 5i).

**Text mode** (`callbook eval`) sends each script's caller lines to the conversation as typed
text. With `--fake` the model's side is each script's own replies, which is how CI runs them and
costs nothing. Without it the lines go to Claude, and the end state is checked against the diary
and the call log, never the wording.

**Voice mode** (`callbook eval --voice`) plays each call down a live line in real time: the
caller's lines as Aura spoke them (voices.py), at speaking speed with silence between, into
Deepgram's streaming speech-to-text, the turns it hears into the conversation with Claude, the
reply's sentences into Aura's streaming voice, and its audio back to a simulated caller who plays
it in real time and answers when it ends (caller.py). The session's stage times give the time to
first sound for every turn, and the caller's side gives their own view of the wait. A few calls'
provider streams are recorded for the replay tests (recording.py).

Both are paid, so each prints an estimate and sends nothing without `--yes`, and each has hard
caps (spend.py): the run stops before any request that could take Claude or Deepgram past them.
Results go to eval/results/ (results.py), scrubbed."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol, TextIO

import anthropic
import httpx2

from callbook.audio import AudioFormat
from callbook.brain import MAX_MODEL_CALLS, STILL_THERE, Conversation, system_prompt
from callbook.business import Business
from callbook.caller import ANSWER_PAUSE, OWN_LINE_SECONDS, Line, SaidLine, VoiceCaller
from callbook.caller_brain import (
    CALLER_EFFORT,
    CALLER_MAX_TOKENS,
    CALLER_MODEL,
    CALLER_THINKING,
    MAX_CLOSING_LINES,
    MAX_EXTRA_LINES,
    CallerBrain,
    FollowUps,
    ModelCaller,
    NextLine,
    caller_request,
    needs_answer,
)
from callbook.calls import CallLog, CallRecord
from callbook.claude import DEFAULT_MODEL, MAX_TOKENS, ClaudeLLM, claude_client, has_credentials
from callbook.clock import FixedClock, SystemClock
from callbook.config import Settings
from callbook.listen import (
    CallerFinished,
    DeepgramListener,
    Listener,
    ListenError,
    Recorded,
    TurnDetector,
)
from callbook.llm import LLM, ModelRequest, Usage
from callbook.prices import CHECKED, CLAUDE_SOURCE, DEEPGRAM_SOURCE, model_cost
from callbook.recording import RECORDED, RecordingSocket, RecordingTransport, write_recorded_call
from callbook.results import (
    RESULTS,
    call_numbers,
    describe_run,
    expected_text,
    harness_text,
    results_name,
    summarise,
    transcript,
    voice_turns,
    write_results,
)
from callbook.scripts import CallScript, ScriptRun, check, prepare_store, run_script
from callbook.session import SILENCE_SECONDS, CallSession
from callbook.sockets import Socket, connect
from callbook.speak import DeepgramSpeaker, Speaker, SpeakError, speak_url
from callbook.spend import (
    Budget,
    BudgetStop,
    MeteredLLM,
    MeteredSpeaker,
    NoPrice,
    listening_cost,
    request_tokens,
    speech_cost,
    worst_model_cost,
)
from callbook.tools import tool_schemas
from callbook.voices import (
    AUDIO,
    CALLER_VOICES,
    CHANNELS,
    CHARACTERS_PER_SECOND,
    AuraRest,
    SpokenLines,
    Synthesize,
    aura_rest,
    caller_voice,
    line_audio,
    read_manifest,
)

NO_CREDENTIALS = (
    "callbook eval talks to Claude and needs ANTHROPIC_API_KEY in the environment "
    "(or an `ant auth login` profile).\nTo run the scripted calls without a key: "
    "callbook eval --fake"
)
NO_DEEPGRAM = (
    "callbook eval --voice needs DEEPGRAM_API_KEY in the environment as well (read it into the "
    "shell with `read -s`, never from a file)"
)

# Every voice call's provider streams are kept here, a folder per run named after its results file,
# for looking into what happened. They stay out of git: only the replay fixtures are committed.
RECORDINGS = Path("eval/recordings")

# For the estimates only, guesses rather than measurements: what one model call writes (low
# effort's thinking, then a sentence or a tool call), what a tool result adds to the next
# request, and how much longer Claude's replies are than the scripts' own.
EXPECTED_OUTPUT_TOKENS = 250
TOOL_RESULT_TOKENS = 150
REPLY_MARGIN = 1.5
# Seconds a voice turn adds on top of the audio: the end-of-speech wait and the answer's delay.
TURN_OVERHEAD_SECONDS = 2.0
# The caller's model, also guesses: what one answer writes (its <say> tag alone, NEXT or a short
# line, though it may still reason first), and how many lines it adds to a call that has caller
# facts. Thursday's run lost
# five calls in thirty to a question the next line didn't answer, and the read-back now asks for
# the surname's spelling, so one a call errs high; the cap allows MAX_EXTRA_LINES, and
# MAX_CLOSING_LINES more once the script is over. Each added line is a short answer ("Yes, it's
# P-E-D-A-L.") and gets a reply of about a sentence and a half.
CALLER_OUTPUT_TOKENS = 150
EXPECTED_ADDED_LINES = 1
ADDED_LINE_CHARACTERS = 30
ADDED_REPLY_CHARACTERS = 90


# ---------------------------------------------------------------------------- estimates


@dataclass(frozen=True)
class ClaudeEstimate:
    model_calls: int  # the receptionist's, the turns the caller's model adds included
    input_tokens: int
    output_tokens: int
    cost: float  # with the cache working as planned; everything below is part of it
    uncached_cost: float
    worst_cost: float
    caller_calls: int = 0  # the caller's model, asked after each reply that asks something
    added_lines: int = 0  # what it is expected to add
    caller_cost: float = 0.0


@dataclass(frozen=True)
class _Turn:
    caller: str
    model_calls: int
    reply: str  # what the receptionist says to it, as the script has it


# A line the caller's model adds, and the receptionist's answer to it, which asks something.
_ADDED = _Turn("x" * ADDED_LINE_CHARACTERS, 1, "Is that right? " + "y" * ADDED_REPLY_CHARACTERS)


def _turns(script: CallScript) -> tuple[list[_Turn], int]:
    """The turns that go to the receptionist's model, and how many of them are expected: the
    script's own lines, then the lines the caller's model is expected to add, then those it may
    add (last, where the prompts are longest, so the estimate errs high)."""
    turns = [
        _Turn(t.caller, max(1, len(t.replies)), " ".join(r.text for r in t.replies))
        for t in script.turns
        if t.caller.strip()  # a silence gets a fixed line, not a model call
    ]
    if script.caller is None:
        return turns, len(turns)
    most = MAX_EXTRA_LINES + MAX_CLOSING_LINES
    return turns + [_ADDED] * most, len(turns) + EXPECTED_ADDED_LINES


def claude_estimate(
    scripts: Sequence[CallScript], business: Business, model: str = DEFAULT_MODEL
) -> ClaudeEstimate:
    """Model calls as each script's own replies have them, and a turn more for each line the
    caller's model is expected to add. Priced two ways: with the cache as planned (section 5f:
    each call's first request writes its prompt to the cache, and every later one reads what came
    before and writes only what is new), and with no caching at all. And the worst case, which the
    cap is there for: every turn using all its model calls and each call its whole max_tokens,
    uncached, with the caller's model adding all the lines it may."""
    tools = tool_schemas([s.id for s in business.services])
    calls = inputs = outputs = 0
    planned = uncached = worst = 0.0
    caller_calls = added_lines = 0
    caller_cost = 0.0
    for script in scripts:
        base = request_tokens(ModelRequest(system_prompt(business, script.now), [], tools))
        history = worst_history = 0
        previous = 0  # the last request's prompt, which the next one reads from the cache
        turns, expected = _turns(script)
        if script.caller is not None:
            asked, cost, caller_worst = _caller_estimate(script, business, turns, expected)
            caller_calls += asked
            caller_cost += cost
            worst += caller_worst
            added_lines += EXPECTED_ADDED_LINES
        for number, turn in enumerate(turns):
            said = round(len(turn.caller) / 3) + 10
            worst_history += said
            for _ in range(MAX_MODEL_CALLS):
                worst += worst_model_cost(model, base + worst_history, MAX_TOKENS)
                worst_history += MAX_TOKENS + TOOL_RESULT_TOKENS
            if number >= expected:
                continue  # a line the caller's model may add, but isn't expected to
            history += said
            n = turn.model_calls
            for i in range(n):
                prompt = base + history
                calls += 1
                inputs += prompt
                outputs += EXPECTED_OUTPUT_TOKENS
                # Priced call by call: the long-prompt rate depends on each prompt alone.
                planned += _priced(
                    model,
                    Usage(
                        output_tokens=EXPECTED_OUTPUT_TOKENS,
                        cache_read_tokens=previous,
                        cache_write_tokens=prompt - previous,
                    ),
                )
                uncached += _priced(
                    model, Usage(input_tokens=prompt, output_tokens=EXPECTED_OUTPUT_TOKENS)
                )
                previous = prompt
                history += EXPECTED_OUTPUT_TOKENS + (TOOL_RESULT_TOKENS if i < n - 1 else 0)
    return ClaudeEstimate(
        calls,
        inputs,
        outputs,
        planned + caller_cost,
        uncached + caller_cost,
        worst,
        caller_calls,
        added_lines,
        caller_cost,
    )


def _caller_estimate(
    script: CallScript, business: Business, turns: Sequence[_Turn], expected: int
) -> tuple[int, float, float]:
    """The caller's model on one call: how often it is asked (after each reply that asks
    something, unless a silence comes next), what that costs, and the worst: asked after every
    reply, the lines it may add included, each answer its whole max_tokens."""
    facts = script.caller
    assert facts is not None
    # A scripted line followed by a silence: the caller's model isn't asked after its reply.
    numbers = [n for n, t in enumerate(script.turns) if t.caller.strip()]
    before_silence = {
        index
        for index, n in enumerate(numbers)
        if n + 1 < len(script.turns) and not script.turns[n + 1].caller.strip()
    }
    said: list[tuple[str, str]] = [("receptionist", business.greeting)]
    asked = 0
    cost = worst = 0.0
    for index, turn in enumerate(turns):
        said += [("caller", turn.caller), ("receptionist", turn.reply)]
        if index in before_silence:
            continue
        prompt = request_tokens(caller_request(facts, said, turn.caller))
        worst += worst_model_cost(CALLER_MODEL, prompt, CALLER_MAX_TOKENS)
        if index < expected and needs_answer(turn.reply):
            asked += 1
            usage = Usage(input_tokens=prompt, output_tokens=CALLER_OUTPUT_TOKENS)
            cost += _priced(CALLER_MODEL, usage)
    return asked, cost, worst


def _priced(model: str, usage: Usage) -> float:
    cost = model_cost(model, usage)
    if cost is None:
        raise NoPrice(f"no price for {model}: add it to prices.py from the pricing page first")
    return cost


@dataclass(frozen=True)
class SpeechEstimate:
    seconds: float
    characters: int  # the receptionist's voice
    cost: float  # everything below included
    caller_characters: int = 0  # the lines the caller's model adds, spoken at run time


def speech_estimate(
    scripts: Sequence[CallScript], business: Business, audio_root: Path, settings: Settings
) -> SpeechEstimate:
    """Speech-to-text hears the whole call, silence included, as a microphone sends it; the
    voice speaks the greeting, every reply and any silence prompt. A line the caller's model is
    expected to add is a turn more, and Aura speaks it during the call."""
    lengths = {
        (e["call"], e["turn"]): max((f["seconds"] for f in e["files"].values()), default=0.0)
        for e in read_manifest(audio_root)["lines"]
    }
    seconds = 0.0
    characters = caller_characters = 0
    for script in scripts:
        if script.caller is not None:
            reply = round(ADDED_REPLY_CHARACTERS * REPLY_MARGIN)
            caller_characters += ADDED_LINE_CHARACTERS * EXPECTED_ADDED_LINES
            characters += reply * EXPECTED_ADDED_LINES
            seconds += EXPECTED_ADDED_LINES * (
                ANSWER_PAUSE
                + (ADDED_LINE_CHARACTERS + reply) / CHARACTERS_PER_SECOND
                + TURN_OVERHEAD_SECONDS
            )
        characters += len(business.greeting)
        seconds += len(business.greeting) / CHARACTERS_PER_SECOND
        for number, turn in enumerate(script.turns, start=1):
            if not turn.caller.strip():
                characters += len(STILL_THERE)
                seconds += SILENCE_SECONDS + len(STILL_THERE) / CHARACTERS_PER_SECOND
                continue
            spoken = lengths.get((script.id, number), len(turn.caller) / CHARACTERS_PER_SECOND)
            reply = round(sum(len(r.text) for r in turn.replies) * REPLY_MARGIN)
            characters += reply
            seconds += ANSWER_PAUSE + spoken + TURN_OVERHEAD_SECONDS
            seconds += reply / CHARACTERS_PER_SECOND
    cost = listening_cost(seconds, settings.stt_model) + speech_cost(characters, settings.tts_voice)
    cost += speech_cost(caller_characters, CALLER_VOICES[0])
    return SpeechEstimate(seconds, characters, cost, caller_characters)


def describe_claude(est: ClaudeEstimate, model: str, cap: float) -> list[str]:
    lines = [
        f"  Claude ({model}): about {est.model_calls} model calls, {est.input_tokens:,} tokens "
        f"in and {est.output_tokens:,} out",
    ]
    if est.caller_calls:
        lines.append(
            f"    the caller's model ({CALLER_MODEL}, {CALLER_EFFORT} effort, thinking "
            f"{CALLER_THINKING}): asked about "
            f"{_count(est.caller_calls, 'time')}, after replies that ask something, about "
            f"${est.caller_cost:.3f}; about {_count(est.added_lines, 'line')} of its own expected "
            f"(at most {MAX_EXTRA_LINES} a call, and {MAX_CLOSING_LINES} more once the script "
            "is over), each a model call more, counted above"
        )
    return lines + [
        f"    about ${est.cost:.3f} in all with the prompt cache working as planned, "
        f"${est.uncached_cost:.3f} if nothing were cached; at most ${est.worst_cost:.2f} if "
        "every turn used all its model calls and tokens",
        f"    hard cap ${cap:.2f} (--max-claude): the run stops before any model call that "
        "could pass it",
    ]


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def describe_speech(est: SpeechEstimate, settings: Settings, cap: float) -> list[str]:
    stt = listening_cost(est.seconds, settings.stt_model)
    tts = speech_cost(est.characters, settings.tts_voice)
    lines = [
        f"  Deepgram: about {est.seconds / 60:.1f} minutes heard by {settings.stt_model} "
        f"(${stt:.3f}) and {est.characters:,} characters spoken by {settings.tts_voice} "
        f"(${tts:.3f}), about ${est.cost:.3f} of credit",
    ]
    if est.caller_characters:
        caller = speech_cost(est.caller_characters, CALLER_VOICES[0])
        lines.append(
            f"    and about {est.caller_characters:,} characters of lines the caller's model "
            f"adds, spoken by Aura's REST endpoint during the calls (${caller:.4f}, in the total)"
        )
    return lines + [
        f"    hard cap ${cap:.2f} (--max-deepgram): the run stops before any audio or "
        "sentence that would pass it",
    ]


# ---------------------------------------------------------------------------- shared


def settings_data(settings: Settings, *, voice: bool) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": settings.model,
        "effort": settings.effort,
        "thinking": settings.thinking,
        "max_tokens": MAX_TOKENS,
    }
    if voice:
        data |= {
            "stt_model": settings.stt_model,
            "tts_voice": settings.tts_voice,
            "endpointing_ms": settings.endpointing_ms,
            "utterance_end_ms": settings.utterance_end_ms,
            "silence_seconds": SILENCE_SECONDS,
        }
    return data


def variant(settings: Settings, *, voice: bool) -> list[str]:
    """What sets this run apart from the defaults, for its file name."""
    out = []
    if settings.model != DEFAULT_MODEL:
        out.append(settings.model)
    if settings.effort != "low":
        out.append(f"effort-{settings.effort}")
    if settings.thinking != "adaptive":
        out.append(f"thinking-{settings.thinking}")
    if voice and settings.endpointing_ms != 300:
        out.append(f"endpointing-{settings.endpointing_ms}")
    if voice and settings.utterance_end_ms != 1000:
        out.append(f"utterance-end-{settings.utterance_end_ms}")
    return out


def prices_data() -> dict[str, Any]:
    return {"checked": CHECKED, "claude": CLAUDE_SOURCE, "deepgram": DEEPGRAM_SOURCE}


# ---------------------------------------------------------------------------- text mode


def run_text_eval(
    scripts: Sequence[CallScript],
    settings: Settings,
    business: Business,
    out: TextIO,
    *,
    fake: bool,
    yes: bool = False,
    sample: bool = False,
    max_claude: float = 0.50,
    results: Path = RESULTS,
    today: date | None = None,
    client: anthropic.AsyncAnthropic | None = None,
    caller_client: anthropic.AsyncAnthropic | None = None,
) -> int:
    """Every scripted call in text, each with a fresh diary, every call logged. The model
    playing the caller uses `caller_client` if given (tests), else the same client."""
    if fake:
        return _text_fake(scripts, settings, business, out)
    est = claude_estimate(scripts, business, settings.model)
    out.write(f"text eval: {len(scripts)} scripted calls\n")
    out.write("\n".join(describe_claude(est, settings.model, max_claude)) + "\n")
    if not yes:
        out.write("nothing was sent; run again with --yes to make the calls\n")
        return 0
    if client is None and not has_credentials():
        print(NO_CREDENTIALS, file=sys.stderr)
        return 2
    log = CallLog(settings.db_path, _log_clock(business))
    budget = Budget({"claude": max_claude})
    calls: list[dict[str, Any]] = []

    async def go() -> None:
        live = client or claude_client()
        caller = caller_model(caller_llm(caller_client or live), budget)
        for script in scripts:
            llm = MeteredLLM(
                ClaudeLLM(
                    live, model=settings.model, effort=settings.effort, thinking=settings.thinking
                ),
                budget,
                max_tokens=MAX_TOKENS,
            )
            spent, failed = caller.cost, len(caller.failures)
            try:
                run = await _run_text(script, llm, business, log, caller)
            except BudgetStop:
                return
            calls.append(
                _text_call(script, run, log, llm, caller.cost - spent, caller.failures[failed:])
            )
            _progress(out, calls[-1])

    asyncio.run(go())
    today = today or date.today()
    named = variant(settings, voice=False)
    data: dict[str, Any] = {
        "kind": "text",
        "channel": None,
        "measured": today.isoformat(),
        "variant": named,
        "sample": sample,
        "settings": settings_data(settings, voice=False),
        "prices": prices_data(),
        "estimate": asdict(est),
        "spend": budget.summary(),
        "stopped": budget.stopped,
        "calls": calls,
        "summary": summarise(calls, voice=False),
    }
    path = results / results_name("text", today, variant=named, sample=sample)
    removed = write_results(path, data)
    _finish(out, data, path, removed)
    return 0 if calls and all(c["passed"] for c in calls) and not budget.stopped else 1


def caller_llm(client: anthropic.AsyncAnthropic) -> LLM:
    """The model playing the caller (caller_brain.py), whatever model the receptionist runs on."""
    return ClaudeLLM(
        client,
        model=CALLER_MODEL,
        effort=CALLER_EFFORT,
        thinking=CALLER_THINKING,
        max_tokens=CALLER_MAX_TOKENS,
    )


def caller_model(llm: LLM, budget: Budget) -> ModelCaller:
    """The caller's model on the same spend meter as the receptionist."""
    return ModelCaller(MeteredLLM(llm, budget, max_tokens=CALLER_MAX_TOKENS))


async def _run_text(
    script: CallScript, llm: LLM, business: Business, log: CallLog, brain: CallerBrain
) -> ScriptRun:
    with tempfile.TemporaryDirectory() as tmp:
        return await run_script(
            script,
            llm=llm,
            business=business,
            store_path=Path(tmp) / "diary.db",
            log=log,
            brain=brain,
        )


def caller_lines_data(run: ScriptRun, cost: float, failures: Sequence[str] = ()) -> dict[str, Any]:
    """Each line the caller said, marked when their model added it, and what that model did:
    `failures` are its answers that couldn't be used (an error, or no <say> tag), each of which
    left the fixed line to go instead."""
    added = sum(1 for line in run.lines if line.generated)
    return {
        "lines": [
            {"turn": line.turn, "said": line.text, "generated": line.generated}
            for line in run.lines
        ],
        "caller_model": {
            "asked": run.asked,
            "lines_added": added,
            "failures": len(failures),
            "cost_usd": round(cost, 6),
        },
        "caller_problems": [f"the caller's model: {failure}" for failure in failures],
    }


def _text_call(
    script: CallScript,
    run: ScriptRun,
    log: CallLog,
    llm: MeteredLLM,
    caller_cost: float,
    caller_failures: Sequence[str] = (),
) -> dict[str, Any]:
    record = log.get(run.call_id)
    assert record is not None
    return {
        "id": script.id,
        "category": script.category,
        "description": script.description,
        "expected": expected_text(script.expect),
        "outcome": run.outcome,
        "passed": run.passed,
        "problems": run.problems,
        **call_numbers(record),
        "unmetered_model_calls": llm.unmetered,
        "first_text_ms": [round(ms, 1) for ms in record.turn_latencies()],
        **caller_lines_data(run, caller_cost, caller_failures),
        "transcript": transcript(record, generated=[line.generated for line in run.lines]),
    }


def _text_fake(
    scripts: Sequence[CallScript], settings: Settings, business: Business, out: TextIO
) -> int:
    log = CallLog(settings.db_path, _log_clock(business))

    async def go() -> list[ScriptRun]:
        runs = []
        for script in scripts:
            # The caller's side runs the same way, with a caller who keeps to their lines.
            run = await _run_text(script, script.fake_llm(), business, log, NextLine())
            verdict = "pass" if run.passed else "FAIL"
            out.write(f"{verdict}  {script.category:<12} {script.id:<36} {run.outcome}\n")
            for problem in run.problems:
                out.write(f"      {problem}\n")
            out.flush()
            runs.append(run)
        return runs

    runs = asyncio.run(go())
    passed = sum(1 for run in runs if run.passed)
    out.write(
        f"\n{passed} of {len(runs)} scripted calls reached the expected end state, with the "
        "scripted model replies. Each call is in the log: callbook calls\n"
    )
    return 0 if passed == len(runs) else 1


# ---------------------------------------------------------------------------- voice mode


class VoiceServices(Protocol):
    """Where a voice call's ears, mouth and model come from. Live: Deepgram and Claude."""

    stt_model: str
    tts_voice: str

    async def listener(self, audio_format: AudioFormat) -> Listener: ...

    def speaker(self, audio_format: AudioFormat, log: list[dict[str, Any]] | None) -> Speaker: ...

    def llm(self, sink: list[dict[str, Any]] | None) -> LLM: ...

    def caller_llm(self) -> LLM: ...

    def synthesize(self, text: str, voice: str, audio_format: AudioFormat) -> bytes: ...

    def close(self) -> None: ...


class LiveServices:
    """Deepgram's streaming speech-to-text and Aura, and Claude through an HTTP transport that
    can keep the response streams of the calls being recorded. The caller's model has a client
    of its own, so its requests never land in a recording of the receptionist's, and the lines
    it adds are spoken by Aura's REST endpoint."""

    def __init__(
        self,
        settings: Settings,
        *,
        connect: Callable[..., Awaitable[Socket]] = connect,
        transport: RecordingTransport | None = None,
        caller_transport: httpx2.AsyncBaseTransport | None = None,
        synthesize: Synthesize | None = None,
    ) -> None:
        if not settings.deepgram_api_key:
            raise ValueError("the voice run needs DEEPGRAM_API_KEY")
        self.settings = settings
        self.key = settings.deepgram_api_key
        self.connect = connect
        self.stt_model = settings.stt_model
        self.tts_voice = settings.tts_voice
        self.transport = transport or RecordingTransport()
        self.client = claude_client(
            http_client=anthropic.DefaultAsyncHttpxClient(transport=self.transport)
        )
        self.caller_client = (
            claude_client()
            if caller_transport is None
            else claude_client(
                http_client=anthropic.DefaultAsyncHttpxClient(transport=caller_transport)
            )
        )
        # Short: a line that won't come is dropped for the fixed line, not waited on. One client,
        # its connection kept open from line to line, for the whole run.
        self.aura = synthesize or aura_rest(self.key, timeout=10.0)

    async def listener(self, audio_format: AudioFormat) -> Listener:
        s = self.settings
        return await DeepgramListener.open(
            self.key,
            audio_format,
            model=s.stt_model,
            endpointing_ms=s.endpointing_ms,
            utterance_end_ms=s.utterance_end_ms,
            connect=self.connect,
        )

    def speaker(self, audio_format: AudioFormat, log: list[dict[str, Any]] | None) -> Speaker:
        url = speak_url(
            voice=self.tts_voice,
            encoding=audio_format.encoding,
            sample_rate=audio_format.sample_rate,
        )
        headers = {"Authorization": f"Token {self.key}"}

        async def open_socket() -> Socket:
            socket = await self.connect(url, headers)
            return socket if log is None else RecordingSocket(socket, log)

        return DeepgramSpeaker(open_socket, voice=self.tts_voice)

    def llm(self, sink: list[dict[str, Any]] | None) -> LLM:
        self.transport.sink = sink
        s = self.settings
        return ClaudeLLM(self.client, model=s.model, effort=s.effort, thinking=s.thinking)

    def caller_llm(self) -> LLM:
        return caller_llm(self.caller_client)

    def synthesize(self, text: str, voice: str, audio_format: AudioFormat) -> bytes:
        return self.aura(text, voice, audio_format)

    def close(self) -> None:
        if isinstance(self.aura, AuraRest):
            self.aura.close()


@dataclass
class VoiceRunOptions:
    channel: str = "browser"
    audio: Path = AUDIO
    # Calls also written over their replay fixtures (tests/fixtures/recorded), only when named
    # (--record), so a run never replaces a fixture by accident.
    record: Sequence[str] = ()
    record_to: Path = RECORDED
    recordings: Path | None = RECORDINGS  # where every call is recorded; None for nowhere
    silence_seconds: float = SILENCE_SECONDS
    max_call_seconds: float = 300.0
    speed: float = 1.0  # 1.0 is real time; tests run faster
    # How long after an answer ends a line of the caller's own may still take to be made.
    own_line_seconds: float = OWN_LINE_SECONDS


async def voice_call(
    script: CallScript,
    *,
    services: VoiceServices,
    business: Business,
    log: CallLog,
    budget: Budget,
    settings: Settings,
    options: VoiceRunOptions,
    today: date,
    caller_brain: ModelCaller | None = None,
    keep: Path | None = None,
) -> dict[str, Any] | None:
    """One scripted call by voice. None if the spend cap stopped it. With `caller_brain`, the
    caller answers what their fixed lines don't, in lines Aura speaks there and then. The call's
    provider streams are recorded into `keep`, and into the fixtures if it is one of them."""
    audio_format = CHANNELS[options.channel]
    audio = {
        number: line_audio(options.audio, script.id, number, audio_format)
        for number, turn in enumerate(script.turns, start=1)
        if turn.caller.strip()
    }
    folders = [] if keep is None else [keep / script.id]
    if script.id in options.record:
        folders.append(options.record_to / script.id)
    recording = bool(folders)
    sink: list[dict[str, Any]] | None = [] if recording else None
    speak_log: list[dict[str, Any]] | None = [] if recording else None
    llm = MeteredLLM(services.llm(sink), budget, max_tokens=MAX_TOKENS)
    listener = await services.listener(audio_format)
    speaker = MeteredSpeaker(
        services.speaker(audio_format, speak_log), budget, voice=services.tts_voice
    )
    with tempfile.TemporaryDirectory() as tmp:
        clock = FixedClock(script.now)
        store = prepare_store(script, business, Path(tmp) / "diary.db", clock)
        conversation = Conversation(
            business=business,
            store=store,
            llm=llm,
            recorder=log.start(options.channel, caller=f"script: {script.id}"),
            clock=clock,
        )
        line = Line(audio_format, speed=options.speed)
        session = CallSession(
            conversation,
            listener,
            speaker,
            line,
            silence_seconds=options.silence_seconds,
            max_seconds=options.max_call_seconds,
            stt_model=services.stt_model,
            tts_voice=services.tts_voice,
        )
        line.session = session

        def meter(seconds: float) -> None:
            budget.spend("deepgram", listening_cost(seconds, services.stt_model))

        follow = None if caller_brain is None else FollowUps(caller_brain, script.caller)
        spoken = SpokenLines(
            services.synthesize, caller_voice(options.audio, script.id), audio_format, budget
        )
        asked_before = 0.0 if caller_brain is None else caller_brain.cost
        failed_before = 0 if caller_brain is None else len(caller_brain.failures)
        caller = VoiceCaller(
            script,
            audio,
            line,
            session,
            on_frame=meter,
            speed=options.speed,
            follow=follow,
            synthesize=spoken,
            own_line_seconds=options.own_line_seconds,
        )
        calling = asyncio.create_task(caller.run())
        try:
            result = await session.run()
        finally:
            caller.ended.set()
            line.hang_up()
            report = await calling
        problems = check(script.expect, store, result.outcome, conversation)
    if budget.stopped:
        return None
    record = log.get(conversation.recorder.id)
    assert record is not None
    caller_cost = 0.0 if caller_brain is None else caller_brain.cost - asked_before
    failures = [] if caller_brain is None else caller_brain.failures[failed_before:]
    added = {f"caller-added-{k}.wav": s.audio for k, s in enumerate(_added(report.lines), 1)}
    data: dict[str, Any] = {
        "id": script.id,
        "category": script.category,
        "description": script.description,
        "expected": expected_text(script.expect),
        "outcome": result.outcome,
        "passed": not problems,
        "problems": problems,
        "ended_by": result.ended_by,
        **call_numbers(record),
        "unmetered_model_calls": llm.unmetered,
        "lines": [
            {
                "turn": s.turn,
                "said": s.text,
                "generated": s.generated,
                "wait_ms": s.wait_ms,
                "cut_in": s.cut_in,
                # A line of the caller's own: how long it took to make from the answer's words
                # being written (the caller's model, then Aura), and how long after the answer
                # ended it was ready (the receptionist's silence prompt is at 8 s).
                "made_ms": s.made_ms,
                "model_ms": s.model_ms,
                "speech_ms": s.speech_ms,
                "late_ms": s.late_ms,
            }
            for s in report.lines
        ],
        "caller_model": {
            "asked": 0 if follow is None else follow.asked,
            "lines_added": len(added),
            "failures": len(failures),
            "cost_usd": round(caller_cost, 6),
            "speech_characters": spoken.characters,
            "speech_cost_usd": round(spoken.cost, 6),
        },
        "caller_problems": [f"the caller's model: {f}" for f in failures] + report.problems,
        "caller_gave_up": report.gave_up,
        "turns": voice_turns(record),
        "barge_ins": record.barge_ins(),
        "silence_prompts": stages(record, "silence"),
        # What the session did about the line: a reply carried on after a barge-in that led
        # nowhere, one unsure word that didn't stop a reply, a piece of speech tried again, and
        # the short line said when it failed twice.
        "resumed": stages(record, "resume"),
        "stray_words": stages(record, "stray_word"),
        "speech_retries": stages(record, "speech_retry"),
        "speech_fallbacks": stages(record, "speech_fallback"),
        # What the test caller's side met on the line, the network's doing and not the
        # receptionist's: replies whose audio came in slower than it plays, replies whose audio
        # went quiet before their end mark came (taken as finished), and lines of the caller's
        # own that weren't ready in time (the fixed line went) or were waited for, late, with no
        # fixed line left.
        "harness": {
            "slow_audio": len(line.slow),
            "gone_quiet": len(line.gone_quiet),
            "own_lines_late": report.late_lines,
            "own_lines_waited": report.waited_lines,
        },
        "transcript": transcript(record),
        "recorded": None,
    }
    for folder in folders:
        write_recorded_call(
            folder,
            call={
                "script": script.id,
                "recorded": today.isoformat(),
                "format": {
                    "encoding": audio_format.encoding,
                    "sample_rate": audio_format.sample_rate,
                },
                "settings": settings_data(settings, voice=True),
                "caller": {
                    # What speech-to-text was sent: the microphone may have sent a frame or two
                    # more after the call ended, which went nowhere.
                    "audio_bytes": getattr(listener, "audio_bytes", report.audio_bytes),
                    "lines": _recorded_lines(report.lines),
                },
                "outcome": result.outcome,
                "passed": not problems,
                "heard": heard_in(listener),
                "said_to_the_model": [t["heard"] for t in data["turns"]],
                "barge_ins": data["barge_ins"],
                "silence_prompts": data["silence_prompts"],
                "resumed": data["resumed"],
                "stray_words": data["stray_words"],
                "speech_retries": data["speech_retries"],
                "speech_fallbacks": data["speech_fallbacks"],
                "harness": data["harness"],
                "unmetered_model_calls": llm.unmetered,
                "confirm_spelling": True,  # recorded with the booking tool's spelling check
            },
            listen=getattr(listener, "recording", []),
            claude=sink or [],
            speak=speak_log or [],
            audio=added,
        )
    if folders:
        data["recorded"] = folders[0].as_posix()
    return data


def stages(record: CallRecord, name: str) -> int:
    return sum(1 for e in record.events if e.kind == "stage" and e.data.get("name") == name)


def _added(lines: Sequence[SaidLine]) -> list[SaidLine]:
    return [s for s in lines if s.generated]


def _recorded_lines(lines: Sequence[SaidLine]) -> list[dict[str, Any]]:
    """Where each line starts in the caller's audio, and which file holds it: eval/audio for a
    fixed line, the recording's own folder for one the caller's model added."""
    out: list[dict[str, Any]] = []
    added = 0
    for s in lines:
        entry: dict[str, Any] = {"turn": s.turn, "at_bytes": s.at_bytes}
        if s.generated:
            added += 1
            entry.update(generated=True, said=s.text, audio=f"caller-added-{added}.wav")
        out.append(entry)
    return out


def heard_in(listener: Listener) -> list[str]:
    """The turns a live listener's recorded messages end, as the turn detector reads them."""
    detector = TurnDetector()
    recording: list[Recorded] = getattr(listener, "recording", [])
    return [
        e.text for r in recording for e in detector.feed(r.message) if isinstance(e, CallerFinished)
    ]


def run_voice_eval(
    scripts: Sequence[CallScript],
    settings: Settings,
    business: Business,
    out: TextIO,
    *,
    yes: bool,
    sample: bool = False,
    max_claude: float = 0.50,
    max_deepgram: float = 2.00,
    options: VoiceRunOptions | None = None,
    results: Path = RESULTS,
    today: date | None = None,
    services: VoiceServices | None = None,
) -> int:
    options = options or VoiceRunOptions()
    today = today or date.today()
    missing = [
        f"{script.id} line {n}"
        for script in scripts
        for n, turn in enumerate(script.turns, start=1)
        if turn.caller.strip()
        and not any(
            (options.audio / f"{channel}/{script.id}-{n}.wav").exists() for channel in CHANNELS
        )
    ]
    claude = claude_estimate(scripts, business, settings.model)
    speech = speech_estimate(scripts, business, options.audio, settings)
    out.write(
        f"voice eval: {len(scripts)} scripted calls in the {options.channel} format, in real "
        f"time (about {speech.seconds / 60:.0f} minutes)\n"
    )
    out.write("\n".join(describe_claude(claude, settings.model, max_claude)) + "\n")
    out.write("\n".join(describe_speech(speech, settings, max_deepgram)) + "\n")
    named = variant(settings, voice=True)
    kind = "voice" if options.channel == "browser" else f"voice-{options.channel}"
    path = results / results_name(kind, today, variant=named, sample=sample)
    keep = None if options.recordings is None else options.recordings / path.stem
    if keep is not None:
        out.write(f"  records every call's provider streams in {keep.as_posix()} (not committed)\n")
    fixtures = [s.id for s in scripts if s.id in options.record]
    if fixtures:
        out.write(f"  and replaces the replay fixtures of {', '.join(fixtures)}\n")
    if missing:
        out.write(
            f"no caller audio yet for {len(missing)} lines (first: {missing[0]}); run "
            "`callbook voices --yes` first\n"
        )
        return 2
    if not yes:
        out.write("nothing was sent; run again with --yes to make the calls\n")
        return 0
    if services is None:
        if not has_credentials():
            print(NO_CREDENTIALS.replace("callbook eval", "callbook eval --voice"), file=sys.stderr)
            return 2
        if not settings.deepgram_api_key:
            print(NO_DEEPGRAM, file=sys.stderr)
            return 2
        services = LiveServices(settings)
    live = services
    log = CallLog(settings.db_path, _log_clock(business))
    budget = Budget({"claude": max_claude, "deepgram": max_deepgram})
    calls: list[dict[str, Any]] = []
    failure: str | None = None

    async def go() -> str | None:
        caller = caller_model(live.caller_llm(), budget)
        for number, script in enumerate(scripts, start=1):
            out.write(f"      calling: {script.id} ({number} of {len(scripts)})\n")
            out.flush()
            try:
                call = await voice_call(
                    script,
                    services=live,
                    business=business,
                    log=log,
                    budget=budget,
                    settings=settings,
                    options=options,
                    today=today,
                    caller_brain=caller,
                    keep=keep,
                )
            except (ListenError, SpeakError) as exc:
                return f"{script.id}: {exc}"
            if call is None:
                return None
            calls.append(call)
            _progress(out, call)
        return None

    interrupted = False
    try:
        failure = asyncio.run(go())
    except KeyboardInterrupt:
        # Ctrl+C: the call it was in isn't scored; the ones before it are written, as when a cap
        # stops the run.
        interrupted = True
        failure = f"interrupted (Ctrl+C) after {_count(len(calls), 'call')} of {len(scripts)}"
    finally:
        live.close()
    data: dict[str, Any] = {
        "kind": "voice",
        "channel": options.channel,
        "measured": today.isoformat(),
        "variant": named,
        "sample": sample,
        "settings": settings_data(settings, voice=True),
        "prices": prices_data(),
        "estimate": {"claude": asdict(claude), "speech": asdict(speech)},
        "spend": budget.summary(),
        "stopped": budget.stopped or failure,
        "calls": calls,
        "summary": summarise(calls, voice=True),
    }
    removed = write_results(path, data)
    if failure:
        print(f"callbook: stopped: {failure}", file=sys.stderr)
    _finish(out, data, path, removed)
    if interrupted:
        return 130  # as a shell reports Ctrl+C
    if failure:
        return 2
    return 0 if calls and all(c["passed"] for c in calls) and not budget.stopped else 1


# ---------------------------------------------------------------------------- output


def _progress(out: TextIO, call: dict[str, Any]) -> None:
    verdict = "pass" if call["passed"] else "FAIL"
    cost = call["cost_usd"]["total"]
    money = "unknown" if cost is None else f"${cost:.4f}"
    out.write(f"{verdict}  {call['category']:<12} {call['id']:<36} {call['outcome']:<18} {money}\n")
    for problem in call["problems"]:
        out.write(f"      {problem}\n")
    for problem in call.get("caller_problems", []):
        out.write(f"      (the caller's side) {problem}\n")
    met = harness_text(call.get("harness", {}))
    if met:
        out.write(f"      (the line) {met}\n")
    out.flush()


def _finish(out: TextIO, data: dict[str, Any], path: Path, removed: int) -> None:
    if data["stopped"]:
        out.write(f"\nstopped early: {data['stopped']}\n")
    out.write(f"\nwrote {path} ({removed} identifiers removed before writing)\n\n")
    out.write("\n".join(describe_run(data)) + "\n")
    out.flush()


def _log_clock(business: Business) -> SystemClock:
    return SystemClock(business.zone)


def load_results(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
