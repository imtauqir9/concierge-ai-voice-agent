"""
agent_worker.py  -  room-native streaming LiveKit agent for Concierge AI.

This is the boundary README.md calls out as not yet crossed. The workshop
server (../livekit/talk_server.py) keeps Caller and Concierge AI as real room
participants but carries audio *around* the room: the browser records a finished
utterance, POSTs it to /voice-agent, and gets a WAV back. LiveKit sits beside
the pipeline rather than carrying it.

This worker joins the room as a real participant, subscribes to the caller's
audio track, and publishes a TTS track  -  streaming STT -> LLM -> TTS with the
SDK's Silero VAD, semantic turn detection, and true barge-in (the reply is cut
off mid-sentence, and the in-flight LLM and TTS work is actually cancelled, not
just muted at the speaker).

../pipeline/voice_loop.py stays as the teaching baseline: batched, full-text ->
full-TTS-clip, WebRTC VAD endpointing, playback-only barge-in. Compare the two.

The brain is reused verbatim from ../pipeline (agent.py + router.py +
knowledge.py) so there is exactly one copy of the business logic. The six tools
below are thin function_tool wrappers over the same run_tool() the batched loop
calls, and the three behaviours that make Concierge AI more than a chatbot are
preserved rather than reimplemented:

  1. Bilingual routing with the explicit-request guard. set_language cannot
     change session state unless the caller actually named the target language
     (explicit_language_request), so a stray "gracias" never flips the call.
  2. Forced retrieval for high-confidence policy intents. The batched loop pins
     tool_choice on the first model call; the streaming SDK has no per-turn
     tool_choice, so on_user_turn_completed injects the same directive.
  3. Grounding sources. search_hotel_knowledge results carry their source
     sections, published on the concierge.sources data topic for a UI to render.

Run modes:
    python agent_worker.py console   # terminal voice chat, no LiveKit server
    python agent_worker.py dev       # joins the local room (../livekit)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

# The pipeline's .env holds PROVIDER, keys, and LIVEKIT_* dev credentials.
PIPELINE_ROOT = Path(__file__).resolve().parents[1] / "pipeline"
load_dotenv(PIPELINE_ROOT / ".env")
load_dotenv()

from livekit.agents import (  # noqa: E402
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    cli,
    function_tool,
    get_job_context,
)
from livekit.plugins import openai, silero  # noqa: E402

# The local semantic turn detector. livekit.agents.inference.TurnDetector
# supersedes this in 1.6, but that one is a cloud gateway with a local fallback:
# a network hop inside the turn loop, on a VM fly.toml sizes specifically to run
# this model on-box. Staying local  -  but importing defensively, because
# requirements.txt pins ~=1.5, which floats up to <2.0, and the deprecated path
# is slated for removal. A detector that cannot be imported must degrade to VAD
# endpointing, not stop the worker from booting at all.
try:  # noqa: E402
    from livekit.plugins.turn_detector.multilingual import MultilingualModel
except ImportError:  # pragma: no cover - depends on the resolved SDK version
    MultilingualModel = None

if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))
from agent import (  # noqa: E402
    SYSTEM_PROMPT,
    explicit_language_request,
    is_affirmation,
    language_named_in,
    languages_named_in,
    required_tool_for,
    run_tool,
    today_directive,
    weather_request_in,
)
from providers import DEFAULT_STT_PROMPT  # noqa: E402
from router import AgentRouter, LANGUAGES  # noqa: E402
from telemetry import TurnTrace, write_trace  # noqa: E402

_SOURCES_TOPIC = "concierge.sources"
# Photos, map pins, and a forecast are things a voice agent cannot say. They go
# to the caller's screen over data topics while the reply stays speakable.
_PROPERTIES_TOPIC = "concierge.properties"
_WEATHER_TOPIC = "concierge.weather"


class _nullcontext:
    """Stand-in when no trace is open (a reply generated outside a caller turn,
    such as the greeting)."""

    def __enter__(self): return None

    def __exit__(self, *exc): return False
_GREETING = {
    "en": "Greet the caller warmly as Concierge AI reservations and ask how you can help.",
    "es": "Salude cordialmente al llamante de reservas de Concierge AI y pregunte cómo puede ayudar.",
}

# Injected when required_tool_for() fires. The batched loop achieves this with
# tool_choice on the first model call; AgentSession drives the LLM itself and
# exposes no per-turn tool_choice, so the same guarantee is stated in-context.
_FORCED_RETRIEVAL_DIRECTIVE = (
    "The caller just asked a hotel policy or amenity question. You MUST call "
    "search_hotel_knowledge before answering. Do not answer from memory."
)


def _prewarm(proc: JobProcess) -> None:
    """Load Silero ONCE per process instead of once per call.

    build_session() called silero.VAD.load() inline, so every job paid the
    model load again  -  and that load happens while the SDK is initializing
    the job process, under initialize_process_timeout (10s). num_idle_processes
    is 0 in dev, so EVERY local call is a cold start; in prod it is only cold
    after a deploy, a restart, or a scale event. Overrun the timeout and the
    process never finishes initializing, so no agent is ever dispatched into
    the room: the caller just sits there waiting, and trying again  -  landing
    on a process that is warm by then  -  works. That is the intermittent
    no-show, and it is why it happens both locally and on Fly.
    """
    proc.userdata["vad"] = silero.VAD.load()


def _vad():
    """The prewarmed Silero if a job process has one, else a fresh load.

    bench/run_bench.py and `console` build sessions with no job process, so
    falling back keeps both working.
    """
    try:
        return get_job_context().proc.userdata["vad"]
    except Exception:
        return silero.VAD.load()


def _turn_detection():
    """Semantic end-of-utterance, or VAD endpointing when it cannot be built.

    MultilingualModel() resolves the job's inference executor at CONSTRUCTION
    time, so it only works inside a job entrypoint. build_session() is shared
    with bench/run_bench.py, which has no job  -  building it unguarded there
    raised "no job context found" and took the entire benchmark down with it.
    Degrade instead: the bench still measures the cascade it is meant to
    measure, and only the live worker pays for the model.
    """
    if MultilingualModel is None:
        print("  [turn] turn-detector plugin not installed; VAD endpointing")
        return "vad"
    try:
        return MultilingualModel()
    except RuntimeError as exc:
        print(f"  [turn] semantic detector unavailable ({exc}); VAD endpointing")
        return "vad"


async def _run_tool_offloop(tool: str, args: dict) -> dict:
    """Run a ../pipeline tool without stalling the session.

    run_tool() is synchronous, and three of its branches do blocking network I/O:
    search_partner_hotels reaches SerpAPI (httpx timeout 20s), and
    get_destination_weather makes two sequential Open-Meteo calls (12s each).
    Called straight from an `async def` tool handler they ran ON the event loop,
    so for up to ~24 seconds the worker processed no audio frames at all: VAD
    stopped, barge-in stopped, TTS stopped, and the caller heard an agent that
    had gone completely dead mid-call. asyncio.to_thread keeps the loop turning.

    Exceptions are converted to a spoken-friendly tool result rather than
    propagated. A raised tool killed the turn outright  -  the agent simply never
    replied, which reads to the caller exactly like the freeze above.
    """
    try:
        return await asyncio.to_thread(run_tool, tool, args)
    except Exception as exc:
        print(f"  [tool] {tool} FAILED: {type(exc).__name__}: {exc}")
        return {"result": f"The {tool} lookup failed. Tell the caller you could not "
                          f"retrieve that right now and offer to help another way."}


def _stt():
    """WORKER_STT=openai (default, cloud) or local (faster-whisper, offline, $0).

    Kept multilingual: the session can switch to Spanish mid-call, and unlike the
    batched loop's 1-2 second clips the streaming path gives Whisper enough audio
    context that auto-detect is reliable.
    """
    if os.getenv("WORKER_STT", "openai").lower() == "local":
        from livekit.agents.stt import StreamAdapter as STTStreamAdapter
        import whisper_stt
        return STTStreamAdapter(stt=whisper_stt.STT(), vad=_vad())
    return openai.STT(
        # Same default fly.toml already deploys with. It was "-mini-" here, so a
        # console or local run silently used the weaker transcriber  -  the one
        # fly.toml's own comment records as mangling language names  -  and the
        # bugs that turned up in testing were not the ones production had.
        model=os.getenv("WORKER_STT_MODEL", "gpt-4o-transcribe"),
        # Without this the worker transcribed with no vocabulary hint at all,
        # and a caller answering "Hindi please" came through as "and be
        # pleased"  -  the agent then refused its own menu answer as nonsense.
        prompt=os.getenv("STT_PROMPT") or DEFAULT_STT_PROMPT,
        # detect_language is deliberately NOT set. Forcing detection against a
        # prompt that names eleven languages made short English turns come back
        # as other languages entirely  -  "I booked a hotel in Chicago" was
        # transcribed into Serbian Cyrillic. The prompt already supplies the
        # multilingual vocabulary; the model detects better without being told
        # to treat every turn as a language-identification problem.
    )


def _tts():
    """OpenAI TTS. tts-1 is universally available on any project with credit;
    gpt-4o-mini-tts needs that model enabled. Both handle Spanish from the text
    itself, so a language switch needs no voice swap."""
    return openai.TTS(
        model=os.getenv("WORKER_TTS_MODEL", "tts-1"),
        voice=os.getenv("WORKER_TTS_VOICE", "alloy"),
    )


def _realtime_llm():
    """Speech-to-speech: one model listens and speaks directly, doing its own
    turn detection  -  so there is no separate vad/stt/tts stage to build.

    Module 6 Concept 4 is the trade-off this exists to make measurable: the
    cascade exposes a transcript at every seam (inspectable, cheap to swap,
    easy to force a tool on) and pays serialization latency for it; S2S keeps
    prosody and cuts a full turn of round-trips but hides the intermediate text.
    Both arms below run the identical ConciergeAgent, so bench/ measures the
    architecture rather than the brain.
    """
    return openai.realtime.RealtimeModel(
        model=os.getenv("WORKER_REALTIME_MODEL", "gpt-realtime"),
        voice=os.getenv("WORKER_REALTIME_VOICE", "marin"),
    )


def build_session(architecture: str | None = None) -> tuple[AgentSession, str]:
    """Build the session for one architecture. Shared by the worker entrypoint
    and bench/run_bench.py so the benchmark measures exactly what runs live."""
    architecture = (architecture or os.getenv("WORKER_ARCHITECTURE", "cascade")).lower()
    if architecture == "realtime":
        # The realtime model handles listening, turn-taking, and speaking, so
        # passing a vad/stt/tts here would be ignored at best.
        return AgentSession(llm=_realtime_llm()), "realtime"
    return (
        AgentSession(
            vad=_vad(),
            stt=_stt(),
            llm=openai.LLM(model=os.getenv("WORKER_LLM_MODEL", "gpt-4o-mini")),
            tts=_tts(),
            # on_user_turn_completed injects the forced-retrieval directive.
            # Preemptive generation starts the LLM before that mutation lands,
            # so the directive can be silently dropped  -  which is exactly the
            # grounding guarantee this agent is supposed to make.
            # Barge-in and endpointing. These were previously passed as the
            # top-level allow_interruptions / min_interruption_* arguments, which
            # this SDK version deprecates  -  it warns and then ignores them, so
            # the agent stayed effectively uninterruptible while the settings
            # looked correct in the source.
            turn_handling={
                # Semantic end-of-utterance. requirements.txt already pulls the
                # turn-detector extra and the Dockerfile pre-downloads the model,
                # but nothing ever passed it here  -  so the session fell back to
                # silence-only endpointing. A caller pausing to think mid-sentence
                # ("I need a room from the twelfth to... the fourteenth") had the
                # turn closed on them, and STT was handed a fragment. The
                # multilingual model reads the words, not just the silence, and
                # keeps the turn open when the sentence is obviously unfinished.
                # Multilingual, not English: the session switches language
                # mid-call, so an English-only detector would mis-endpoint every
                # turn after set_language.
                "turn_detection": _turn_detection(),
                # The detector predicts per turn; these bracket it. min_delay is
                # the floor after a clear sentence end, max_delay the ceiling
                # before a trailing-off caller is committed anyway.
                "endpointing": {"mode": "dynamic", "min_delay": 0.4, "max_delay": 4.0},
                # Off: on_user_turn_completed injects the forced directives, and
                # preemptive generation starts the LLM before those land.
                "preemptive_generation": {"enabled": False},
                "interruption": {
                    "enabled": True,
                    # A hotel agent reads lists aloud, so the caller must be able
                    # to cut in as soon as they have heard enough.
                    #
                    # min_words was 0 with min_duration 0.2 and no resume, which
                    # on a real line meant a cough, a door, or the caller's own
                    # "mm-hm" killed the reply permanently  -  the agent went
                    # silent mid-sentence and, with nothing to endpoint, never
                    # spoke again. That is the "stuck in the room" freeze.
                    # Requiring one transcribed word means only speech
                    # interrupts, and resuming recovers when it was noise.
                    "min_duration": 0.35,
                    "min_words": 1,
                    "discard_audio_if_uninterruptible": False,
                    "resume_false_interruption": True,
                    "false_interruption_timeout": 2.0,
                },
            },
        ),
        f"cascade-{os.getenv('WORKER_STT', 'openai')}-{os.getenv('WORKER_TTS_MODEL', 'tts-1')}",
    )


class ConciergeAgent(Agent):
    """Concierge AI's reservations brain as a streaming LiveKit agent.

    Same SYSTEM_PROMPT, same run_tool(), same AgentRouter as ../pipeline  -  the
    business logic lives in exactly one place.
    """

    def __init__(self) -> None:
        # Per-call language state. One AgentRouter per job, so concurrent calls
        # on the same worker process never share session state.
        self._router = AgentRouter()
        super().__init__(instructions=self._build_instructions())
        # The language guard checks the caller's actual words, not the model's
        # claim about them, so the raw utterance is kept for one turn.
        self._last_user_text = ""
        # Grounding evidence for the current call, mirroring the batched
        # Agent.last_sources. bench/ scores against it, and a UI can read it
        # without subscribing to the data topic.
        self.last_sources: list[str] = []
        # Partner properties offered this call, so forced retrieval can be
        # suppressed for questions about them (see on_user_turn_completed).
        self._partner_hotels: set[str] = set()
        # The language the agent itself last offered, so a caller's "yes"
        # can be resolved against it rather than rejected as unnamed.
        self._proposed_language: str | None = None
        # Destination most recently searched, so a follow-up weather
        # question needs no city repeated.
        self._last_city: str | None = None
        self._hangup_tasks: set[asyncio.Task] = set()
        # One TurnTrace per caller turn, same schema the batched loop writes, so
        # RUNBOOK Stage 7 reads identically for either architecture.
        self._session_id = f"session-{uuid.uuid4().hex[:12]}"
        self._trace: TurnTrace | None = None
        # Which arm is running. The two deliver a forced directive differently;
        # see _directive().
        self._architecture = os.getenv("WORKER_ARCHITECTURE", "cascade").lower()

    def _directive(self, turn_ctx, new_message, text: str) -> None:
        """Deliver a forced directive so the model actually receives it.

        Cascade takes it as a system message on the turn. Realtime cannot: the
        OpenAI plugin syncs the chat context with exclude_instructions=True,
        which strips every system/developer item before it reaches the API. So
        on that arm all three directives  -  switch the language, get the
        weather, retrieve before answering  -  were built, logged to the trace,
        printed to the console, and then silently dropped. Everything looked
        correct except the model's input, which is why a language switch under
        WORKER_ARCHITECTURE=realtime does nothing at all.

        Carried on the user turn instead, which is not filtered. Bracketed so
        it reads as an instruction rather than as something the caller said.
        """
        if self._architecture == "realtime":
            new_message.content.append(f"[System directive: {text}]")
        else:
            turn_ctx.add_message(role="system", content=text)

    # --- language state ---

    def _build_instructions(self) -> str:
        """Prompt + the router's current-language directive, exactly as the
        batched Agent.respond() rebuilds messages[0] each turn.

        Not named _instructions: the SDK's Agent stores its prompt in
        self._instructions, and shadowing it breaks every language switch.
        """
        return f"{SYSTEM_PROMPT}\n\n{today_directive()}\n\n{self._router.instruction()}"

    @property
    def current_language(self) -> str:
        return self._router.language

    # --- per-turn hooks ---

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        """Runs after STT finalizes the caller's turn, before the LLM sees it.

        Two jobs: keep the raw utterance for the language guard, and force
        retrieval for high-confidence policy intents so a previous off-topic
        refusal can't leave a policy answer ungrounded.
        """
        self._last_user_text = (new_message.text_content or "").strip()

        # A caller turn ends here, so this is where the turn's trace opens. STT
        # ran upstream inside the SDK, so its cost shows in the SDK's own eou
        # metric rather than as a span we own.
        self._trace = TurnTrace(session_id=self._session_id)
        self._trace.attributes.update({
            "language": self._router.language,
            "locale": LANGUAGES[self._router.language]["locale"],
            "provider": "livekit-worker",
            "architecture": os.getenv("WORKER_ARCHITECTURE", "cascade").lower(),
            "model": os.getenv("WORKER_LLM_MODEL", "gpt-4o-mini"),
        })
        self._trace.event("caller.transcript", text=self._last_user_text)

        # A named language is not a judgement call. Leaving it to the model meant
        # a caller could say "Urdu" and get the menu read back at them again,
        # over and over, because nothing forced the switch to actually happen.
        # An offer is good for exactly ONE turn, so take it and clear it here.
        # Left standing it accumulated across the call, and a "yes" many turns
        # later  -  "yes, book it"  -  switched the language by itself.
        offer, self._proposed_language = self._proposed_language, None

        named = language_named_in(self._last_user_text)
        target = None
        if named and named != self._router.language:
            target, reason = named, "named"
        elif offer and offer != self._router.language \
                and is_affirmation(self._last_user_text):
            target, reason = offer, "accepted the offer"

        if target:
            self._directive(turn_ctx, new_message, (
                f"The caller {reason} {LANGUAGES[target]['name']}. Call set_language with "
                f"language=\"{target}\" NOW, before replying. Do not ask which language "
                f"they want  -  they have told you."))
            self._trace.event("tool.route_selected", tool="set_language",
                              reason=f"language_{reason.split()[0]}")
            print(f"  [route] forced set_language={target} ({reason})")

        # Weather for a named destination, likewise. The city can come from this
        # turn or from the one the caller is already shopping in.
        asked_weather, city = weather_request_in(self._last_user_text)
        if asked_weather and (city or self._last_city):
            target = city or self._last_city
            self._directive(turn_ctx, new_message, (
                f"The caller asked about the weather in {target}. This is trip planning "
                f"and IS in scope. Call get_destination_weather with city=\"{target}\" NOW. "
                f"Do not refuse and do not say you only handle reservations."))
            self._trace.event("tool.route_selected", tool="get_destination_weather",
                              reason="weather_with_destination")
            print(f"  [route] forced get_destination_weather={target}")

        if required_tool_for(self._last_user_text, self._partner_hotels):
            self._directive(turn_ctx, new_message, _FORCED_RETRIEVAL_DIRECTIVE)
            self._trace.event("tool.route_selected", tool="search_hotel_knowledge",
                              reason="hotel_knowledge_intent")
            print(f"  [route] forced search_hotel_knowledge  <- {self._last_user_text!r}")

    # --- helpers ---

    async def _publish(self, topic: str, payload: dict) -> None:
        """Best-effort push to the caller's screen.

        Swallowed failures are still logged. Silently dropping these made a
        missing panel indistinguishable from a panel that was never sent  -
        there was no way to tell whether the worker published and the browser
        ignored it, or the publish never happened.
        """
        try:
            ctx = get_job_context()
            await ctx.room.local_participant.publish_data(
                json.dumps(payload), reliable=True, topic=topic,
            )
            print(f"  [publish] {topic} ok ({len(json.dumps(payload))} bytes)")
        except Exception as exc:
            # Console mode has no room, so this is expected there and must never
            # break a tool call either way.
            print(f"  [publish] {topic} FAILED: {type(exc).__name__}: {exc}")

    async def _publish_sources(self, sources: list[str]) -> None:
        if sources:
            await self._publish(_SOURCES_TOPIC, {"sources": sources})

    def _hang_up_after_turn(self, context: RunContext) -> None:
        """Tear the room down AFTER the closing line has played.

        Never close from inside the tool: the turn blocks waiting for the tool to
        return while aclose() waits for the turn to finish  -  a deadlock that
        also freezes barge-in. Detaching lets the tool return and the line play.
        """
        speech = context.speech_handle

        async def _close() -> None:
            try:
                await speech.wait_for_playout()
            except Exception:
                pass
            try:
                await get_job_context().delete_room()
            except Exception:
                pass

        task = asyncio.create_task(_close())
        self._hangup_tasks.add(task)
        task.add_done_callback(self._hangup_tasks.discard)

    async def _run(self, tool: str, args: dict) -> str:
        """Shared run_tool() call, traced and with sources published."""
        trace = self._trace
        if trace:
            trace.event("tool.requested", tool=tool, arguments=args)
        span = trace.span("retrieval" if tool == "search_hotel_knowledge" else "tools",
                          tool=tool) if trace else _nullcontext()
        with span:
            result = await _run_tool_offloop(tool, args)
        sources = result.get("sources", [])
        if sources:
            self.last_sources.extend(sources)
            print(f"  [grounding] {', '.join(sources)}")
        if trace:
            trace.event("tool.result", tool=tool, result=result.get("result", ""),
                        sources=sources, action=result.get("action"))
            if result.get("action"):
                trace.attributes["action"] = result["action"]
            if sources:
                trace.attributes.setdefault("sources", []).extend(sources)
        await self._publish_sources(sources)
        return result["result"]

    def close_turn(self, reply: str) -> None:
        """Finish the open trace and append it to TELEMETRY_JSONL.

        Called when the agent's reply is complete, so stage timings and the
        spoken action land in one record  -  the same schema and destination the
        batched loop writes, so RUNBOOK Stage 7 works for either architecture.
        """
        # Record any language the reply just OFFERED, so the caller's "yes" on
        # the next turn resolves to it. _proposed_language was read and cleared
        # in on_user_turn_completed but never assigned anywhere, so it was always
        # None: explicit_language_request() got no offer to match, every
        # accept-the-offer answer was rejected, and the agent asked which
        # language it should use over and over. This is the missing half.
        #
        # Exactly one language, mirroring languages_named_in()'s reason for
        # existing: when the reply reads the whole menu it names all eleven, and
        # treating that as an offer let an unrelated later "yes" flip the call.
        offered = languages_named_in(reply)
        self._proposed_language = next(iter(offered)) if len(offered) == 1 else None

        if not self._trace:
            return
        self._trace.event("assistant.response", text=reply,
                          action=self._trace.attributes.get("action"))
        self._trace.attributes.update({
            "language": self._router.language,
            "locale": LANGUAGES[self._router.language]["locale"],
        })
        write_trace(self._trace.finish())
        self._trace = None

    # --- tools (thin wrappers over ../pipeline/agent.py run_tool) ---

    @function_tool
    async def set_language(self, context: RunContext, language: str) -> str:
        """Set the response language for this call when the caller asks to speak,
        continue, switch, or switch back in a supported language. Only call for an
        explicit language-change request, not an isolated foreign word or courtesy.

        language is an ISO code. Supported: en English, es Spanish, fr French,
        de German, it Italian, pt Portuguese, hi Hindi, ar Arabic, zh Chinese,
        ja Japanese, ur Urdu.
        """
        language = (language or "").lower()
        # The model proposes; the guard decides. A courtesy phrase such as
        # "gracias" must not flip the session, so the caller's own words must
        # name the target language before state changes.
        # The agent's own previous reply counts as naming the language: when it
        # asked "continue in Urdu?", a caller's "yes" is an explicit choice.
        if not explicit_language_request(self._last_user_text, language,
                                        self._proposed_language):
            print(f"  [router] language change REJECTED (no explicit name) "
                  f"<- {self._last_user_text!r} (proposed={self._proposed_language})")
            return ("Language unchanged: the caller did not name a language. Do NOT call "
                    "set_language again. Reply in the current language and ask them to say "
                    "which language they want.")
        try:
            route = self._router.set_language(language)
        except ValueError:
            return "Unsupported language. Continue in the current language."
        # Rebuild instructions live so every later turn  -  and the TTS text  -
        # follows the new route.
        await self.update_instructions(self._build_instructions())
        print(f"  [router] language -> {route.language} ({route.locale})")
        return f"Response language set to {LANGUAGES[route.language]['name']}."

    @function_tool
    async def check_availability(
        self,
        context: RunContext,
        check_in: str,
        check_out: str,
        guests: int,
        room_type: str | None = None,
    ) -> str:
        """Check hotel room availability for dates, guests, and optional room type.

        check_in and check_out are the dates as stated by the caller. guests is
        the number of guests. room_type is an optional preference: standard,
        king, suite, family, or accessible.
        """
        return await self._run("check_availability", {
            "check_in": check_in, "check_out": check_out,
            "guests": guests, "room_type": room_type,
        })

    @function_tool
    async def create_booking(
        self,
        context: RunContext,
        check_in: str,
        check_out: str,
        guests: int,
        room_type: str,
        guest_name: str,
        contact: str,
    ) -> str:
        """Create a hotel booking after the caller confirms the room option.

        contact is a phone number or email for the booking. Only call this once
        the caller has chosen a room and confirmed the summary.
        """
        return await self._run("create_booking", {
            "check_in": check_in, "check_out": check_out, "guests": guests,
            "room_type": room_type, "guest_name": guest_name, "contact": contact,
        })

    @function_tool
    async def search_partner_hotels(
        self,
        context: RunContext,
        city: str,
        check_in: str,
        check_out: str,
        guests: int,
        max_price: int | None = None,
        min_rating: float | None = None,
    ) -> str:
        """Search bookable partner hotels in a city for a date range. Use when the
        caller wants to stay in another city, names a destination, or asks what is
        available somewhere. For rooms at our own hotel use check_availability.

        max_price is an optional nightly budget ceiling in USD; min_rating an
        optional minimum guest rating such as 4.0.
        """
        # Clear the screen before the lookup, not after it. Otherwise the
        # previous city's photos stay up for the whole search  -  the caller sees
        # hotels from the last question while hearing about this one.
        if city != self._last_city:
            await self._publish(_PROPERTIES_TOPIC, {"city": city, "searching": True,
                                                    "properties": []})
        self._last_city = city
        result = await _run_tool_offloop("search_partner_hotels", {
            "city": city, "check_in": check_in, "check_out": check_out,
            "guests": guests, "max_price": max_price, "min_rating": min_rating,
        })
        # Remember what was offered so a follow-up policy question about one of
        # these properties is not forced into our own hotel's policy document.
        for offered in result.get("properties", []) or []:
            if offered.get("name"):
                self._partner_hotels.add(offered["name"])
        # Photos and map pins cannot be spoken, so they go to the screen. The
        # voice reply still carries the three the caller needs to choose between.
        await self._publish(_PROPERTIES_TOPIC, {
            "city": city, "checkIn": check_in, "checkOut": check_out,
            "properties": (result.get("properties") or [])[:6],
        })
        return result["result"]

    @function_tool
    async def get_destination_weather(
        self, context: RunContext, city: str, days: int = 3,
    ) -> str:
        """Get the weather forecast for a destination the caller is booking or asking
        about. Only for trip planning tied to a stay  -  requires a city, and is never
        for general weather chat with no destination.

        days is how many days of forecast, 1 to 7, defaulting to 3.
        """
        result = await _run_tool_offloop("get_destination_weather",
                                         {"city": city, "days": days})
        if result.get("days"):
            await self._publish(_WEATHER_TOPIC, {
                "location": result.get("location"),
                "latitude": result.get("latitude"),
                "longitude": result.get("longitude"),
                "days": result["days"],
            })
        return result["result"]

    @function_tool
    async def search_hotel_knowledge(self, context: RunContext, query: str) -> str:
        """Retrieve grounded Concierge AI policies, amenities, and operating details.

        Always use for cancellation rules, check-in or check-out times, parking,
        pets, breakfast, accessibility, and other hotel-information questions.
        query is the caller's policy or hotel-information question.
        """
        return await self._run("search_hotel_knowledge", {"query": query})

    @function_tool
    async def transfer_to_human(self, context: RunContext) -> str:
        """Hand the call to a human agent queue. Use when the caller asks for a
        person or the request is out of scope. Maps to SIP REFER on a real trunk."""
        result = await self._run("transfer_to_human", {})
        self._hang_up_after_turn(context)
        return result

    @function_tool
    async def end_call(self, context: RunContext) -> str:
        """End the call politely when the conversation is finished. Maps to SIP
        BYE on a real trunk."""
        result = await self._run("end_call", {})
        self._hang_up_after_turn(context)
        return result


# initialize_process_timeout defaults to 10s, and _prewarm loads Silero inside
# it. Model loading on a cold, shared, or throttled box does not reliably fit in
# ten seconds, and blowing the budget does not degrade  -  the process never
# initializes, so nothing is ever dispatched and the caller waits in an empty
# room. Sixty seconds only ever costs startup time on a process that would
# otherwise have failed outright.
server = AgentServer(initialize_process_timeout=60.0)
server.setup_fnc = _prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    concierge = ConciergeAgent()
    session, config_label = build_session()

    print(f"Concierge AI worker | architecture: {config_label}")

    # Per-turn latency, the measures RUNBOOK Stage 7 asks for. The streaming path
    # can report end-of-utterance delay and time-to-first-token/byte, which the
    # batched loop structurally cannot  -  it has no "first token" to measure.
    @session.on("metrics_collected")
    def _on_metrics(ev) -> None:  # noqa: ANN001
        m = ev.metrics
        parts = []
        for label, attr in (("eou", "end_of_utterance_delay"), ("ttft", "ttft"), ("ttfb", "ttfb")):
            value = getattr(m, attr, None)
            if isinstance(value, (int, float)):
                parts.append(f"{label}={value * 1000:.0f}ms")
                # Fold the SDK's measurements into the turn trace. These are the
                # streaming-only numbers  -  endpoint delay, time to first token,
                # time to first audio byte  -  that the batched loop cannot
                # produce because it has no "first" of anything.
                if concierge._trace:
                    concierge._trace.set_timing(label, value * 1000)
        if parts:
            print(f"  [metrics] {' '.join(parts)}")

    # The built-in console UI renders poorly in some Windows terminals, so echo
    # each finalized turn ourselves.
    @session.on("conversation_item_added")
    def _echo(ev) -> None:  # noqa: ANN001
        text = (getattr(ev.item, "text_content", None) or "").strip()
        if not text:
            return
        role = getattr(ev.item, "role", "")
        if role == "assistant":
            print(f"\nagent> {text}\n")
            # The reply is the end of the turn: close and write its trace.
            concierge.close_turn(text)
        elif role == "user":
            print(f"\nyou>   {text}")

    # Nothing was listening for these, so an STT/LLM/TTS failure surfaced as an
    # agent that joined the room and then sat there in silence: no greeting, no
    # answer, no clue why. A wrong or unavailable model name, an expired key, or
    # a project without the transcribe model enabled all land here, and all of
    # them look identical from the caller's seat.
    @session.on("error")
    def _on_error(ev) -> None:  # noqa: ANN001
        source = type(getattr(ev, "source", None)).__name__
        print(f"  [ERROR] {source}: {getattr(ev, 'error', ev)!r}")

    # Where a stalled call actually stopped. user: listening/away, agent:
    # initializing/idle/listening/thinking/speaking. A call that never leaves
    # "listening" is not endpointing the turn; one stuck in "thinking" is
    # waiting on the LLM or a tool.
    @session.on("agent_state_changed")
    def _on_agent_state(ev) -> None:  # noqa: ANN001
        print(f"  [state] agent {getattr(ev, 'old_state', '?')} -> {getattr(ev, 'new_state', '?')}")

    @session.on("user_state_changed")
    def _on_user_state(ev) -> None:  # noqa: ANN001
        print(f"  [state] user  {getattr(ev, 'old_state', '?')} -> {getattr(ev, 'new_state', '?')}")

    # Proof the transcriber is alive. Silence here with audio arriving means STT
    # is the stalled stage, which no other log line distinguishes.
    @session.on("user_input_transcribed")
    def _on_transcript(ev) -> None:  # noqa: ANN001
        final = getattr(ev, "is_final", False)
        print(f"  [stt] {'final' if final else 'interim'}: {getattr(ev, 'transcript', '')!r}")

    # The caller spoke and STT returned nothing at all. Indistinguishable from a
    # dead line otherwise, and it is the signature of a transcribe model the
    # project cannot use  -  the request fails per-utterance, so the agent stays
    # in the room and simply never answers.
    @session.on("user_transcription_timeout")
    def _on_stt_timeout(ev) -> None:  # noqa: ANN001
        print("  [stt] TIMEOUT - audio arrived but no transcript came back")

    @session.on("close")
    def _on_close(ev) -> None:  # noqa: ANN001
        print(f"  [close] session closed: {getattr(ev, 'error', None)!r}")

    await session.start(agent=concierge, room=ctx.room)
    print("  [session] started; generating greeting")
    # Falls back rather than raising: a language with no scripted greeting must
    # not stop the call from starting.
    #
    # Guarded because an exception here used to kill the job outright: the agent
    # was already a room participant, so the caller saw it join and then got
    # silence, with the real reason confined to the worker's stderr.
    try:
        await session.generate_reply(
            instructions=_GREETING.get(concierge.current_language, _GREETING["en"]))
    except Exception as exc:
        print(f"  [ERROR] greeting failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    cli.run_app(server)
