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
import functools
import json
import os
import sys
import time
import traceback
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
from livekit.agents.stt import FallbackAdapter as STTFallbackAdapter  # noqa: E402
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
from router import AgentRouter, LANGUAGE_CODES, LANGUAGES  # noqa: E402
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


def _never_raises(label: str):
    """Keep an SDK event listener from taking the call down with it.

    These run inside the SDK's synchronous emit(), so a listener that raises
    propagates into whatever the session was doing at the time. Every listener
    in the entrypoint exists purely to print or to record  -  none of them is
    worth a dropped turn, and a crash in one is otherwise indistinguishable
    from the freezes they were added to diagnose.
    """
    def decorate(fn):
        @functools.wraps(fn)
        def guarded(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                print(f"  [ERROR] {label} listener: {type(exc).__name__}: {exc}")
                traceback.print_exc()
        return guarded
    return decorate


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
    except (RuntimeError, LookupError, AttributeError) as exc:
        # Only "there is no job process here" is a supported reason to reload.
        # Catching everything hid a failed _prewarm, and the reload it fell back
        # to happens inside the job's initialize timeout  -  the very cost
        # _prewarm exists to avoid, and the cause of the intermittent no-show.
        print(f"  [vad] no prewarmed model ({type(exc).__name__}: {exc}); loading inline")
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


# The transcriber has to STREAM, and that is not a preference  -  it is what
# makes the agent interruptible at all. AgentActivity._interrupt_by_audio_activity
# gates barge-in on the INTERIM transcript whenever min_words > 0, and a model
# without interim results never produces one while the agent is speaking, so the
# gate returns early every time and the caller cannot cut in. gpt-4o-transcribe
# defaults to the batch REST API (streaming False, interim_results False), which
# is why "require one transcribed word" did not tighten barge-in  -  it removed it.
#
# gpt-live-transcribe is realtime-only, so it streams with interim results, and
# it is the only family here that accepts a LIST of languages, which is what a
# session that switches language mid-call actually needs.
_STREAMING_STT_MODEL = "gpt-live-transcribe"
# Same accuracy on noisy phone-style audio, one language at a time, and served
# on the realtime socket only when asked. Reached when a project cannot use the
# model above.
_FALLBACK_STT_MODEL = "gpt-4o-transcribe"


def _stt_keywords() -> list[str]:
    """Literal vocabulary hints for the streaming transcriber.

    gpt-live-transcribe takes `keywords`  -  discrete terms  -  where the older
    models take only a free-form `prompt`. Same vocabulary either way, so the
    language names come from the router's own table (the single source of truth
    the prompt, the tool enum, and the caller UI already read) and the hotel
    terms from the section DEFAULT_STT_PROMPT already spells out. A third
    hand-maintained copy is exactly how the agent once offered languages it did
    not support.
    """
    terms = []
    for config in LANGUAGES.values():
        terms.append(config["name"])
        if config["native"] != config["name"]:
            terms.append(config["native"])
    _, _, vocabulary = (os.getenv("STT_PROMPT") or DEFAULT_STT_PROMPT).partition(
        "Hotel vocabulary:")
    terms.extend(term for term in (t.strip(" .") for t in vocabulary.split(",")) if term)
    return terms


def _interruption_min_words(interim: bool) -> int:
    """How many transcribed words an interruption needs, given the transcriber.

    One word means only speech interrupts, so a cough or a door cannot end the
    reply  -  but the gate reads the INTERIM transcript, so a transcriber that
    emits only finals leaves it empty for the whole reply and the threshold can
    never be met. Against such a transcriber the honest setting is zero: VAD
    barge-in that is occasionally too eager beats an agent that cannot be
    interrupted at all.
    """
    return 1 if interim else 0


def _openai_stt(model: str, language: str = "en"):
    """One OpenAI transcriber, streaming wherever the model allows it.

    Two shapes, because the plugin gates its features on the model name:
    the context-hint family takes every supported language at once plus literal
    keywords, and everything else takes a single language and a prose prompt.
    """
    if model.startswith(("gpt-transcribe", "gpt-live-transcribe")):
        return openai.STT(
            model=model,
            # Every language the router can switch into, handed over together:
            # the plugin sends this list to the API and the model code-switches
            # within the call. The previous configuration passed nothing, and
            # the plugin's own default is language="en"  -  so a "multilingual"
            # agent was pinning every turn to English and then failing to
            # understand the caller who had just asked for Urdu.
            language=LANGUAGE_CODES,
            keywords=_stt_keywords(),
            # The plugin substitutes livekit.agents.inference.VAD  -  a CLOUD
            # gateway  -  when a realtime-only model is given no VAD, which puts
            # a network hop inside the turn loop on a VM fly.toml sizes
            # specifically to run VAD on-box. Hand it the prewarmed local one.
            vad=_vad(),
        )
    return openai.STT(
        model=model,
        # Without this the model is served over the batch REST API and reports
        # interim_results False, which silently disables barge-in (see above).
        use_realtime=True,
        # _validate_context rejects a list for this family, so it gets exactly
        # one language  -  retuned by set_language() as the call switches.
        language=language,
        # Without this the worker transcribed with no vocabulary hint at all,
        # and a caller answering "Hindi please" came through as "and be
        # pleased"  -  the agent then refused its own menu answer as nonsense.
        prompt=os.getenv("STT_PROMPT") or DEFAULT_STT_PROMPT,
    )


def _stt():
    """WORKER_STT=openai (default, cloud) or local (faster-whisper, offline, $0).

    The cloud path is a FallbackAdapter over both models above. Construction
    cannot tell whether a project is entitled to the newer model  -  that only
    fails when the socket opens, mid-call  -  and the adapter is the SDK's own
    answer to exactly that: it fails over to the next transcriber at runtime
    instead of leaving the caller with an agent that hears nothing.
    """
    if os.getenv("WORKER_STT", "openai").lower() == "local":
        from livekit.agents.stt import StreamAdapter as STTStreamAdapter
        import whisper_stt
        return STTStreamAdapter(stt=whisper_stt.STT(), vad=_vad())

    requested = os.getenv("WORKER_STT_MODEL", _STREAMING_STT_MODEL)
    members = [_openai_stt(requested)]
    if requested != _FALLBACK_STT_MODEL:
        members.append(_openai_stt(_FALLBACK_STT_MODEL))
    if len(members) == 1:
        return members[0]

    transcriber = STTFallbackAdapter(members, vad=_vad())
    # FallbackAdapter keeps its members private, and set_language has to reach
    # the single-language one. Keep an explicit handle rather than reading into
    # the SDK's internals, which are free to change under a ~=1.5 pin.
    transcriber.concierge_transcribers = members
    return transcriber


def _retune_stt(transcriber, language: str) -> None:
    """Point the single-language transcriber at the call's new language.

    The streaming model was handed every supported language up front and needs
    no retuning; the fallback takes one at a time, so without this a call that
    switched to Urdu carried on transcribing as English  -  the same defect the
    language list exists to fix, just one arm further down.

    Best-effort: a transcriber that cannot be retuned must never cost a reply.
    """
    for member in getattr(transcriber, "concierge_transcribers", [transcriber]):
        update = getattr(member, "update_options", None)
        if update is None or getattr(member, "model", "").startswith(
                ("gpt-transcribe", "gpt-live-transcribe")):
            continue
        try:
            update(language=language)
        except Exception as exc:
            print(f"  [stt] could not retune {getattr(member, 'label', member)} "
                  f"to {language}: {type(exc).__name__}: {exc}")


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

    transcriber = _stt()
    # min_words is only meaningful against a transcriber that emits interim
    # results: the barge-in gate reads the in-flight transcript, and one that
    # only ever produces finals leaves it empty for the whole reply, so any
    # threshold above zero silently makes the agent uninterruptible. The cloud
    # path streams; WORKER_STT=local wraps faster-whisper in a StreamAdapter,
    # which does not. Ask rather than assume  -  that assumption is the bug.
    interim = transcriber.capabilities.interim_results
    return (
        AgentSession(
            vad=_vad(),
            stt=transcriber,
            llm=openai.LLM(model=os.getenv("WORKER_LLM_MODEL", "gpt-4o-mini")),
            tts=_tts(),
            # Audio arrived but no transcript came back  -  a project that
            # cannot use the transcribe model fails per utterance, so the agent
            # stays in the room and simply never answers. Left unset (the
            # default) the SDK never times the wait out and the
            # user_transcription_timeout listener below can never fire, so the
            # one failure that most looks like a dead line had no signal at all.
            transcription_timeout=float(os.getenv("WORKER_STT_TIMEOUT", "10")),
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
                #
                # 0.4/4.0 was set against a transcriber that then spent a whole
                # HTTP round-trip turning the committed audio into text. Four
                # seconds of ceiling on top of that is dead air a caller reads
                # as a dead agent, and it is why "unresponsive" was reported for
                # turns where nothing had actually failed. The streaming path
                # has no round-trip to hide, so these track the SDK's own
                # streaming defaults.
                "endpointing": {"mode": "dynamic", "min_delay": 0.3, "max_delay": 2.5},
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
                    #
                    # But the word has to be REACHABLE. The gate reads the
                    # interim transcript, so against the batch transcriber this
                    # worker used to build it was empty for the entire reply and
                    # the agent could not be interrupted at all  -  the opposite
                    # of the fix, and the "it talks over me / cuts itself off"
                    # report. Only ask for a word when the transcriber can
                    # actually produce one mid-utterance.
                    "min_duration": 0.35,
                    "min_words": _interruption_min_words(interim),
                    # True (the SDK default). False buffered everything the
                    # caller said while the agent was uninterruptible and then
                    # transcribed it as a turn once the reply finished, so the
                    # agent answered a question the caller had already abandoned.
                    "discard_audio_if_uninterruptible": True,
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

        Guarded end to end, and that is not defensive habit  -  the SDK treats a
        raise here as "drop this turn". AgentActivity catches it, logs it to its
        own logger, and returns WITHOUT generating a reply: the caller speaks,
        hears nothing back, and the session stays alive to do it again. No error
        event fires, so the session.on("error") handler below never sees it, and
        nothing reaches the console. That is precisely the "it greeted me and
        then went dead" report, and it would look identical for a typo in a
        trace attribute. Routing and telemetry are improvements ON the turn;
        neither may ever cost the turn.
        """
        try:
            self._last_user_text = (new_message.text_content or "").strip()
        except Exception as exc:
            self._last_user_text = ""
            print(f"  [ERROR] could not read the caller's transcript: "
                  f"{type(exc).__name__}: {exc}")

        try:
            self._open_trace()
        except Exception as exc:
            self._trace = None
            print(f"  [ERROR] trace open failed: {type(exc).__name__}: {exc}")

        try:
            self._route_turn(turn_ctx, new_message)
        except Exception as exc:
            # Loud and greppable. This is the line that turns a silently
            # dropped turn into something a log can be searched for.
            print(f"  [ERROR] routing failed for {self._last_user_text!r}: "
                  f"{type(exc).__name__}: {exc}")
            traceback.print_exc()

    def _open_trace(self) -> None:
        """Open the turn's trace.

        A caller turn ends here, so this is where it starts. STT ran upstream
        inside the SDK, so its cost shows in the SDK's own eou metric rather
        than as a span we own.
        """
        self._trace = TurnTrace(session_id=self._session_id)
        self._trace.attributes.update({
            "language": self._router.language,
            "locale": LANGUAGES[self._router.language]["locale"],
            "provider": "livekit-worker",
            "architecture": os.getenv("WORKER_ARCHITECTURE", "cascade").lower(),
            "model": os.getenv("WORKER_LLM_MODEL", "gpt-4o-mini"),
        })
        self._trace.event("caller.transcript", text=self._last_user_text)

    def _note(self, name: str, **attributes) -> None:
        """Record on the open trace, if there is one.

        There may not be: _open_trace() is allowed to fail without taking the
        caller's turn with it, so routing has to survive a trace that is None.
        """
        if self._trace:
            self._trace.event(name, **attributes)

    def _route_turn(self, turn_ctx, new_message) -> None:
        """Force the tools this turn must not be allowed to skip."""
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
            self._note("tool.route_selected", tool="set_language",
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
            self._note("tool.route_selected", tool="get_destination_weather",
                       reason="weather_with_destination")
            print(f"  [route] forced get_destination_weather={target}")

        if required_tool_for(self._last_user_text, self._partner_hotels):
            self._directive(turn_ctx, new_message, _FORCED_RETRIEVAL_DIRECTIVE)
            self._note("tool.route_selected", tool="search_hotel_knowledge",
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
            # Both steps are still best-effort  -  a failure here must not leave
            # the task raising into the event loop  -  but a swallowed one used
            # to look identical to a clean hang-up, so a room that never got
            # deleted (the caller kept paying for an empty session) left no
            # trace at all.
            try:
                await speech.wait_for_playout()
            except Exception as exc:
                print(f"  [hangup] wait_for_playout FAILED: "
                      f"{type(exc).__name__}: {exc}  -  closing anyway")
            try:
                await get_job_context().delete_room()
            except Exception as exc:
                print(f"  [hangup] delete_room FAILED: {type(exc).__name__}: {exc}")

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

        # Cleared before the write, not after: a trace that fails to serialize
        # must not stay open and attach itself to the next caller's turn.
        trace, self._trace = self._trace, None
        if not trace:
            return
        # Telemetry is the last thing a turn does and the least important one.
        # TELEMETRY_JSONL can point somewhere unwritable on a container
        # filesystem, and close_turn runs inside an SDK event callback  -  so an
        # exception here escapes into the SDK's emit rather than anywhere useful.
        try:
            trace.event("assistant.response", text=reply,
                        action=trace.attributes.get("action"))
            trace.attributes.update({
                "language": self._router.language,
                "locale": LANGUAGES[self._router.language]["locale"],
            })
            write_trace(trace.finish())
        except Exception as exc:
            print(f"  [ERROR] trace write failed: {type(exc).__name__}: {exc}")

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
        # The agent now SPEAKS the new language; it also has to HEAR it. Only
        # half of that switch existed, so a caller who asked for Urdu got Urdu
        # replies to English-forced transcripts of what they had said.
        try:
            _retune_stt(self.session.stt, route.language)
        except Exception as exc:
            print(f"  [stt] retune skipped: {type(exc).__name__}: {exc}")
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

    # Where the call currently is, in one place, so the listeners below and the
    # watchdog agree on what "stuck" means.
    state = {
        "agent": "initializing",
        "user": "listening",
        "last_progress": time.monotonic(),
    }

    # Per-turn latency, the measures RUNBOOK Stage 7 asks for. The streaming path
    # can report end-of-utterance delay and time-to-first-token/byte, which the
    # batched loop structurally cannot  -  it has no "first token" to measure.
    @session.on("metrics_collected")
    @_never_raises("metrics_collected")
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
    @_never_raises("conversation_item_added")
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
        # Whatever the turn was doing, it produced something. Used by the
        # watchdog below to tell a slow turn from a stopped one.
        state["last_progress"] = time.monotonic()

    # Nothing was listening for these, so an STT/LLM/TTS failure surfaced as an
    # agent that joined the room and then sat there in silence: no greeting, no
    # answer, no clue why. A wrong or unavailable model name, an expired key, or
    # a project without the transcribe model enabled all land here, and all of
    # them look identical from the caller's seat.
    @session.on("error")
    @_never_raises("error")
    def _on_error(ev) -> None:  # noqa: ANN001
        source = type(getattr(ev, "source", None)).__name__
        print(f"  [ERROR] {source}: {getattr(ev, 'error', ev)!r}")

    # Where a stalled call actually stopped. user: listening/away, agent:
    # initializing/idle/listening/thinking/speaking. A call that never leaves
    # "listening" is not endpointing the turn; one stuck in "thinking" is
    # waiting on the LLM or a tool.
    @session.on("agent_state_changed")
    @_never_raises("agent_state_changed")
    def _on_agent_state(ev) -> None:  # noqa: ANN001
        state["agent"] = getattr(ev, "new_state", "?")
        state["last_progress"] = time.monotonic()
        print(f"  [state] agent {getattr(ev, 'old_state', '?')} -> {state['agent']}")

    @session.on("user_state_changed")
    @_never_raises("user_state_changed")
    def _on_user_state(ev) -> None:  # noqa: ANN001
        state["user"] = getattr(ev, "new_state", "?")
        state["last_progress"] = time.monotonic()
        print(f"  [state] user  {getattr(ev, 'old_state', '?')} -> {state['user']}")

    # Proof the transcriber is alive. Silence here with audio arriving means STT
    # is the stalled stage, which no other log line distinguishes.
    @session.on("user_input_transcribed")
    @_never_raises("user_input_transcribed")
    def _on_transcript(ev) -> None:  # noqa: ANN001
        final = getattr(ev, "is_final", False)
        state["last_progress"] = time.monotonic()
        print(f"  [stt] {'final' if final else 'interim'}: {getattr(ev, 'transcript', '')!r}")

    # The caller spoke and STT returned nothing at all. Indistinguishable from a
    # dead line otherwise, and it is the signature of a transcribe model the
    # project cannot use  -  the request fails per-utterance, so the agent stays
    # in the room and simply never answers.
    @session.on("user_transcription_timeout")
    @_never_raises("user_transcription_timeout")
    def _on_stt_timeout(ev) -> None:  # noqa: ANN001
        print("  [stt] TIMEOUT - audio arrived but no transcript came back")

    @session.on("close")
    @_never_raises("close")
    def _on_close(ev) -> None:  # noqa: ANN001
        print(f"  [close] session closed: {getattr(ev, 'error', None)!r}")
        if watchdog := state.get("watchdog"):
            watchdog.cancel()

    async def _watchdog() -> None:
        """Say, in the log, when a call has stopped moving.

        Everything else here reports a transition. Nothing reported the ABSENCE
        of one, which is the shape every freeze in this file has taken: the last
        line printed looks perfectly healthy, and the next one never comes. This
        turns that into a timestamped line naming the stage it stopped in and
        what the caller had last said.

        Observation only. It does not speak, cancel, or restart anything  -  a
        watchdog that intervenes in a turn it does not understand is how a slow
        call becomes a broken one.
        """
        interval = float(os.getenv("WORKER_STALL_SECONDS", "15"))
        warned = False
        while True:
            await asyncio.sleep(interval / 3)
            idle = time.monotonic() - state["last_progress"]
            # "listening" with an idle caller is a conversation with nothing
            # happening in it, which is not a stall.
            resting = state["agent"] in ("listening", "idle") and state["user"] != "speaking"
            if idle < interval or resting:
                warned = False
                continue
            if not warned:
                print(f"  [stall] no progress for {idle:.0f}s | agent={state['agent']} "
                      f"user={state['user']} | last heard: "
                      f"{concierge._last_user_text!r}")
                warned = True

    await session.start(agent=concierge, room=ctx.room)
    # Kept on `state` rather than in a local: entrypoint returns while the call
    # is still running, so a bare local would be the task's only reference.
    state["watchdog"] = asyncio.create_task(_watchdog())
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
