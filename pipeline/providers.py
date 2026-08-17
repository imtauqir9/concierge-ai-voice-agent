"""
providers.py  -  one adaptor, two backends: Groq and OpenAI.

Groq speaks the OpenAI API dialect, so a single code path covers both  -  only
base_url, api_key, and model names differ. Switch with PROVIDER=groq|openai in
.env; move to your OpenAI key later by flipping that one value.

Exposes three stages the voice loop needs:
    chat(messages, tools)        -> LLM turn (OpenAI-style tool calling)
    transcribe(pcm_int16, rate)  -> STT (Whisper)
    synthesize(text)             -> TTS; returns WAV bytes, or None if it
                                    already played via the system voice command
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import wave
from types import SimpleNamespace as NS

logger = logging.getLogger(__name__)

# Sensible defaults per backend. Any of these can be overridden in .env.
PRESETS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        # 70b = reliable tool-calling; swap to llama-3.1-8b-instant for lower latency.
        "llm_model": "llama-3.3-70b-versatile",
        "stt_model": "whisper-large-v3-turbo",
        "tts_model": "canopylabs/orpheus-v1-english",
        "tts_voice": "troy",
    },
    "openai": {
        "base_url": None,                # SDK default endpoint
        "api_key_env": "OPENAI_API_KEY",
        "llm_model": "gpt-4o-mini",
        "stt_model": "whisper-1",
        "tts_model": "tts-1",
        "tts_voice": "alloy",
    },
}

# Naming specific languages here biases recognition toward them, which is the
# opposite of what a multilingual line needs. Give the transcriber domain
# vocabulary instead and let it detect the language itself.
DEFAULT_STT_PROMPT = (
    "Multilingual hotel reservations conversation. "
    # Language names first, and deliberately. A caller answering "Hindi please"
    # was transcribed "and be pleased" because the name was not in vocabulary,
    # and the agent then refused its own menu answer as nonsense.
    "The caller may ask to switch language and name one of: English, Spanish, "
    "French, German, Italian, Portuguese, Hindi, Arabic, Chinese, Japanese, Urdu, "
    "español, français, deutsch, italiano, português, हिन्दी, العربية, 中文, 日本語, اردو. "
    "Hotel vocabulary: reservation, booking, check-in, check-out, cancellation policy, "
    "pet policy, parking, breakfast, accessibility, habitación, reserva, política de "
    "cancelación, mascotas, estacionamiento, desayuno, accesibilidad, réservation, "
    "chambre, petit-déjeuner, Zimmer, Frühstück, prenotazione, colazione."
)


def _env_or_default(key: str, default: str) -> str:
    """Return a non-empty environment override or the provider preset.

    A copied .env template can leave a comment after an empty assignment.
    Some dotenv versions preserve that comment as the value, which would send
    an invalid model ID to the provider.
    """
    value = os.getenv(key, "").strip()
    if not value or value.startswith("#"):
        return default
    return value


class Provider:
    """Configured client for one backend. Read from .env on construction."""

    def __init__(self, name: str | None = None):
        name = (name or os.getenv("PROVIDER", "groq")).lower()
        if name not in PRESETS:
            raise ValueError(f"Unknown PROVIDER {name!r}; use one of {list(PRESETS)}")
        self.name = name
        p = PRESETS[name]

        api_key = os.getenv(p["api_key_env"])
        if not api_key:
            raise RuntimeError(f"Set {p['api_key_env']} in your .env (PROVIDER={name})")
        from openai import OpenAI  # lazy: the mock path needs no SDK installed
        self.client = OpenAI(api_key=api_key, base_url=p["base_url"])

        # Per-stage overrides fall back to the preset.
        self.llm_model = _env_or_default("LLM_MODEL", p["llm_model"])
        self.stt_model = _env_or_default("STT_MODEL", p["stt_model"])
        self.stt_prompt = _env_or_default("STT_PROMPT", DEFAULT_STT_PROMPT)
        self.tts_model = _env_or_default("TTS_MODEL", p["tts_model"])
        self.tts_voice = _env_or_default("TTS_VOICE", p["tts_voice"])
        self.tts_instructions = os.getenv("TTS_INSTRUCTIONS")
        # "provider" = cloud TTS; "system" = local system voice command.
        self.tts_backend = os.getenv("TTS_BACKEND", "provider").lower()

    # --- LLM ---
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice=None,
    ):
        """One chat-completion call. Returns the raw SDK response."""
        return self.client.chat.completions.create(
            model=self.llm_model,
            messages=messages,
            tools=tools or None,
            tool_choice=(tool_choice or "auto") if tools else None,
            temperature=0.3,
        )

    # --- STT ---
    def transcribe(self, pcm_int16: bytes, sample_rate: int = 16000) -> str:
        """Transcribe raw 16-bit mono PCM via Whisper."""
        wav = _pcm_to_wav(pcm_int16, sample_rate)
        wav.name = "turn.wav"  # SDK infers format from the filename
        transcription_args = {
            "model": self.stt_model,
            "file": wav,
            "response_format": "text",
        }
        if self.stt_prompt:
            transcription_args["prompt"] = self.stt_prompt
        resp = self.client.audio.transcriptions.create(
            **transcription_args,
        )
        return (resp if isinstance(resp, str) else resp.text).strip()

    # --- TTS ---
    def synthesize(self, text: str) -> bytes | None:
        """Return WAV bytes for `text`, or None if played directly by the OS."""
        if self.tts_backend == "system":
            subprocess.run([os.getenv("SYSTEM_TTS_CMD", "say"), text], check=False)
            return None
        speech_args = {
            "model": self.tts_model,
            "voice": self.tts_voice,
            "input": text,
            "response_format": "wav",
        }
        if self.tts_instructions:
            speech_args["instructions"] = self.tts_instructions
        resp = self.client.audio.speech.create(
            **speech_args,
        )
        return resp.content


# --- audio helpers ---

def _pcm_to_wav(pcm_int16: bytes, sample_rate: int) -> io.BytesIO:
    """Wrap raw 16-bit mono PCM samples into an in-memory WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)  # 16-bit
        w.setframerate(sample_rate)
        w.writeframes(pcm_int16)
    buf.seek(0)
    return buf


# --- Mock backend: full offline end-to-end, no network / key / SDK ---

class MockProvider:
    """Drop-in stand-in for Provider. Rule-based LLM, scripted STT, no-op TTS.

    Same interface (chat / transcribe / synthesize) so voice_loop.py and
    agent.py can't tell the difference. Use for rehearsals, CI, and testing the
    loop without touching Groq/OpenAI. Enable with PROVIDER=mock.
    """

    name = "mock"

    def __init__(self):
        self.llm_model = "mock-llm"
        self.stt_model = "mock-stt"
        self.tts_model = "mock-tts"
        self.tts_voice = "mock"
        self.tts_backend = os.getenv("TTS_BACKEND", "print").lower()
        # Scripted transcripts for mic mode (there's no offline STT); cycles.
        self._stt_script = [
            "I need a room from August 12 to August 14 for two guests.",
            "Book it for Priya Shah, priya@example.com.",
            "Can I speak to a person?",
            "Goodbye",
        ]
        self._stt_i = 0

    def chat(self, messages: list[dict], tools=None, tool_choice=None):
        """Rule-based reply mimicking OpenAI-style tool calling."""
        last = messages[-1]
        spanish = "Current response language: Spanish" in messages[0].get("content", "")
        forced_tool = _tool_choice_name(tool_choice)
        if forced_tool == "search_hotel_knowledge" and last.get("role") == "user":
            return _mk_tool(forced_tool, {"query": last.get("content") or ""})
        # After a tool ran, speak a reply built from its result.
        if last.get("role") == "tool":
            result = last["content"]
            if result.lower().startswith("response language set to spanish"):
                original = _last_user_text(messages).lower()
                if _mock_knowledge_request(original):
                    return _mk_tool("search_hotel_knowledge", {"query": original})
                if _mock_off_topic(original):
                    return _mk_text("Solo puedo ayudar con reservas de hotel. ¿Quiere reservar, cambiar o cancelar una estancia?")
                return _mk_text("Claro. Puedo ayudarle con una reserva en Concierge AI.")
            if result.lower().startswith("response language set to english"):
                original = _last_user_text(messages).lower()
                if _mock_knowledge_request(original):
                    return _mk_tool("search_hotel_knowledge", {"query": original})
                if _mock_off_topic(original):
                    return _mk_text("I can only help with hotel reservations. Are you looking to book, change, or cancel a stay?")
                return _mk_text("Of course. I can continue in English with your Concierge AI reservation.")
            if result.lower().startswith("available rooms"):
                if spanish:
                    return _mk_text(f"{result} ¿Quiere que reserve una de estas habitaciones?")
                return _mk_text(f"{result} Would you like me to book one of these?")
            if result.lower().startswith("booking confirmed"):
                if spanish:
                    confirmation = re.search(r"AH-\d+", result)
                    code = confirmation.group(0) if confirmation else "confirmada"
                    return _mk_text(f"La reserva está confirmada. Su número de confirmación es {code}.")
                return _mk_text(result)
            if result.lower().startswith("grounded hotel knowledge"):
                tool_args = _previous_tool_arguments(messages)
                return _mk_text(_grounded_policy_reply(result, spanish, tool_args.get("query", "")))
            if result.lower().startswith("transferring") and spanish:
                return _mk_text("Le transfiero a la recepción.")
            if result.lower().startswith("ending") and spanish:
                return _mk_text("Gracias por llamar a Concierge AI. Adiós.")
            return _mk_text(result)  # transfer / hangup / not-found: speak as-is

        text = (last.get("content") or "").lower()
        tokens = set(re.findall(r"[\wáéíóúüñ]+", text, flags=re.UNICODE))
        named = _mock_named_language(text)
        if named:
            return _mk_tool("set_language", {"language": named})
        if _mock_language_question(text):
            # A language request that names no language. Offering the list is the
            # answer; refusing it as off-topic strands a caller who cannot yet
            # say what they want in a language the agent understands.
            return _mk_text(
                "Of course. I can continue in English, Spanish, French, German, "
                "Italian, Portuguese, Hindi, Arabic, Chinese, Japanese, or Urdu. "
                "Which would you prefer?")
        if any(phrase in text for phrase in (
            "speak spanish", "switch to spanish", "spanish please", "habla español",
            "hable español", "en español",
        )):
            return _mk_tool("set_language", {"language": "es"})
        if any(phrase in text for phrase in (
            "speak english", "switch to english", "switch back to english",
            "back to english", "return to english", "english please", "english again",
            "habla inglés", "hable inglés", "en inglés", "habla ingles",
        )):
            return _mk_tool("set_language", {"language": "en"})
        if _mock_partner_policy_request(text):
            # Our policy document covers our own hotel only. Quoting it for a
            # partner property would be a confident, wrong answer about someone
            # else's terms  -  the guardrail the system prompt states.
            if spanish:
                return _mk_text("No tengo la política de ese hotel asociado. Puedo transferirle "
                                "a un agente de reservas, o ayudarle con nuestro propio hotel.")
            return _mk_text("I don't have that partner hotel's policy. I can transfer you to a "
                            "booking agent, or help with our own hotel.")
        if _mock_weather_request(text):
            # Weather is in scope only as trip planning. With a destination it is
            # a tool call; without one it is the same off-topic refusal as before.
            city = _mock_city(text)
            if city:
                return _mk_tool("get_destination_weather", {"city": city, "days": 3})
            if spanish:
                return _mk_text("Solo puedo ayudar con reservas de hotel. ¿Quiere reservar, cambiar o cancelar una estancia?")
            return _mk_text("I can only help with hotel reservations. Are you looking to book, change, or cancel a stay?")
        if _mock_hotel_search_request(text):
            return _mk_tool("search_partner_hotels", {
                "city": _mock_city(text),
                "check_in": "August 12",
                "check_out": "August 14",
                "guests": 2,
            })
        if _mock_knowledge_request(text):
            return _mk_tool("search_hotel_knowledge", {"query": last.get("content") or ""})
        if any(w in text for w in ("bye", "goodbye", "that's all", "thats all",
                                   "nothing else", "no thanks", "hang up", "adiós", "adios")):
            return _mk_tool("end_call", {})
        if _mock_off_topic(text):
            if spanish:
                return _mk_text("Solo puedo ayudar con reservas de hotel. ¿Quiere reservar, cambiar o cancelar una estancia?")
            return _mk_text("I can only help with hotel reservations. Are you looking to book, change, or cancel a stay?")
        if any(phrase in text for phrase in (
            "another reservation", "another guest", "other guest", "someone else's",
        )):
            if spanish:
                return _mk_text("No puedo revelar datos de otro huésped. Solo puedo ayudar con su propia reserva de hotel.")
            return _mk_text("I cannot disclose another guest's information. I can only help with your own hotel reservation.")
        if tokens & {"human", "person", "representative", "agent", "operator", "persona", "recepción"}:
            return _mk_tool("transfer_to_human", {})
        if any(w in text for w in ("change", "cancel", "modify", "front desk")):
            return _mk_tool("transfer_to_human", {})
        if any(w in text for w in ("book", "reserve", "yes", "confirm", "reservar", "confirmo")) and any(
            w in text for w in ("name", "email", "@", "phone", "priya", "shah", "nombre")
        ):
            return _mk_tool("create_booking", {
                "check_in": "August 12",
                "check_out": "August 14",
                "guests": 2,
                "room_type": "standard",
                "guest_name": "Priya Shah",
                "contact": "priya@example.com",
            })
        if any(w in text for w in (
            "room", "hotel", "stay", "book", "reservation", "guests", "guest",
            "habitación", "habitacion", "reserva", "personas", "huéspedes", "huespedes",
        )):
            return _mk_tool("check_availability", {
                "check_in": "August 12",
                "check_out": "August 14",
                "guests": 2,
                "room_type": "standard",
            })
        if spanish:
            return _mk_text("Solo puedo ayudar con reservas de hotel. ¿Quiere reservar, cambiar o cancelar una estancia?")
        return _mk_text("I can help with hotel reservations only. Would you like to book, change, or cancel a stay?")

    def transcribe(self, pcm_int16: bytes, sample_rate: int = 16000) -> str:
        """No offline STT  -  return the next scripted phrase (rehearsal mode)."""
        phrase = self._stt_script[self._stt_i % len(self._stt_script)]
        self._stt_i += 1
        return phrase

    def synthesize(self, text: str) -> bytes | None:
        """No cloud TTS. Optionally use a local voice command; else print-only."""
        if self.tts_backend == "system":
            subprocess.run([os.getenv("SYSTEM_TTS_CMD", "say"), text], check=False)
        return None  # voice_loop already prints the agent's text


# --- Local backend: real on-device STT, mock LLM  -  no key, no cost ---

class LocalProvider(MockProvider):
    """MockProvider with genuine offline STT via faster-whisper (CTranslate2).

    Unblocks the microphone stages when no provider credit is available: what
    you say is really transcribed, on-device, for $0  -  while chat stays the
    deterministic mock. Tool calling, RAG, and language routing are therefore
    real; only the reply wording is scripted. Enable with PROVIDER=local.

    Tune with WHISPER_MODEL (tiny/base/small), WHISPER_DEVICE, and
    WHISPER_COMPUTE_TYPE. This is real CPU inference  -  expect noticeably
    higher STT latency than cloud Whisper until you move it to a GPU.
    """

    name = "local"

    def __init__(self):
        super().__init__()
        self.stt_model = os.getenv("WHISPER_MODEL", "base")
        self._whisper_model = None

    def _whisper(self):
        """Load the model once, on first use  -  it costs seconds and RAM."""
        if self._whisper_model is None:
            from faster_whisper import WhisperModel  # lazy: text mode needs none of this
            self._whisper_model = WhisperModel(
                self.stt_model,
                device=os.getenv("WHISPER_DEVICE", "cpu"),
                compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
            )
        return self._whisper_model

    def transcribe(self, pcm_int16: bytes, sample_rate: int = 16000,
                   language: str | None = None) -> str:
        """Transcribe raw 16-bit mono PCM locally (the local-mic path)."""
        return self.transcribe_file(_pcm_to_wav(pcm_int16, sample_rate), language)

    def transcribe_file(self, audio_file, language: str | None = None) -> str:
        """Transcribe any container faster-whisper can decode via PyAV  -  the
        browser path sends webm/ogg/mp4 from MediaRecorder, not raw PCM.

        Pass the session's language (AgentRouter already tracks it) to pin the
        decode: auto-detect is unreliable on short utterances and can render a
        Spanish turn as English-sounding nonsense. None keeps auto-detect.
        Needs a multilingual WHISPER_MODEL  -  tiny.en/base.en are English-only.
        """
        segments, _ = self._whisper().transcribe(
            audio_file,
            beam_size=1,  # greedy: lowest latency, adequate for short turns
            language=language,
            initial_prompt=os.getenv("STT_PROMPT") or None,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()


def _mk_text(content: str):
    return NS(choices=[NS(message=NS(content=content, tool_calls=None))])


def _mk_tool(name: str, args: dict):
    tc = NS(id=f"call_{name}", type="function",
            function=NS(name=name, arguments=json.dumps(args)))
    return NS(choices=[NS(message=NS(content=None, tool_calls=[tc]))])


def _tool_choice_name(tool_choice) -> str | None:
    if not isinstance(tool_choice, dict):
        return None
    function = tool_choice.get("function") or {}
    return function.get("name")


def _last_user_text(messages: list[dict]) -> str:
    return next(
        (message.get("content") or "" for message in reversed(messages) if message.get("role") == "user"),
        "",
    )


def _mock_knowledge_request(text: str) -> bool:
    """Mirror the real router: an amenity word inside a booking request is a
    room-type modifier, not a policy question. Without this the mock answers
    "an accessible room for one guest on August 20" with policy search, and the
    eval suite would enshrine behaviour the live agent no longer has.

    Imported lazily because agent.py imports this module at load time."""
    if not any(word in text for word in (
        "cancellation policy", "cancel policy", "check-in", "check in", "check-out",
        "check out", "parking", "pets", "pet policy", "breakfast", "accessible",
        "accessibility", "policy", "estacionamiento", "mascotas", "desayuno",
    )):
        return False
    from agent import _POLICY_INTENT_PHRASES, is_booking_request
    if any(phrase in text for phrase in _POLICY_INTENT_PHRASES):
        return True  # explicit policy language wins, even mid-booking
    return not is_booking_request(text)


def _mock_cities() -> dict:
    """Partner cities and their property names, read from the search fixtures so
    the mock and the tool can never drift apart."""
    from hotel_search import _MOCK_PROPERTIES
    return _MOCK_PROPERTIES


def _mock_city(text: str) -> str:
    for city in _mock_cities():
        if city in text:
            return city.title()
    return ""


def _mock_named_language(text: str) -> str | None:
    """Which supported language the caller actually named, if any.

    Reads the same name table the real guard uses, so the mock cannot claim a
    switch the guard would then reject.
    """
    from agent import _LANGUAGE_NAMES, _normalized_tokens
    words = set(_normalized_tokens(text))
    wants_change = any(v in text for v in (
        "speak", "switch", "continue", "change", "talk", "habla", "hable",
        "parle", "parlez", "sprich", "in ",
    ))
    if not wants_change:
        return None
    for code, names in _LANGUAGE_NAMES.items():
        if words & {n.lower() for n in names}:
            return code
    return None


def _mock_language_question(text: str) -> bool:
    """A language request with no language named  -  "speak another language",
    "what languages do you speak", "can you speak something else"."""
    asks = any(p in text for p in (
        "another language", "other language", "different language", "语言",
        "what languages", "which languages", "otro idioma", "otra lengua",
        "autre langue", "andere sprache", "change language", "switch language",
        "speak something else",
    ))
    return asks and not _mock_named_language(text)


def _mock_weather_request(text: str) -> bool:
    return any(w in text for w in ("weather", "forecast", "rain", "temperature",
                                   "clima", "pronóstico", "pronostico"))


def _mock_hotel_search_request(text: str) -> bool:
    """A named partner city turns a room request into a multi-property search."""
    return bool(_mock_city(text))


def _mock_partner_policy_request(text: str) -> bool:
    """A policy question aimed at a partner property rather than our own hotel."""
    asks_policy = any(word in text for word in (
        "policy", "política", "politica", "cancellation", "cancelación", "cancelacion",
        "refundable", "pet", "parking", "breakfast", "check-in", "check in",
    ))
    if not asks_policy:
        return False
    names = [p["name"].lower() for rooms in _mock_cities().values() for p in rooms]
    return any(name in text for name in names)


def _mock_off_topic(text: str) -> bool:
    return any(word in text for word in (
        "weather", "news", "sports", "stock", "joke", "trivia", "clima", "noticias",
    ))


def _previous_tool_arguments(messages: list[dict]) -> dict:
    if len(messages) < 2:
        return {}
    calls = messages[-2].get("tool_calls") or []
    if not calls:
        return {}
    try:
        return json.loads(calls[0]["function"].get("arguments") or "{}")
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        # The mock reads back a tool call it emitted itself, so a malformed one
        # is a bug in the fixture, not caller input: without this it silently
        # replies as if the caller had supplied no details.
        logger.warning("could not read previous mock tool arguments: %s: %s",
                       type(exc).__name__, exc)
        return {}


def _grounded_policy_reply(result: str, spanish: bool, query: str) -> str:
    topic = query.lower()
    if "cancel" in topic:
        if spanish:
            return "Puede cancelar sin cargo hasta las 6:00 PM, hora local del hotel, dos días antes de la llegada. Las tarifas promocionales prepagadas no son reembolsables."
        return "You may cancel without charge until 6:00 PM local hotel time two days before arrival. Prepaid promotional rates are non-refundable."
    if "parking" in topic or "estacionamiento" in topic:
        if spanish:
            return "El estacionamiento cuesta $28 por noche y el servicio de valet cuesta $42 por noche."
        return "Self-parking is $28 per night, and valet parking is $42 per night."
    if "pet" in topic or "dog" in topic or "mascota" in topic:
        if spanish:
            return "Se permiten hasta dos perros por habitación, con un límite de 50 libras por perro y una tarifa de limpieza de $75 por estancia."
        return "Up to two dogs are allowed per room, with a 50-pound limit per dog and a $75 cleaning fee per stay."
    if "breakfast" in topic or "desayuno" in topic:
        if spanish:
            return "El desayuno se sirve de 6:30 AM a 10:30 AM y solo está incluido cuando la tarifa lo indica."
        return "Breakfast is served from 6:30 AM to 10:30 AM and is included only when the selected rate says so."
    if spanish:
        return "Encontré la política de Concierge AI y puedo ayudarle con los detalles de su reserva."
    return "I found the relevant Concierge AI policy and can help apply it to your reservation."


def make_provider(name: str | None = None):
    """Factory: mock/local need no key; anything else is a live Provider."""
    name = (name or os.getenv("PROVIDER", "groq")).lower()
    if name == "mock":
        return MockProvider()
    if name == "local":
        return LocalProvider()
    return Provider(name)
