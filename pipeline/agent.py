"""
agent.py  -  the "brain" (Layer B). LLM + tool loop over a Provider.

Tools mirror a hotel reservations desk:
    check_availability -> find matching rooms
    create_booking     -> reserve a room
    transfer_to_human  -> front desk / human queue
    end_call           -> caller done (real system: SIP BYE)

Uses OpenAI-style function calling, which both Groq and OpenAI support, so this
file is provider-agnostic  -  it only talks to Provider.chat().
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from datetime import date
from difflib import SequenceMatcher

from hotel_search import search_hotels
from knowledge import search_hotel_knowledge
from weather import destination_weather
from providers import Provider
from router import AgentRouter, LANGUAGES, LANGUAGE_CHOICES, LANGUAGE_CODES
from telemetry import TurnTrace

logger = logging.getLogger(__name__)


class LanguageChangeRejected(Exception):
    """The model asked for a language the caller never named.

    Raised and handled inside the tool loop only. It replaces a bare
    `raise PermissionError`, which was indistinguishable from a real
    PermissionError escaping the router or a file read underneath it.
    """


SYSTEM_PROMPT = """You are a friendly phone reservations agent for Concierge AI.
Your only job is hotel room booking support: new reservations, availability,
room options, rates returned by tools, changing/canceling reservations, and
transferring to the front desk. Hotel policies and amenities are in scope even
when the caller asks about them during an incomplete booking flow.

You can book rooms at our own hotel and at partner hotels in other cities.
Choose the tool by one test only: did the caller name a city?
- A city was named ("a hotel in Chicago", "something in San Francisco")
  -> call search_partner_hotels with that city.
- No city was named ("a room from the 12th to the 14th for two")
  -> they mean our own hotel -> call check_availability.
Never ask the caller which of the two they want; decide from whether a city was
said. search_hotel_knowledge is NOT a hotel finder  -  it only reads our own
hotel's policy document, and never lists properties.

Guardrails:
- Do not answer questions outside hotel booking support, including news, trivia,
  coding, medical, legal, finance, or general assistant tasks.
- For off-topic requests, politely say you can only help with hotel reservations
  and ask whether they want to book, change, or cancel a stay.
- Weather is in scope ONLY as trip planning for a destination. If the caller
  names a city they are travelling to, call get_destination_weather. If they ask
  about the weather with no destination in the conversation, do not call it and
  do not answer  -  say you can only help with hotel reservations, exactly as
  for any other off-topic request.
- Never invent availability, rates, confirmation numbers, policies, or guest
  details. Use tools for availability and booking. Use search_hotel_knowledge
  for cancellation rules, policies, amenities, accessibility, parking, pets,
  breakfast, and check-in or check-out details. Answer the caller's latest
  in-scope question before returning to missing booking details.
- search_hotel_knowledge describes our own hotel ONLY. Never quote our
  cancellation, parking, pet, breakfast, or check-in terms for a partner hotel
  found through search_partner_hotels. If a caller asks about the terms at one
  of those properties, say plainly that you do not have that property's policy,
  and offer to help with our own hotel instead. In that one case, answer in
  words rather than transferring immediately.
- Everywhere else, a control action means calling its tool, not describing it.
  If the caller asks for a person, call transfer_to_human in the same turn  -
  saying you will transfer without calling the tool leaves them waiting forever.
- Never quote a nightly rate that no tool returned, and never claim a property
  is available when the search returned none.
- Keep replies short and spoken-friendly: one or two sentences, no bullet lists,
  no markdown, no emoji.
- When the caller asks to speak, continue, switch, or switch back in a supported
  language, call set_language immediately. Do not change language merely because
  the caller uses a short word or courtesy phrase from another language. After
  the tool result, answer in the selected language.
- Anything about which language you speak is IN SCOPE and must never get the
  off-topic refusal. If the caller asks to change language or asks what you
  speak but names no language, do not call set_language  -  ask which one they
  would like and name the supported choices. Then switch when they answer.
- Offer that list at most ONCE per call. If you have already offered it and
  the reply is still unclear, do not repeat it  -  ask them to say only the
  language name, nothing else. Never read the list twice in a row.
- You are hearing a phone line, so transcripts are sometimes wrong. If a turn
  reads as nonsense, never answer it with the off-topic refusal  -  say you did
  not catch that and ask them to repeat. When you have just asked a question,
  treat the next turn as an attempt to answer THAT question: if you offered the
  language list and the reply is garbled but sounds like a language, ask which
  of the choices they meant rather than dismissing it.

Booking flow:
1. First collect only check-in date, check-out date, guest count, and optional
   room type preference.
2. Once dates and guests are known, call check_availability immediately, even
   if no room type preference was given.
3. Offer the available room options and ask which one they want.
4. Only after the caller chooses or confirms a room, collect guest name and
   phone or email.
5. Before booking, summarize the selected room and ask for confirmation.
6. After the caller confirms and required details are present, call create_booking.
7. If the caller asks for a person or the request is outside what you can do,
   call transfer_to_human. When the conversation is clearly over, call end_call."""

# Appended rather than inlined: the list is generated from the router, so adding
# a language is a one-line change in one file.
SYSTEM_PROMPT += f"\n\nSupported response languages: {LANGUAGE_CHOICES}."

# OpenAI-style tool schema (works on Groq too).
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_language",
            "description": "Set the response language for this call when the caller asks to speak, "
                           "continue, switch, or switch back in a supported language. Only call for an "
                           "explicit language-change request, not an isolated foreign word or courtesy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string",
                        "enum": LANGUAGE_CODES,
                        "description": "Requested response language as an ISO code. Supported: "
                                       + ", ".join(f"{code} {cfg['name']}"
                                                   for code, cfg in LANGUAGES.items()) + ".",
                    },
                },
                "required": ["language"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": "Check hotel room availability for dates, guests, and optional room type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "check_in": {
                        "type": "string",
                        "description": "Check-in date as stated by the caller.",
                    },
                    "check_out": {
                        "type": "string",
                        "description": "Check-out date as stated by the caller.",
                    },
                    "guests": {
                        "type": "integer",
                        "description": "Number of guests.",
                    },
                    "room_type": {
                        "type": "string",
                        "description": "Optional preference: standard, king, suite, family, or accessible.",
                    },
                },
                "required": ["check_in", "check_out", "guests"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_booking",
            "description": "Create a hotel booking after the caller confirms the room option.",
            "parameters": {
                "type": "object",
                "properties": {
                    "check_in": {"type": "string"},
                    "check_out": {"type": "string"},
                    "guests": {"type": "integer"},
                    "room_type": {"type": "string"},
                    "guest_name": {"type": "string"},
                    "contact": {
                        "type": "string",
                        "description": "Phone number or email for the booking.",
                    },
                },
                "required": [
                    "check_in",
                    "check_out",
                    "guests",
                    "room_type",
                    "guest_name",
                    "contact",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_partner_hotels",
            "description": "Search bookable partner hotels in a city for a date range. Use when "
                           "the caller wants to stay in another city, names a destination, or asks "
                           "what is available somewhere. For rooms at our own hotel, use "
                           "check_availability instead.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Destination city as stated by the caller.",
                    },
                    "check_in": {"type": "string", "description": "Check-in date."},
                    "check_out": {"type": "string", "description": "Check-out date."},
                    "guests": {"type": "integer", "description": "Number of guests."},
                    "max_price": {
                        "type": "integer",
                        "description": "Optional nightly budget ceiling in USD.",
                    },
                    "min_rating": {
                        "type": "number",
                        "description": "Optional minimum guest rating, for example 4.0.",
                    },
                },
                "required": ["city", "check_in", "check_out", "guests"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_destination_weather",
            "description": "Get the weather forecast for a destination the caller is booking or "
                           "asking about. Only for trip planning tied to a stay. Requires a city; "
                           "never call it for general weather chat with no destination.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Destination city the caller is travelling to.",
                    },
                    "days": {
                        "type": "integer",
                        "description": "How many days of forecast, 1 to 7. Defaults to 3.",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_hotel_knowledge",
            "description": "Read our OWN hotel's policy document. This does NOT find or search for "
                           "hotels  -  use search_partner_hotels for that. Use this only for "
                           "cancellation rules, check-in or check-out times, parking, pets, "
                           "breakfast, accessibility, and other questions about our own property.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The caller's policy or hotel-information question.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_human",
            "description": "Hand the call to a human agent queue. Use when the caller "
                           "asks for a person or the request is out of scope.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "end_call",
            "description": "End the call politely when the conversation is finished.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# Explicit policy language. Always forces retrieval, including in the middle of a
# booking  -  a caller giving dates may still ask what the cancellation terms are,
# and that answer must be grounded.
_POLICY_INTENT_PHRASES = (
    "cancellation policy", "cancelation policy", "cancellation fee", "cancel fee",
    "cancellation charge", "when can i cancel", "refundable", "non-refundable",
    "pet policy", "pets allowed", "dogs allowed", "bring my dog", "bring a pet",
    "política de cancelación", "politica de cancelacion",
)

# Amenity words that carry policy intent only in isolation. Inside a booking
# request the same word is a room-type or feature modifier  -  "an accessible
# room for one guest on August 20" is availability, not a policy question  -  and
# forcing retrieval there produces a spurious tool call before check_availability.
_AMENITY_INTENT_PHRASES = (
    "parking", "valet", "breakfast", "check-in", "check in", "check-out",
    "check out", "accessibility", "accessible room", "wi-fi", "wifi", "amenities",
    "mascotas", "estacionamiento", "desayuno", "accesibilidad",
)

_KNOWLEDGE_INTENT_PHRASES = _POLICY_INTENT_PHRASES + _AMENITY_INTENT_PHRASES

_FUZZY_AMENITY_TERMS = (
    "mascota", "mascotas", "pet", "pets", "parking", "estacionamiento",
    "breakfast", "desayuno", "accessibility", "accesibilidad", "wifi",
)

# Signals that the caller is asking to reserve rather than asking about a rule:
# a guest or night count, a date range, a month with a day, or a direct request
# for a room. Any one of these downgrades an amenity word to a modifier.
_BOOKING_REQUEST_PATTERNS = (
    r"\b\d+\s*(guest|guests|adult|adults|people|person|persons|night|nights|noches|personas)\b",
    r"\bfor\s+(one|two|three|four|five|six|\d+)\b",
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d",
    r"\b(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\s+\d",
    r"\b(do you have|are there any|need a room|want a room|book a room|reserve a room|"
    r"any availability|is anything available|necesito una habitaci|quiero reservar)\b",
)

# A switch only happens when the caller names the target language. Each entry
# lists what they might actually say: the English name, the native name, and
# common spellings that survive accent-stripping in _normalized_tokens().
_LANGUAGE_NAMES = {
    "en": {"english", "ingles", "inglés", "anglais", "englisch"},
    "es": {"spanish", "espanol", "español", "espagnol", "spanisch"},
    "fr": {"french", "francais", "français", "franzosisch", "frances"},
    "de": {"german", "deutsch", "aleman", "alemán", "allemand"},
    "it": {"italian", "italiano", "italien", "italienisch"},
    "pt": {"portuguese", "portugues", "português", "portugais"},
    "hi": {"hindi", "hindustani"},
    "ar": {"arabic", "arabe", "arabisch", "arabe"},
    "zh": {"chinese", "mandarin", "chino", "chinois"},
    "ja": {"japanese", "japones", "japonés", "japonais"},
    "ur": {"urdu", "urdoo"},
}


def _normalized_tokens(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(
        character for character in decomposed
        if not unicodedata.combining(character)
    )
    return re.findall(r"[a-z0-9]+", normalized)


def _has_fuzzy_term(tokens: list[str], terms: tuple[str, ...], cutoff: float = 0.82) -> bool:
    return any(
        SequenceMatcher(None, token, term).ratio() >= cutoff
        for token in tokens
        for term in terms
    )


# "Yes" in the languages a caller might already be trying to speak. Kept short
# and unambiguous: these only ever confirm a language the agent itself just
# proposed, never initiate a switch on their own.
_AFFIRMATIONS = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "please", "correct",
    "si", "claro", "oui", "ja", "hai", "haan", "ji", "sim", "na'am", "naam",
    "shi", "hao", "aiwa", "bilkul",
}


def is_affirmation(text: str) -> bool:
    """A short, purely affirmative turn  -  "yes", "sure", "haan, please"."""
    tokens = _normalized_tokens(text)
    return bool(tokens) and len(tokens) <= 4 and bool(set(tokens) & _AFFIRMATIONS)


def explicit_language_request(text: str, language: str,
                              proposed_language: str | None = None) -> bool:
    """Require the target language to have been named before changing state.

    Named by the caller normally  -  but also by the AGENT on the turn before.
    When the agent asks "would you like to continue in Urdu?", a caller saying
    "yes" has explicitly chosen it; rejecting that leaves them confirming a
    switch that never happens, which is exactly the dead end this guard exists
    to prevent in the other direction.

    An affirmation alone is never enough: it only counts for the language the
    agent just offered, so a stray "yes" cannot flip the session.
    """
    if language_named_in(text) == language:
        return True
    return bool(proposed_language) and proposed_language == language and is_affirmation(text)


def is_booking_request(text: str) -> bool:
    """True when the caller is asking to reserve: dates, guest counts, or a
    direct request for a room."""
    normalized = " ".join(text.lower().split())
    return any(re.search(pattern, normalized) for pattern in _BOOKING_REQUEST_PATTERNS)


_WEATHER_WORDS = ("weather", "forecast", "temperature", "how hot", "how cold",
                  "will it rain", "raining", "clima", "pronostico", "pronóstico",
                  "météo", "meteo", "wetter", "मौसम", "موسم")

# "the weather in Houston", "forecast for Paris", "weather there in Tokyo".
_CITY_AFTER = re.compile(
    r"\b(?:in|for|at)\s+([A-Z][a-zA-Z]+(?:[ -][A-Z][a-zA-Z]+){0,2})")


def weather_request_in(text: str) -> tuple[bool, str | None]:
    """Is this a weather question, and which destination does it name?

    Returned as a fact rather than left to the model. Asked four times in a row
    for the weather in Houston, the agent refused every time  -  the tool was
    registered and the prompt permitted it, but nothing made calling it certain.
    """
    lowered = " ".join((text or "").lower().split())
    if not any(word in lowered for word in _WEATHER_WORDS):
        return False, None
    match = _CITY_AFTER.search(text or "")
    return True, match.group(1).strip() if match else None


def languages_named_in(text: str) -> set[str]:
    """Every supported language named in a piece of text.

    Distinguishes a proposal from a menu. When the agent reads the full list of
    choices it names all of them, and treating that as "the language I just
    offered" let an unrelated later "yes" switch the call on its own.
    """
    raw = (text or "").lower()
    found = set()
    for code, config in LANGUAGES.items():
        native = config.get("native", "").lower()
        if native and native != config["name"].lower() and native in raw:
            found.add(code)
    tokens = set(_normalized_tokens(text or ""))
    for code, names in _LANGUAGE_NAMES.items():
        if tokens & {n.lower() for n in names}:
            found.add(code)
    return found


def language_named_in(text: str) -> str | None:
    """Which supported language a piece of text names, if any.

    Also run over the agent's own previous reply, so a caller's "yes" can be
    resolved against whatever it just proposed.
    """
    raw = (text or "").lower()
    # Native names first, matched on the raw string. _normalized_tokens keeps
    # only [a-z0-9], so "اردو", "中文", and "हिन्दी" vanish before matching  -  and a
    # caller naming their own language in its own script is the likeliest case.
    for code, config in LANGUAGES.items():
        native = config.get("native", "").lower()
        if native and native != config["name"].lower() and native in raw:
            return code
    tokens = set(_normalized_tokens(text or ""))
    for code, names in _LANGUAGE_NAMES.items():
        if tokens & {n.lower() for n in names}:
            return code
    return None


def required_tool_for(text: str, partner_hotels: set[str] | None = None) -> str | None:
    """Route high-confidence knowledge intents before probabilistic LLM selection.

    Explicit policy language always forces retrieval. A bare amenity word only
    forces it when the turn is not a booking request  -  otherwise "an accessible
    room for one guest" is routed to policy search instead of availability.

    partner_hotels are properties offered by search_hotels this call. A policy
    question naming one of them must NOT be forced into our knowledge base: that
    document describes our own hotel, and answering from it would state another
    property's terms with false confidence. Forcing here would override the
    system prompt's guardrail, so the suppression has to happen at this layer.
    """
    normalized = " ".join(text.lower().split())

    if partner_hotels and any(name.lower() in normalized for name in partner_hotels):
        return None

    if any(phrase in normalized for phrase in _POLICY_INTENT_PHRASES):
        return "search_hotel_knowledge"

    booking = is_booking_request(normalized)
    if any(phrase in normalized for phrase in _AMENITY_INTENT_PHRASES):
        return None if booking else "search_hotel_knowledge"

    tokens = _normalized_tokens(text)
    if _has_fuzzy_term(tokens, _FUZZY_AMENITY_TERMS):
        return None if booking else "search_hotel_knowledge"

    has_policy = _has_fuzzy_term(tokens, ("policy", "politica"))
    has_cancellation = _has_fuzzy_term(tokens, ("cancellation", "cancelacion"))
    if has_policy and has_cancellation:
        return "search_hotel_knowledge"
    return None


def today_directive() -> str:
    """Tell the model what day it is.

    Callers say "August 12", not "2026-08-12". Without an anchor the model
    invents a year  -  observed producing 2023, a date in the past, which a real
    booking system would reject. Built at call time, not import time, so a
    long-running worker does not freeze yesterday's date.
    """
    today = date.today()
    return (f"Today's date is {today.isoformat()}. Resolve partial or relative "
            f"dates from it, and assume the next occurrence of a month and day "
            f"that has already passed this year.")


def _named_tool_choice(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


# --- Mock tool implementations (swap for real backends in production) ---

_ROOMS = {
    "standard": {"name": "Standard Queen", "rate": "$189/night", "capacity": 2},
    "king": {"name": "Deluxe King", "rate": "$229/night", "capacity": 2},
    "suite": {"name": "Harbor Suite", "rate": "$329/night", "capacity": 4},
    "family": {"name": "Family Double Queen", "rate": "$269/night", "capacity": 5},
    "accessible": {"name": "Accessible Queen", "rate": "$199/night", "capacity": 2},
}


def _normalize_room_type(value: str | None) -> str | None:
    room_type = (value or "").strip().lower()
    if not room_type:
        return None
    for key in _ROOMS:
        if key in room_type:
            return key
    if "double" in room_type:
        return "family"
    if "queen" in room_type:
        return "standard"
    return None


def run_tool(name: str, args: dict) -> dict:
    """Execute a tool call. The optional 'action' key is a control signal for
    the voice loop ('transfer' -> SIP REFER, 'hangup' -> SIP BYE)."""
    if name == "check_availability":
        guests = int(args.get("guests") or 1)
        preferred = _normalize_room_type(args.get("room_type"))
        rooms = []
        for key, room in _ROOMS.items():
            if preferred and key != preferred:
                continue
            if guests <= room["capacity"]:
                rooms.append(f"{room['name']} at {room['rate']}")
        if not rooms:
            return {
                "result": "No matching rooms are available for that guest count. "
                          "Offer to transfer to the front desk.",
            }
        return {
            "result": "Available rooms for "
                      f"{args.get('check_in')} to {args.get('check_out')}: "
                      f"{'; '.join(rooms)}.",
        }
    if name == "create_booking":
        room_key = _normalize_room_type(args.get("room_type")) or "standard"
        room = _ROOMS[room_key]
        return {
            "result": "Booking confirmed. Confirmation AH-4827 for "
                      f"{args.get('guest_name')} in a {room['name']} from "
                      f"{args.get('check_in')} to {args.get('check_out')} for "
                      f"{args.get('guests')} guest(s). Confirmation sent to "
                      f"{args.get('contact')}.",
        }
    if name == "search_partner_hotels":
        return search_hotels(
            city=str(args.get("city", "")),
            check_in=str(args.get("check_in", "")),
            check_out=str(args.get("check_out", "")),
            guests=int(args.get("guests") or 2),
            max_price=args.get("max_price"),
            min_rating=args.get("min_rating"),
        )
    if name == "get_destination_weather":
        return destination_weather(str(args.get("city", "")), int(args.get("days") or 3))
    if name == "search_hotel_knowledge":
        return search_hotel_knowledge(str(args.get("query", "")))
    if name == "transfer_to_human":
        return {"result": "Transferring you to the front desk.", "action": "transfer"}
    if name == "end_call":
        return {"result": "Ending the call.", "action": "hangup"}
    # Reachable only if TOOLS and this dispatch disagree, which is a bug rather
    # than caller input, and the model would otherwise absorb it in silence.
    logger.error("unknown tool requested: %r", name)
    return {"result": f"Unknown tool: {name}"}


class Agent:
    """LLM + tool loop for one call. Holds conversation history."""

    def __init__(self, provider: Provider):
        self.provider = provider
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.router = AgentRouter()
        self.current_language = "en"
        self.current_locale = LANGUAGES["en"]["locale"]
        self.last_trace: TurnTrace | None = None
        self.last_sources: list[str] = []
        # Partner properties offered during this call. Used to stop forced
        # retrieval from answering "what is the policy at <partner>?" out of our
        # own hotel's policy document.
        self.known_partner_hotels: set[str] = set()

    def _proposed_language(self) -> str | None:
        """The language named in the agent's most recent spoken reply, if any."""
        for message in reversed(self.messages):
            if message.get("role") == "assistant" and message.get("content"):
                return language_named_in(message["content"])
        return None

    def respond(self, user_text: str, trace: TurnTrace | None = None) -> tuple[str, str | None]:
        """Take the caller's transcript, return (spoken_reply, action|None).

        Loops until the model produces a plain text reply, executing any tool
        calls in between. `action` is the last control signal seen (transfer/
        hangup), which the voice loop uses to end the call.
        """
        trace = trace or TurnTrace()
        self.last_trace = trace
        self.last_sources = []

        with trace.span("routing"):
            route = self.router.route()
            self.current_language = route.language
            self.current_locale = route.locale
            self.messages[0]["content"] = (
                f"{SYSTEM_PROMPT}\n\n{today_directive()}\n\n{self.router.instruction()}"
            )
        trace.event(
            "router.selected",
            language=route.language,
            locale=route.locale,
            changed=route.changed,
            reason=route.reason,
        )
        trace.attributes.update({
            "language": route.language,
            "locale": route.locale,
            "provider": getattr(self.provider, "name", "unknown"),
            "model": getattr(self.provider, "llm_model", "unknown"),
        })
        trace.event("caller.transcript", text=user_text)
        self.messages.append({"role": "user", "content": user_text})
        action: str | None = None
        required_tool = required_tool_for(user_text, self.known_partner_hotels)
        if required_tool:
            trace.event(
                "tool.route_selected",
                tool=required_tool,
                reason="hotel_knowledge_intent",
            )
        first_model_call = True

        while True:
            with trace.span("llm", model=getattr(self.provider, "llm_model", "unknown")):
                tool_choice = (
                    _named_tool_choice(required_tool)
                    if first_model_call and required_tool
                    else None
                )
                resp = self.provider.chat(
                    self.messages,
                    tools=TOOLS,
                    tool_choice=tool_choice,
                )
                first_model_call = False
            msg = resp.choices[0].message

            if not msg.tool_calls:
                reply = msg.content or ""
                self.messages.append({"role": "assistant", "content": reply})
                trace.event("assistant.response", text=reply, action=action)
                return reply, action

            # Record the assistant's tool-call turn, then answer each call.
            self.messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name,
                                     "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            })
            for tc in msg.tool_calls:
                raw_arguments = tc.function.arguments or "{}"
                try:
                    args = json.loads(raw_arguments)
                except json.JSONDecodeError as exc:
                    # Unparseable arguments used to become {}, and the tool ran
                    # anyway: create_booking then "confirmed" a reservation for
                    # guest None. Report the malformed call back to the model
                    # instead of executing it with invented empty arguments.
                    logger.warning("tool %s sent unparseable arguments (%s): %r",
                                   tc.function.name, exc, raw_arguments)
                    trace.event("tool.arguments_invalid", tool=tc.function.name,
                                error=type(exc).__name__, arguments=raw_arguments)
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": f"The arguments for {tc.function.name} were not valid "
                                   "JSON, so nothing ran. Call it again with valid "
                                   "arguments, or ask the caller for the missing details.",
                    })
                    continue
                trace.event("tool.requested", tool=tc.function.name, arguments=args)
                try:
                    with trace.span("tools", tool=tc.function.name):
                        if tc.function.name == "set_language":
                            language = str(args.get("language", "")).lower()
                            try:
                                if not explicit_language_request(
                                        user_text, language, self._proposed_language()):
                                    trace.event(
                                        "router.language_change_rejected",
                                        requestedLanguage=language,
                                        reason="no_explicit_language_name",
                                    )
                                    raise LanguageChangeRejected(language)
                                language_route = self.router.set_language(language)
                                self.current_language = language_route.language
                                self.current_locale = language_route.locale
                                self.messages[0]["content"] = (
                                    f"{SYSTEM_PROMPT}\n\n{today_directive()}\n\n"
                                    f"{self.router.instruction()}"
                                )
                                trace.attributes.update({
                                    "language": language_route.language,
                                    "locale": language_route.locale,
                                })
                                trace.event(
                                    "router.language_changed",
                                    language=language_route.language,
                                    locale=language_route.locale,
                                    changed=language_route.changed,
                                    reason=language_route.reason,
                                )
                                result = {
                                    "result": (
                                        "Response language set to "
                                        f"{LANGUAGES[language_route.language]['name']}."
                                    ),
                                }
                            except LanguageChangeRejected:
                                result = {
                                    "result": (
                                        "Language unchanged: the caller did not name a "
                                        "language. Do NOT call set_language again. Reply in "
                                        "the current language and ask them to say which "
                                        "language they want."
                                    ),
                                }
                            except ValueError:
                                result = {
                                    "result": "Unsupported language. Continue in the "
                                              "current language.",
                                }
                        elif tc.function.name == "search_hotel_knowledge":
                            with trace.span("retrieval", query=args.get("query", "")):
                                result = run_tool(tc.function.name, args)
                        else:
                            result = run_tool(tc.function.name, args)
                except Exception as exc:
                    # trace.span already recorded tools.failed and re-raised, so
                    # the failure is in the trace with its type and message. One
                    # broken tool must not abort the turn: an exception escaping
                    # here reached the caller as silence on the line.
                    logger.exception("tool %s failed", tc.function.name)
                    result = {
                        "result": f"The {tc.function.name} lookup failed "
                                  f"({type(exc).__name__}). Tell the caller you could not "
                                  "retrieve that right now and offer to help another way.",
                    }
                trace.event(
                    "tool.result",
                    tool=tc.function.name,
                    result=result.get("result", ""),
                    sources=result.get("sources", []),
                    action=result.get("action"),
                )
                self.last_sources.extend(result.get("sources", []))
                for offered in result.get("properties", []) or []:
                    if offered.get("name"):
                        self.known_partner_hotels.add(offered["name"])
                if result.get("action"):
                    action = result["action"]
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result["result"],
                })
            # loop again so the model can speak given the tool results
