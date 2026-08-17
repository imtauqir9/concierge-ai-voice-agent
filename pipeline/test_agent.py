"""Tests for the agent brain: intent detection, routing, and the tool loop.

`test_features.py` covers the routing decisions the product depends on most.
These tests cover the rest of the brain: the mock reservations tools behind
`run_tool`, the affirmation/weather/language detectors, and the tool-loop paths
that only appear when a model misbehaves - malformed tool arguments, an
unsupported language code, or a `set_language` call the caller never asked for.
"""

from __future__ import annotations

import os
import unittest
from datetime import date
from unittest.mock import patch

os.environ["PROVIDER"] = "mock"
os.environ.setdefault("TTS_BACKEND", "print")

from agent import (
    Agent,
    _normalize_room_type,
    explicit_language_request,
    is_affirmation,
    is_booking_request,
    language_named_in,
    languages_named_in,
    required_tool_for,
    run_tool,
    today_directive,
)
from providers import MockProvider, _mk_text, _mk_tool
from telemetry import TurnTrace


class ScriptedProvider(MockProvider):
    """Replays a fixed list of model responses, recording what it was sent."""

    def __init__(self, *responses):
        super().__init__()
        self._responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append({"messages": list(messages), "tool_choice": tool_choice})
        return self._responses.pop(0)


class AffirmationTests(unittest.TestCase):
    def test_short_yeses_count_in_any_supported_language(self):
        for text in ("yes", "Sure!", "haan, please", "Claro", "hai", "bilkul"):
            self.assertTrue(is_affirmation(text), text)

    def test_an_affirmation_buried_in_a_sentence_does_not_count(self):
        # Length-capped on purpose: a long turn carries its own intent, so
        # treating it as a bare "yes" would confirm something never asked.
        self.assertFalse(is_affirmation("yes I would like a room for two nights"))

    def test_silence_and_non_answers_are_not_affirmations(self):
        self.assertFalse(is_affirmation(""))
        self.assertFalse(is_affirmation("..."))
        self.assertFalse(is_affirmation("no thanks"))


class LanguageDetectionTests(unittest.TestCase):
    def test_a_language_named_in_its_own_script_is_recognised(self):
        self.assertEqual(language_named_in("اردو میں بات کریں"), "ur")
        self.assertEqual(language_named_in("中文, please"), "zh")

    def test_accented_and_misspelled_names_still_resolve(self):
        self.assertEqual(language_named_in("hablemos en español"), "es")
        self.assertEqual(language_named_in("can you speak Ingles"), "en")

    def test_a_turn_naming_no_language_resolves_to_nothing(self):
        self.assertIsNone(language_named_in("I need a room downtown"))
        self.assertIsNone(language_named_in(""))

    def test_reading_the_whole_menu_names_every_choice(self):
        # The distinction that matters: one proposal can be confirmed with
        # "yes", a menu of eleven cannot.
        named = languages_named_in(
            "I speak English, Spanish, French, German, Italian, Portuguese, "
            "Hindi, Arabic, Chinese, Japanese, and Urdu."
        )
        self.assertEqual(len(named), 11)
        self.assertEqual(languages_named_in("would you like to continue in Urdu?"), {"ur"})
        self.assertEqual(languages_named_in(None), set())

    def test_a_yes_confirms_only_the_language_just_offered(self):
        self.assertTrue(explicit_language_request("yes please", "ur", proposed_language="ur"))
        self.assertFalse(explicit_language_request("yes please", "fr", proposed_language="ur"))
        self.assertFalse(explicit_language_request("yes please", "ur", proposed_language=None))


class WeatherIntentTests(unittest.TestCase):
    def test_a_weather_question_reports_the_city_it_names(self):
        from agent import weather_request_in

        self.assertEqual(weather_request_in("What's the weather in Houston?"), (True, "Houston"))
        self.assertEqual(weather_request_in("forecast for San Francisco"), (True, "San Francisco"))
        self.assertEqual(weather_request_in("weather at Lake Como"), (True, "Lake Como"))

    def test_a_spanish_weather_question_is_detected_but_names_no_city(self):
        # Current behaviour: the city pattern only follows English "in/for/at",
        # so "en Madrid" is missed and the model is left to supply the city.
        from agent import weather_request_in

        self.assertEqual(weather_request_in("¿Cómo está el clima en Madrid?"), (True, None))

    def test_a_weather_question_with_no_destination_names_no_city(self):
        from agent import weather_request_in

        self.assertEqual(weather_request_in("will it rain tomorrow?"), (True, None))

    def test_a_turn_that_is_not_about_weather_is_not_one(self):
        from agent import weather_request_in

        self.assertEqual(weather_request_in("I need a suite for three nights"), (False, None))
        self.assertEqual(weather_request_in(""), (False, None))


class BookingIntentTests(unittest.TestCase):
    def test_guest_counts_dates_and_direct_requests_read_as_booking(self):
        for text in ("a room for two guests", "for three", "August 12 to August 14",
                     "do you have anything available", "quiero reservar dos noches"):
            self.assertTrue(is_booking_request(text), text)

    def test_a_spanish_room_request_is_currently_missed(self):
        # The "necesito una habitaci" pattern ends in \b, which cannot match
        # mid-word, so no spelling of the full phrase reaches it.
        self.assertFalse(is_booking_request("necesito una habitación"))

    def test_a_bare_policy_question_is_not_a_booking_request(self):
        self.assertFalse(is_booking_request("what time is check-in?"))


class ForcedRetrievalTests(unittest.TestCase):
    def test_a_garbled_cancellation_policy_question_still_forces_retrieval(self):
        # Reached only through fuzzy matching: neither word is spelled correctly,
        # so the literal phrase list cannot catch this transcript.
        self.assertEqual(
            required_tool_for("what is your cancelation polizy"),
            "search_hotel_knowledge",
        )

    def test_a_policy_word_without_a_subject_forces_nothing(self):
        self.assertIsNone(required_tool_for("is that your policy on late arrivals"))
        self.assertIsNone(required_tool_for("I would like to book a room"))


class RoomTypeTests(unittest.TestCase):
    def test_spoken_room_descriptions_map_onto_the_room_catalogue(self):
        self.assertEqual(_normalize_room_type("a King room"), "king")
        self.assertEqual(_normalize_room_type("accessible"), "accessible")
        self.assertEqual(_normalize_room_type("double queen"), "family")
        self.assertEqual(_normalize_room_type("queen"), "standard")

    def test_no_preference_and_unknown_descriptions_stay_unset(self):
        self.assertIsNone(_normalize_room_type(None))
        self.assertIsNone(_normalize_room_type("   "))
        self.assertIsNone(_normalize_room_type("penthouse"))


class RunToolTests(unittest.TestCase):
    def test_availability_lists_every_room_that_fits_the_party(self):
        result = run_tool("check_availability",
                          {"check_in": "Aug 12", "check_out": "Aug 14", "guests": 4})
        self.assertIn("Aug 12 to Aug 14", result["result"])
        self.assertIn("Harbor Suite", result["result"])
        self.assertNotIn("Deluxe King", result["result"])  # holds 2

    def test_a_room_type_preference_narrows_the_offer_to_that_room(self):
        result = run_tool("check_availability",
                          {"check_in": "Aug 12", "check_out": "Aug 14",
                           "guests": 2, "room_type": "suite"})
        self.assertIn("Harbor Suite", result["result"])
        self.assertNotIn("Standard Queen", result["result"])

    def test_a_party_too_large_for_any_room_offers_a_transfer(self):
        result = run_tool("check_availability", {"guests": 12})
        self.assertIn("No matching rooms", result["result"])
        self.assertIn("transfer", result["result"])

    def test_a_missing_guest_count_defaults_to_a_single_guest(self):
        self.assertIn("Standard Queen", run_tool("check_availability", {})["result"])

    def test_booking_confirms_with_the_resolved_room_and_contact(self):
        result = run_tool("create_booking", {
            "check_in": "2026-08-12", "check_out": "2026-08-14", "guests": 2,
            "room_type": "a king bed", "guest_name": "Priya Shah",
            "contact": "priya@example.com",
        })
        self.assertIn("Deluxe King", result["result"])
        self.assertIn("Priya Shah", result["result"])
        self.assertIn("priya@example.com", result["result"])

    def test_booking_an_unrecognised_room_type_falls_back_to_standard(self):
        result = run_tool("create_booking", {"room_type": "penthouse", "guests": 1})
        self.assertIn("Standard Queen", result["result"])

    def test_control_tools_carry_the_action_the_voice_loop_acts_on(self):
        self.assertEqual(run_tool("transfer_to_human", {})["action"], "transfer")
        self.assertEqual(run_tool("end_call", {})["action"], "hangup")

    def test_partner_search_and_weather_are_delegated_with_parsed_arguments(self):
        with patch("agent.search_hotels", return_value={"result": "ok"}) as search:
            run_tool("search_partner_hotels", {"city": "Chicago", "check_in": "Aug 12",
                                               "check_out": "Aug 14", "guests": "3",
                                               "max_price": 250})
        search.assert_called_once_with(city="Chicago", check_in="Aug 12", check_out="Aug 14",
                                       guests=3, max_price=250, min_rating=None)

        with patch("agent.destination_weather", return_value={"result": "ok"}) as weather:
            run_tool("get_destination_weather", {"city": "Paris"})
        weather.assert_called_once_with("Paris", 3)  # days defaults, never None

    def test_policy_lookup_is_delegated_to_the_knowledge_base(self):
        with patch("agent.search_hotel_knowledge", return_value={"result": "ok"}) as search:
            run_tool("search_hotel_knowledge", {"query": "pets"})
        search.assert_called_once_with("pets")

    def test_a_tool_the_agent_invented_is_reported_rather_than_crashing(self):
        self.assertEqual(run_tool("order_pizza", {})["result"], "Unknown tool: order_pizza")


class TodayDirectiveTests(unittest.TestCase):
    def test_the_prompt_is_anchored_to_the_current_date_at_call_time(self):
        # Built per call so a long-running worker never freezes yesterday.
        self.assertIn(date.today().isoformat(), today_directive())


class ToolLoopTests(unittest.TestCase):
    def test_malformed_tool_arguments_are_treated_as_no_arguments(self):
        broken = _mk_tool("check_availability", {})
        broken.choices[0].message.tool_calls[0].function.arguments = "{not json"
        provider = ScriptedProvider(broken, _mk_text("Here are the rooms."))
        agent = Agent(provider)
        trace = TurnTrace(session_id="test", turn_id="broken-args")

        reply, action = agent.respond("Do you have a room?", trace=trace)

        self.assertEqual(reply, "Here are the rooms.")
        self.assertIsNone(action)
        requested = next(e for e in trace.events if e["name"] == "tool.requested")
        self.assertEqual(requested["attributes"]["arguments"], {})

    def test_a_language_code_the_router_rejects_leaves_the_session_unchanged(self):
        provider = ScriptedProvider(
            _mk_tool("set_language", {"language": "es"}),
            _mk_text("Sorry, I can only offer the listed languages."),
        )
        agent = Agent(provider)
        # The caller named a supported language, so the guard lets the request
        # through; only the router can still reject the code.
        with patch.object(agent.router, "set_language",
                          side_effect=ValueError("Unsupported language")):
            agent.respond("podemos hablar en español?")

        self.assertEqual(agent.current_language, "en")
        tool_result = next(m for m in agent.messages if m.get("role") == "tool")
        self.assertIn("Unsupported language", tool_result["content"])

    def test_a_language_switch_nobody_asked_for_is_refused_and_traced(self):
        provider = ScriptedProvider(
            _mk_tool("set_language", {"language": "fr"}),
            _mk_text("Happy to help with your booking."),
        )
        agent = Agent(provider)
        trace = TurnTrace(session_id="test", turn_id="unrequested-switch")

        agent.respond("I need a room for two nights", trace=trace)

        self.assertEqual(agent.current_language, "en")
        rejected = next(e for e in trace.events
                        if e["name"] == "router.language_change_rejected")
        self.assertEqual(rejected["attributes"]["reason"], "no_explicit_language_name")

    def test_a_requested_switch_is_applied_to_language_locale_and_prompt(self):
        provider = ScriptedProvider(
            _mk_tool("set_language", {"language": "es"}),
            _mk_text("Claro, continuamos en español."),
        )
        agent = Agent(provider)

        agent.respond("Podemos hablar en español?")

        self.assertEqual((agent.current_language, agent.current_locale), ("es", "es-ES"))
        self.assertIn("Spanish", agent.messages[0]["content"])

    def test_partner_properties_offered_this_call_are_remembered(self):
        # Remembered so a later "what's the cancellation policy there?" is not
        # answered out of our own hotel's policy document.
        offer = _mk_tool("search_partner_hotels", {"city": "Chicago"})
        provider = ScriptedProvider(offer, _mk_text("Two options in Chicago."))
        agent = Agent(provider)
        with patch("agent.search_hotels", return_value={
            "result": "Found 2 hotels.",
            "properties": [{"name": "Lakeside Grand"}, {"name": ""}],
        }):
            agent.respond("Find me a hotel in Chicago")

        self.assertEqual(agent.known_partner_hotels, {"Lakeside Grand"})
        self.assertIsNone(required_tool_for("what is the cancellation policy at Lakeside Grand?",
                                            agent.known_partner_hotels))

    def test_retrieved_sources_are_exposed_for_the_turn(self):
        provider = ScriptedProvider(
            _mk_tool("search_hotel_knowledge", {"query": "parking"}),
            _mk_text("Valet is $45 a night."),
        )
        agent = Agent(provider)

        agent.respond("How much is parking?")

        self.assertEqual(agent.last_sources, ["hotel_policies.md#Parking"])

    def test_a_hangup_action_survives_a_following_text_turn(self):
        # The action is what ends the call, so it must outlive the tool turn
        # that produced it rather than being lost on the way out of the loop.
        provider = ScriptedProvider(_mk_tool("end_call", {}), _mk_text("Goodbye!"))
        agent = Agent(provider)

        reply, action = agent.respond("That's all, thanks")

        self.assertEqual((reply, action), ("Goodbye!", "hangup"))

    def test_the_agent_resolves_a_yes_against_the_language_it_just_offered(self):
        provider = ScriptedProvider(
            _mk_text("Would you like to continue in Urdu?"),
            _mk_tool("set_language", {"language": "ur"}),
            _mk_text("جی بہتر"),
        )
        agent = Agent(provider)
        agent.respond("kya aap urdu bol sakte hain")
        agent.respond("yes please")

        self.assertEqual(agent.current_language, "ur")

    def test_a_reply_with_no_tool_calls_is_recorded_as_the_assistant_turn(self):
        provider = ScriptedProvider(_mk_text("I can only help with hotel bookings."))
        agent = Agent(provider)
        trace = TurnTrace(session_id="test", turn_id="off-topic")

        reply, action = agent.respond("Who won the game last night?", trace=trace)

        self.assertIsNone(action)
        self.assertEqual(agent.messages[-1], {"role": "assistant", "content": reply})
        self.assertEqual(trace.attributes["provider"], "mock")

    def test_an_agent_turn_without_a_trace_still_records_one(self):
        agent = Agent(ScriptedProvider(_mk_text("Hello!")))
        agent.respond("Hi")
        self.assertIsNotNone(agent.last_trace)
        self.assertIn("assistant.response", [e["name"] for e in agent.last_trace.events])

    def test_an_assistant_turn_with_no_content_proposes_no_language(self):
        provider = ScriptedProvider(_mk_text(""), _mk_text("How can I help?"))
        agent = Agent(provider)
        agent.respond("hello?")
        agent.respond("hi again")
        self.assertIsNone(agent._proposed_language())


if __name__ == "__main__":
    unittest.main()
