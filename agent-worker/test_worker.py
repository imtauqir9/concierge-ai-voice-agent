"""
test_worker.py  -  offline regression tests for the room-native agent.

evals/ drives the batched agent against the mock provider, where tool choice is
rule-based. That leaves a real hole: the worker reimplements three behaviours
differently, and prompt edits that evals pass have broken it in practice  -  an
agent that said "transferring you" without calling the tool, a partner-policy
answer taken from our own document, and dates resolved to a year in the past.

These tests cover the seams evals cannot reach. They need no API key, no
network, and no LiveKit server: the tools and hooks are exercised directly.

    python -m unittest -v test_worker.py
"""

from __future__ import annotations

import asyncio
import os
import unittest
from datetime import date

from livekit.agents import llm

import agent_worker


class _Ctx:
    """Stand-in for RunContext. The tools under test never touch it."""
    speech_handle = None


def _tools(agent) -> dict:
    return {getattr(t, "__name__", ""): t for t in agent.tools}


def _run(coro):
    return asyncio.run(coro)


class ToolSurfaceTests(unittest.TestCase):
    def test_worker_exposes_every_tool_the_prompt_promises(self):
        """A prompt naming a tool the agent does not register makes the model
        thrash: it reaches for a hotel finder, finds none, and falls back to
        policy search. This caught exactly that."""
        agent = agent_worker.ConciergeAgent()
        registered = {getattr(t, "__name__", "") for t in agent.tools}
        for promised in ("check_availability", "search_partner_hotels",
                         "search_hotel_knowledge", "set_language",
                         "transfer_to_human", "end_call"):
            with self.subTest(tool=promised):
                self.assertIn(promised, registered)
                self.assertIn(promised, agent.instructions + str(agent_worker.SYSTEM_PROMPT))


class PromptTests(unittest.TestCase):
    def test_instructions_carry_todays_date(self):
        """Without an anchor the model invents a year  -  observed producing a
        date in the past, which a real booking system would reject."""
        agent = agent_worker.ConciergeAgent()
        self.assertIn(date.today().isoformat(), agent.instructions)

    def test_instructions_carry_the_language_route(self):
        agent = agent_worker.ConciergeAgent()
        self.assertIn("English", agent.instructions)


class LanguageSurfaceTests(unittest.TestCase):
    def test_set_language_description_lists_every_supported_language(self):
        """The tool docstring IS what the model reads. When it said "English or
        Spanish" while the router supported ten, the agent told callers it only
        spoke two  -  correct code, wrong advertisement."""
        from router import LANGUAGES
        agent = agent_worker.ConciergeAgent()
        tool = _tools(agent)["set_language"]
        described = (tool.__doc__ or "").lower()
        for code, cfg in LANGUAGES.items():
            with self.subTest(language=code):
                self.assertIn(cfg["name"].lower(), described)

    def test_router_and_tool_enum_agree(self):
        from agent import TOOLS
        from router import LANGUAGES
        enum = next(t["function"]["parameters"]["properties"]["language"]["enum"]
                    for t in TOOLS if t["function"]["name"] == "set_language")
        self.assertEqual(sorted(enum), sorted(LANGUAGES))


class LanguageGuardTests(unittest.TestCase):
    def test_courtesy_word_cannot_switch_the_session(self):
        agent = agent_worker.ConciergeAgent()
        set_language = _tools(agent)["set_language"]
        agent._last_user_text = "Please speak Spanish."
        _run(set_language(_Ctx(), "es"))
        self.assertEqual(agent.current_language, "es")

        agent._last_user_text = "Switch back to English."
        _run(set_language(_Ctx(), "en"))
        self.assertEqual(agent.current_language, "en")

        # The RUNBOOK case: a Spanish courtesy word must not flip it back.
        agent._last_user_text = "¡Gracias!"
        _run(set_language(_Ctx(), "es"))
        self.assertEqual(agent.current_language, "en")

    def test_yes_accepts_a_language_the_agent_just_offered(self):
        """The agent asked "continue in Urdu?" and the caller said "Yes". The
        guard used to reject that as unnamed, so the switch never happened and
        the turn dead-ended  -  a caller confirming a choice got nothing."""
        agent = agent_worker.ConciergeAgent()
        agent._proposed_language = "ur"
        agent._last_user_text = "Yes"
        _run(_tools(agent)["set_language"](_Ctx(), "ur"))
        self.assertEqual(agent.current_language, "ur")

    def test_an_offer_expires_after_one_turn(self):
        """A standing offer accumulated across the whole call, so an unrelated
        "yes, book it" many turns later switched the language by itself."""
        agent = agent_worker.ConciergeAgent()
        agent._proposed_language = "ur"
        ctx = llm.ChatContext.empty()
        _run(agent.on_user_turn_completed(
            ctx, llm.ChatMessage(role="user", content=["From August 12 please"])))
        self.assertIsNone(agent._proposed_language)

        agent._last_user_text = "Yes, book it"
        _run(_tools(agent)["set_language"](_Ctx(), "ur"))
        self.assertEqual(agent.current_language, "en")

    def test_reading_the_menu_is_not_an_offer(self):
        """The menu names every language. Recording one of them as "the language
        just offered" is what let a later "yes" pick one at random."""
        from agent import languages_named_in
        menu = ("I can assist in English, Spanish, French, German, Italian, "
                "Portuguese, Hindi, Arabic, Chinese, Japanese, Urdu.")
        self.assertGreater(len(languages_named_in(menu)), 1)
        self.assertEqual(len(languages_named_in("Would you like to continue in Urdu?")), 1)

    def test_realtime_carries_the_directive_where_the_model_can_see_it(self):
        """The realtime plugin syncs its chat context with
        exclude_instructions=True, which strips every system/developer item
        before it reaches the API. A directive added as a system message was
        therefore built, traced, printed, and then discarded - so a language
        switch on that arm did nothing while every log line said it had worked.
        """
        os.environ["WORKER_ARCHITECTURE"] = "realtime"
        try:
            agent = agent_worker.ConciergeAgent()
            ctx = llm.ChatContext.empty()
            msg = llm.ChatMessage(role="user", content=["Please speak Urdu"])
            _run(agent.on_user_turn_completed(ctx, msg))
            # Carried on the user turn, which the plugin does not filter.
            self.assertTrue(any("set_language" in str(c) for c in msg.content),
                            f"directive missing from the user turn: {msg.content}")
            # And NOT as a system item, which would be dropped.
            self.assertEqual(
                [i for i in ctx.items
                 if getattr(i, "role", None) in ("system", "developer")], [])
        finally:
            os.environ["WORKER_ARCHITECTURE"] = "cascade"

    def test_cascade_still_uses_a_system_message(self):
        """The cascade arm is not filtered and must keep the stronger channel."""
        os.environ["WORKER_ARCHITECTURE"] = "cascade"
        agent = agent_worker.ConciergeAgent()
        ctx = llm.ChatContext.empty()
        msg = llm.ChatMessage(role="user", content=["Please speak Urdu"])
        _run(agent.on_user_turn_completed(ctx, msg))
        system = [i for i in ctx.items if getattr(i, "role", None) == "system"]
        self.assertTrue(system, "cascade lost its system directive")
        self.assertTrue(any("set_language" in str(getattr(i, "content", "")) for i in system))

    def test_the_agents_own_reply_records_the_offer(self):
        """The wiring, not the guard.

        Every other test in this class hand-sets _proposed_language, so the
        suite passed for months while nothing in the worker ever assigned it:
        the field went None -> read-and-cleared -> None, the guard had no offer
        to match, and every "yes" to "continue in Urdu?" was rejected. Drive it
        the way a call does  -  agent replies, caller answers  -  so the missing
        half cannot go missing again.
        """
        agent = agent_worker.ConciergeAgent()
        agent.close_turn("Would you like to continue in Urdu?")
        self.assertEqual(agent._proposed_language, "ur")

        agent._last_user_text = "Yes"
        _run(_tools(agent)["set_language"](_Ctx(), "ur"))
        self.assertEqual(agent.current_language, "ur")

    def test_reading_the_menu_aloud_records_no_offer(self):
        """The end-to-end half of test_reading_the_menu_is_not_an_offer, which
        only ever checked the helper function."""
        agent = agent_worker.ConciergeAgent()
        agent.close_turn("I can assist in English, Spanish, French, German, Italian, "
                         "Portuguese, Hindi, Arabic, Chinese, Japanese, or Urdu.")
        self.assertIsNone(agent._proposed_language)

    def test_bare_yes_cannot_switch_when_nothing_was_offered(self):
        """An affirmation is only ever a confirmation, never an instruction."""
        agent = agent_worker.ConciergeAgent()
        agent._last_user_text = "Yes"
        _run(_tools(agent)["set_language"](_Ctx(), "ur"))
        self.assertEqual(agent.current_language, "en")

    def test_yes_cannot_switch_to_a_different_language_than_offered(self):
        agent = agent_worker.ConciergeAgent()
        agent._proposed_language = "ur"
        agent._last_user_text = "Yes"
        _run(_tools(agent)["set_language"](_Ctx(), "ja"))
        self.assertEqual(agent.current_language, "en")

    def test_language_switch_rebuilds_instructions(self):
        agent = agent_worker.ConciergeAgent()
        agent._last_user_text = "Please speak Spanish."
        _run(_tools(agent)["set_language"](_Ctx(), "es"))
        self.assertIn("Spanish", agent.instructions)


class ForcedRetrievalTests(unittest.TestCase):
    def _turn(self, agent, text):
        ctx = llm.ChatContext.empty()
        _run(agent.on_user_turn_completed(
            ctx, llm.ChatMessage(role="user", content=[text])))
        return any(getattr(i, "role", None) == "system" for i in ctx.items)

    def test_policy_question_forces_retrieval(self):
        agent = agent_worker.ConciergeAgent()
        self.assertTrue(self._turn(agent, "What is the cancellation policy?"))

    def test_booking_request_does_not_force_retrieval(self):
        agent = agent_worker.ConciergeAgent()
        self.assertFalse(self._turn(agent, "I need a room for two guests"))

    def test_partner_property_policy_is_not_forced_into_our_document(self):
        """Forcing happens before the model sees the prompt, so the guardrail
        has to be suppressed here or it can never fire."""
        agent = agent_worker.ConciergeAgent()
        _run(_tools(agent)["search_partner_hotels"](
            _Ctx(), "Chicago", "2026-08-12", "2026-08-14", 2))
        self.assertTrue(agent._partner_hotels)
        self.assertFalse(self._turn(
            agent, "What is the cancellation policy at Wicker Park Lodge?"))
        # Our own policy question is unaffected by having partners on offer.
        self.assertTrue(self._turn(agent, "What is the cancellation policy?"))


class PartnerSearchTests(unittest.TestCase):
    def test_search_returns_partner_properties_and_records_them(self):
        agent = agent_worker.ConciergeAgent()
        result = _run(_tools(agent)["search_partner_hotels"](
            _Ctx(), "Chicago", "2026-08-12", "2026-08-14", 2))
        self.assertIn("Wicker Park Lodge", result)
        self.assertIn("Wicker Park Lodge", agent._partner_hotels)

    def test_budget_filter_is_applied(self):
        agent = agent_worker.ConciergeAgent()
        result = _run(_tools(agent)["search_partner_hotels"](
            _Ctx(), "San Francisco", "2026-08-12", "2026-08-14", 2, 200))
        self.assertNotIn("Nob Hill Grand", result)   # $342
        self.assertIn("Market Street Suites", result)  # $149


class GroundingTests(unittest.TestCase):
    def test_knowledge_tool_records_its_sources(self):
        agent = agent_worker.ConciergeAgent()
        _run(_tools(agent)["search_hotel_knowledge"](_Ctx(), "cancellation policy"))
        self.assertIn("hotel_policies.md#Cancellation", agent.last_sources)


class TelemetryTests(unittest.TestCase):
    def test_turn_writes_a_trace_with_stage_timings(self):
        agent = agent_worker.ConciergeAgent()
        ctx = llm.ChatContext.empty()
        _run(agent.on_user_turn_completed(
            ctx, llm.ChatMessage(role="user", content=["What is the cancellation policy?"])))
        _run(_tools(agent)["search_hotel_knowledge"](_Ctx(), "cancellation policy"))
        trace = agent._trace
        self.assertIsNotNone(trace)
        record = trace.to_dict()
        self.assertIn("retrieval", record["timings"])
        self.assertEqual(record["attributes"]["architecture"],
                         os.getenv("WORKER_ARCHITECTURE", "cascade").lower())
        names = [e["name"] for e in record["events"]]
        self.assertIn("tool.requested", names)
        self.assertIn("tool.result", names)

    def test_close_turn_clears_the_open_trace(self):
        agent = agent_worker.ConciergeAgent()
        ctx = llm.ChatContext.empty()
        _run(agent.on_user_turn_completed(
            ctx, llm.ChatMessage(role="user", content=["Hello"])))
        agent.close_turn("Hi, how can I help?")
        self.assertIsNone(agent._trace)


class TranscriberTests(unittest.TestCase):
    """The transcriber's CAPABILITIES, not its output.

    Nothing here needs a key or a network call, and nothing here was checked
    before - which is how the worker shipped a batch transcriber into a session
    whose barge-in and language handling both silently depend on a streaming
    one. Both assertions below are one line and both would have failed loudly.
    """

    def test_transcriber_streams_with_interim_results(self):
        """Barge-in is gated on the interim transcript.

        AgentActivity._interrupt_by_audio_activity reads the in-flight
        transcript whenever min_words > 0, so a transcriber that only ever
        emits finals leaves it empty for the whole reply and the agent cannot
        be interrupted at all. The previous configuration was exactly that, and
        it looked correct in the source: the interruption block said min_words
        1, min_duration 0.35, resume on false positives. Every one of those
        settings was live. None of them could fire.
        """
        transcriber = agent_worker._stt()
        self.assertTrue(transcriber.capabilities.streaming,
                        "transcriber does not stream: barge-in cannot work")
        self.assertTrue(transcriber.capabilities.interim_results,
                        "transcriber emits no interim results: min_words can never "
                        "be satisfied and the agent is uninterruptible")

    def test_transcriber_is_not_pinned_to_english(self):
        """The plugin's own default is language="en".

        Passing neither language nor detect_language does not mean "detect" -
        it means English, on every turn, in an agent that offers eleven. A
        caller who asked for Urdu got Urdu replies to English-forced
        transcripts of what they had said.
        """
        transcriber = agent_worker._stt()
        members = getattr(transcriber, "concierge_transcribers", [transcriber])
        languages = members[0]._opts.languages
        self.assertNotEqual(list(languages), ["en"],
                            "primary transcriber is pinned to English")
        for code in agent_worker.LANGUAGE_CODES:
            with self.subTest(language=code):
                self.assertIn(code, languages)

    def test_min_words_is_dropped_when_nothing_can_transcribe_a_word(self):
        """WORKER_STT=local wraps faster-whisper in a StreamAdapter, which has
        no interim results either. The threshold has to follow the transcriber,
        not the deployment we happened to test."""
        self.assertEqual(agent_worker._interruption_min_words(interim=True), 1)
        self.assertEqual(agent_worker._interruption_min_words(interim=False), 0)


class TurnSurvivalTests(unittest.TestCase):
    """A raise in on_user_turn_completed costs the caller their turn.

    AgentActivity catches it, logs to its own logger, and returns WITHOUT
    generating a reply - no error event, nothing on the console, session still
    alive. The caller speaks and hears nothing back. That is indistinguishable
    from a freeze, and it is reachable from a typo in a trace attribute.
    """

    def test_a_broken_router_still_leaves_the_caller_a_turn(self):
        agent = agent_worker.ConciergeAgent()
        ctx = llm.ChatContext.empty()
        original = agent_worker.required_tool_for
        agent_worker.required_tool_for = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("routing exploded"))
        try:
            _run(agent.on_user_turn_completed(
                ctx, llm.ChatMessage(role="user", content=["Do you allow pets?"])))
        finally:
            agent_worker.required_tool_for = original
        # The hook returned instead of raising, so the SDK goes on to generate
        # a reply, and the transcript is still there for the language guard.
        self.assertEqual(agent._last_user_text, "Do you allow pets?")

    def test_a_broken_trace_still_leaves_the_caller_a_turn(self):
        agent = agent_worker.ConciergeAgent()
        ctx = llm.ChatContext.empty()
        original = agent_worker.TurnTrace
        agent_worker.TurnTrace = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("telemetry exploded"))
        try:
            _run(agent.on_user_turn_completed(
                ctx, llm.ChatMessage(role="user", content=["Please speak Urdu"])))
        finally:
            agent_worker.TurnTrace = original
        self.assertIsNone(agent._trace)
        # Routing still ran: telemetry failing must not cost the language switch.
        system = [i for i in ctx.items if getattr(i, "role", None) == "system"]
        self.assertTrue(any("set_language" in str(getattr(i, "content", ""))
                            for i in system),
                        "a failed trace swallowed the forced language switch")

    def test_close_turn_survives_an_unwritable_telemetry_path(self):
        agent = agent_worker.ConciergeAgent()
        ctx = llm.ChatContext.empty()
        _run(agent.on_user_turn_completed(
            ctx, llm.ChatMessage(role="user", content=["Hello"])))
        previous = os.environ.get("TELEMETRY_JSONL")
        # A directory that cannot be created, on either platform.
        os.environ["TELEMETRY_JSONL"] = os.path.join(__file__, "nope", "turns.jsonl")
        try:
            agent.close_turn("Would you like to continue in Urdu?")
        finally:
            if previous is None:
                os.environ.pop("TELEMETRY_JSONL", None)
            else:
                os.environ["TELEMETRY_JSONL"] = previous
        self.assertIsNone(agent._trace)
        # The offer is recorded before the write, so losing the trace does not
        # lose the caller's next "yes".
        self.assertEqual(agent._proposed_language, "ur")


if __name__ == "__main__":
    unittest.main()
