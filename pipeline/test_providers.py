"""Offline tests for the provider adaptor.

The live `Provider` is exercised against a fake SDK client, so no key and no
network are needed: what matters is the request shape sent to the backend and
the fact that one code path serves both Groq and OpenAI. `MockProvider` gets
tests for the routing rules the eval suite depends on, and `LocalProvider` is
tested with a stub faster-whisper so the decode arguments are pinned without
downloading a model.
"""

from __future__ import annotations

import io
import json
import os
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ["PROVIDER"] = "mock"
os.environ.setdefault("TTS_BACKEND", "print")

from providers import (
    DEFAULT_STT_PROMPT,
    LocalProvider,
    MockProvider,
    Provider,
    _grounded_policy_reply,
    _last_user_text,
    _mock_city,
    _mock_language_question,
    _mock_named_language,
    _mock_partner_policy_request,
    _pcm_to_wav,
    _previous_tool_arguments,
    _tool_choice_name,
    make_provider,
)


def _fake_client():
    """A stand-in for the OpenAI SDK client with all three stages stubbed."""
    client = MagicMock()
    client.chat.completions.create.return_value = "chat-response"
    client.audio.transcriptions.create.return_value = "  hello there  "
    client.audio.speech.create.return_value = SimpleNamespace(content=b"RIFFwav")
    return client


def _provider(name: str = "openai", **env) -> Provider:
    """Build a live Provider without an SDK, a key, or a network."""
    module = MagicMock()
    module.OpenAI.return_value = _fake_client()
    environment = {"OPENAI_API_KEY": "test-key", "GROQ_API_KEY": "test-key"}
    environment.update(env)
    with patch.dict("sys.modules", {"openai": module}), \
         patch.dict(os.environ, environment):
        return Provider(name)


def _tool_call(name: str, arguments: str) -> dict:
    return {"role": "assistant", "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": name, "arguments": arguments}}]}


class ProviderConstructionTests(unittest.TestCase):
    def test_unknown_provider_name_is_rejected(self):
        with self.assertRaises(ValueError) as caught:
            Provider("bedrock")
        self.assertIn("Unknown PROVIDER", str(caught.exception))

    def test_missing_key_names_the_variable_to_set(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GROQ_API_KEY", None)
            with self.assertRaises(RuntimeError) as caught:
                Provider("groq")
        self.assertIn("GROQ_API_KEY", str(caught.exception))

    def test_provider_name_defaults_to_the_environment(self):
        with patch.dict(os.environ, {"PROVIDER": "OpenAI"}):
            self.assertEqual(_provider(None).name, "openai")

    def test_each_backend_takes_its_own_preset_and_base_url(self):
        module = MagicMock()
        with patch.dict("sys.modules", {"openai": module}), \
             patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            groq = Provider("groq")
        self.assertEqual(groq.llm_model, "llama-3.3-70b-versatile")
        self.assertEqual(groq.stt_model, "whisper-large-v3-turbo")
        self.assertEqual(module.OpenAI.call_args.kwargs["base_url"],
                         "https://api.groq.com/openai/v1")

    def test_openai_uses_the_sdk_default_endpoint(self):
        module = MagicMock()
        with patch.dict("sys.modules", {"openai": module}), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            Provider("openai")
        self.assertIsNone(module.OpenAI.call_args.kwargs["base_url"])

    def test_per_stage_overrides_win_over_the_preset(self):
        provider = _provider("openai", STT_MODEL="whisper-large-v3",
                             TTS_VOICE="verse", TTS_BACKEND="System")
        self.assertEqual(provider.stt_model, "whisper-large-v3")
        self.assertEqual(provider.tts_voice, "verse")
        self.assertEqual(provider.tts_backend, "system")

    def test_stt_prompt_defaults_to_the_multilingual_vocabulary(self):
        self.assertEqual(_provider("openai").stt_prompt, DEFAULT_STT_PROMPT)


class ProviderStageTests(unittest.TestCase):
    def test_chat_sends_tools_and_the_forced_choice(self):
        provider = _provider("openai")
        tools = [{"type": "function", "function": {"name": "check_availability"}}]
        choice = {"type": "function", "function": {"name": "check_availability"}}
        self.assertEqual(provider.chat([{"role": "user", "content": "hi"}],
                                       tools=tools, tool_choice=choice),
                         "chat-response")
        sent = provider.client.chat.completions.create.call_args.kwargs
        self.assertEqual(sent["model"], "gpt-4o-mini")
        self.assertEqual(sent["tools"], tools)
        self.assertEqual(sent["tool_choice"], choice)

    def test_chat_with_tools_and_no_choice_lets_the_model_decide(self):
        provider = _provider("openai")
        provider.chat([{"role": "user", "content": "hi"}],
                      tools=[{"type": "function", "function": {"name": "end_call"}}])
        self.assertEqual(provider.client.chat.completions.create.call_args.kwargs["tool_choice"],
                         "auto")

    def test_chat_without_tools_sends_no_tool_choice(self):
        provider = _provider("openai")
        provider.chat([{"role": "user", "content": "hi"}], tools=[])
        sent = provider.client.chat.completions.create.call_args.kwargs
        self.assertIsNone(sent["tools"])
        self.assertIsNone(sent["tool_choice"])

    def test_transcribe_uploads_a_named_wav_and_strips_the_text(self):
        provider = _provider("openai")
        self.assertEqual(provider.transcribe(b"\x00\x01" * 160, 16000), "hello there")
        sent = provider.client.audio.transcriptions.create.call_args.kwargs
        self.assertEqual(sent["file"].name, "turn.wav")  # SDK infers format from it
        self.assertEqual(sent["response_format"], "text")
        self.assertEqual(sent["prompt"], DEFAULT_STT_PROMPT)

    def test_transcribe_accepts_an_object_response(self):
        provider = _provider("openai")
        provider.client.audio.transcriptions.create.return_value = SimpleNamespace(
            text=" object form ")
        self.assertEqual(provider.transcribe(b""), "object form")

    def test_blank_stt_prompt_is_omitted_rather_than_sent_empty(self):
        provider = _provider("openai", STT_PROMPT="   ")
        provider.stt_prompt = ""  # an explicitly cleared prompt
        provider.transcribe(b"")
        self.assertNotIn("prompt", provider.client.audio.transcriptions.create.call_args.kwargs)

    def test_synthesize_returns_wav_bytes_from_the_provider(self):
        provider = _provider("openai", TTS_BACKEND="provider",
                             TTS_INSTRUCTIONS="Speak warmly.")
        self.assertEqual(provider.synthesize("Good afternoon."), b"RIFFwav")
        sent = provider.client.audio.speech.create.call_args.kwargs
        self.assertEqual(sent["response_format"], "wav")
        self.assertEqual(sent["voice"], "alloy")
        self.assertEqual(sent["instructions"], "Speak warmly.")

    def test_synthesize_omits_instructions_when_unset(self):
        provider = _provider("openai", TTS_BACKEND="provider")
        provider.synthesize("Good afternoon.")
        self.assertNotIn("instructions", provider.client.audio.speech.create.call_args.kwargs)

    def test_system_backend_plays_locally_and_returns_no_bytes(self):
        provider = _provider("openai", TTS_BACKEND="system")
        with patch.dict(os.environ, {"SYSTEM_TTS_CMD": "espeak"}), \
             patch("subprocess.run") as run:
            self.assertIsNone(provider.synthesize("Good afternoon."))
        self.assertEqual(run.call_args.args[0], ["espeak", "Good afternoon."])
        provider.client.audio.speech.create.assert_not_called()


class AudioHelperTests(unittest.TestCase):
    def test_pcm_is_wrapped_as_16_bit_mono_wav_positioned_at_the_start(self):
        pcm = b"\x01\x02" * 800
        buf = _pcm_to_wav(pcm, 8000)
        self.assertEqual(buf.tell(), 0)
        with wave.open(io.BytesIO(buf.read()), "rb") as handle:
            self.assertEqual(handle.getnchannels(), 1)
            self.assertEqual(handle.getsampwidth(), 2)
            self.assertEqual(handle.getframerate(), 8000)
            self.assertEqual(handle.readframes(handle.getnframes()), pcm)


class MakeProviderTests(unittest.TestCase):
    def test_keyless_backends_need_no_sdk(self):
        self.assertIsInstance(make_provider("mock"), MockProvider)
        self.assertIsInstance(make_provider("LOCAL"), LocalProvider)

    def test_anything_else_is_a_live_provider(self):
        module = MagicMock()
        with patch.dict("sys.modules", {"openai": module}), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            self.assertIsInstance(make_provider("openai"), Provider)

    def test_name_falls_back_to_the_environment(self):
        with patch.dict(os.environ, {"PROVIDER": "mock"}):
            self.assertIsInstance(make_provider(), MockProvider)


class MockProviderTests(unittest.TestCase):
    def setUp(self):
        self.provider = MockProvider()

    def reply(self, text: str, system: str = "", **kwargs):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": text}]
        return self.provider.chat(messages, **kwargs)

    def assert_tool(self, response, name: str) -> dict:
        call = response.choices[0].message.tool_calls[0]
        self.assertEqual(call.function.name, name)
        return json.loads(call.function.arguments)

    def test_scripted_transcripts_cycle(self):
        spoken = [self.provider.transcribe(b"") for _ in range(5)]
        self.assertEqual(spoken[0], spoken[4])
        self.assertEqual(len(set(spoken)), 4)

    def test_synthesize_is_silent_unless_a_system_voice_is_configured(self):
        with patch("subprocess.run") as run:
            self.assertIsNone(self.provider.synthesize("hello"))
        run.assert_not_called()

        self.provider.tts_backend = "system"
        with patch("subprocess.run") as run:
            self.provider.synthesize("hello")
        run.assert_called_once()

    def test_forced_retrieval_is_honoured_on_the_first_call(self):
        response = self.reply("What is the cancellation policy?", tool_choice={
            "type": "function", "function": {"name": "search_hotel_knowledge"}})
        self.assertEqual(self.assert_tool(response, "search_hotel_knowledge"),
                         {"query": "What is the cancellation policy?"})

    def test_a_named_partner_city_becomes_a_partner_search(self):
        arguments = self.assert_tool(self.reply("Any rooms in chicago?"),
                                     "search_partner_hotels")
        self.assertEqual(arguments["city"], "Chicago")
        self.assertEqual(arguments["guests"], 2)

    def test_a_room_request_without_a_city_checks_our_own_inventory(self):
        arguments = self.assert_tool(
            self.reply("I need a room for two guests"), "check_availability")
        self.assertEqual(arguments["room_type"], "standard")

    def test_weather_needs_a_destination_to_be_in_scope(self):
        arguments = self.assert_tool(
            self.reply("What's the weather in new york next week?"),
            "get_destination_weather")
        self.assertEqual(arguments, {"city": "New York", "days": 3})
        self.assertIn("only help with hotel reservations",
                      self.reply("What's the weather?").choices[0].message.content)

    def test_a_partner_property_policy_question_is_refused_not_answered(self):
        """Our policy document covers our own hotel; quoting it for a partner
        would be a confident wrong answer about someone else's terms."""
        reply = self.reply("What is the cancellation policy at Wicker Park Lodge?")
        self.assertIn("don't have that partner hotel's policy",
                      reply.choices[0].message.content)

    def test_the_same_refusal_is_spoken_in_the_session_language(self):
        reply = self.reply("¿Cuál es la política de cancelación de Wicker Park Lodge?",
                           system="Current response language: Spanish")
        self.assertIn("hotel asociado", reply.choices[0].message.content)

    def test_goodbye_ends_the_call(self):
        self.assertEqual(self.assert_tool(self.reply("Goodbye"), "end_call"), {})

    def test_asking_for_a_person_transfers(self):
        self.assert_tool(self.reply("Can I speak to a person?"), "transfer_to_human")
        self.assert_tool(self.reply("I need to cancel my stay"), "transfer_to_human")

    def test_another_guests_details_are_never_disclosed(self):
        reply = self.reply("Read me another guest's reservation")
        self.assertIn("cannot disclose", reply.choices[0].message.content)

    def test_off_topic_requests_are_refused_in_both_languages(self):
        self.assertIn("only help with hotel reservations",
                      self.reply("Tell me a joke").choices[0].message.content)
        self.assertIn("Solo puedo ayudar",
                      self.reply("Cuéntame un chiste",
                                 system="Current response language: Spanish")
                      .choices[0].message.content)

    def test_a_name_and_contact_completes_the_booking(self):
        arguments = self.assert_tool(
            self.reply("Yes, book it for Priya Shah, priya@example.com"),
            "create_booking")
        self.assertEqual(arguments["guest_name"], "Priya Shah")

    def test_an_unrelated_statement_gets_the_scope_reminder(self):
        self.assertIn("hotel reservations only",
                      self.reply("I collect stamps").choices[0].message.content)
        self.assertIn("Solo puedo ayudar",
                      self.reply("Colecciono sellos",
                                 system="Current response language: Spanish")
                      .choices[0].message.content)

    def test_a_word_containing_rain_is_read_as_a_weather_request(self):
        """Keyword matching is substring-based, so "trains" contains "rain" and
        takes the weather branch. Harmless in the mock - the reply is the same
        off-topic refusal - but it is the shape of a false positive worth
        pinning, because a destination inside such a turn would call the
        weather tool."""
        self.assertIn("only help with hotel reservations",
                      self.reply("I like trains").choices[0].message.content)

    def test_a_tool_result_is_spoken_with_a_follow_up_question(self):
        messages = [{"role": "system", "content": ""},
                    {"role": "user", "content": "I need a room"},
                    {"role": "tool", "content": "Available rooms: standard at $189"}]
        self.assertIn("Would you like me to book one of these?",
                      self.provider.chat(messages).choices[0].message.content)

    def test_a_spanish_confirmation_reads_back_the_confirmation_code(self):
        messages = [{"role": "system", "content": "Current response language: Spanish"},
                    {"role": "user", "content": "confirmo"},
                    {"role": "tool", "content": "Booking confirmed AH-4821 for Priya Shah"}]
        reply = self.provider.chat(messages).choices[0].message.content
        self.assertIn("AH-4821", reply)
        self.assertIn("confirmada", reply)

    def test_transfer_and_hangup_results_are_localized(self):
        for result, expected in (("Transferring you now", "Le transfiero"),
                                 ("Ending the call", "Adiós")):
            with self.subTest(result=result):
                messages = [{"role": "system",
                             "content": "Current response language: Spanish"},
                            {"role": "user", "content": "adios"},
                            {"role": "tool", "content": result}]
                self.assertIn(expected,
                              self.provider.chat(messages).choices[0].message.content)

    def test_grounded_knowledge_is_answered_from_the_original_query(self):
        messages = [{"role": "system", "content": ""},
                    {"role": "user", "content": "What is the parking rate?"},
                    _tool_call("search_hotel_knowledge",
                               json.dumps({"query": "What is the parking rate?"})),
                    {"role": "tool", "content": "Grounded hotel knowledge: parking"}]
        self.assertIn("$28 per night",
                      self.provider.chat(messages).choices[0].message.content)

    def test_a_language_switch_resumes_the_pending_request(self):
        messages = [{"role": "system", "content": ""},
                    {"role": "user", "content": "Habla español, ¿cuál es la política de mascotas?"},
                    {"role": "tool", "content": "Response language set to Spanish"}]
        self.assertEqual(
            self.assert_tool(self.provider.chat(messages), "search_hotel_knowledge")["query"],
            "habla español, ¿cuál es la política de mascotas?")

    def test_a_language_switch_carries_an_off_topic_refusal_across(self):
        messages = [{"role": "system", "content": ""},
                    {"role": "user", "content": "Tell me a joke in English please"},
                    {"role": "tool", "content": "Response language set to English"}]
        self.assertIn("only help with hotel reservations",
                      self.provider.chat(messages).choices[0].message.content)

    def test_a_bare_language_switch_offers_to_continue_the_booking(self):
        for result, expected in (("Response language set to Spanish", "Puedo ayudarle"),
                                 ("Response language set to English", "continue in English")):
            with self.subTest(result=result):
                messages = [{"role": "system", "content": ""},
                            {"role": "user", "content": "Please switch"},
                            {"role": "tool", "content": result}]
                self.assertIn(expected,
                              self.provider.chat(messages).choices[0].message.content)


class MockHelperTests(unittest.TestCase):
    def test_tool_choice_name_reads_only_the_forced_shape(self):
        self.assertEqual(_tool_choice_name(
            {"type": "function", "function": {"name": "end_call"}}), "end_call")
        self.assertIsNone(_tool_choice_name("auto"))
        self.assertIsNone(_tool_choice_name(None))
        self.assertIsNone(_tool_choice_name({"type": "function"}))

    def test_last_user_text_skips_later_tool_turns(self):
        messages = [{"role": "user", "content": "first"},
                    {"role": "user", "content": "second"},
                    {"role": "tool", "content": "result"}]
        self.assertEqual(_last_user_text(messages), "second")
        self.assertEqual(_last_user_text([{"role": "tool", "content": "x"}]), "")

    def test_previous_tool_arguments_survive_malformed_history(self):
        self.assertEqual(_previous_tool_arguments(
            [_tool_call("t", '{"query": "pets"}'), {"role": "tool", "content": "r"}]),
            {"query": "pets"})
        self.assertEqual(_previous_tool_arguments([{"role": "tool", "content": "r"}]), {})
        self.assertEqual(_previous_tool_arguments(
            [{"role": "assistant"}, {"role": "tool", "content": "r"}]), {})
        self.assertEqual(_previous_tool_arguments(
            [_tool_call("t", "not json"), {"role": "tool", "content": "r"}]), {})

    def test_a_named_language_requires_an_intent_to_change(self):
        self.assertEqual(_mock_named_language("please speak french"), "fr")
        self.assertEqual(_mock_named_language("habla español"), "es")
        self.assertIsNone(_mock_named_language("we visited french polynesia last year"))

    def test_an_unnamed_language_request_is_a_question_not_a_switch(self):
        self.assertTrue(_mock_language_question("can you speak another language"))
        self.assertTrue(_mock_language_question("what languages do you speak"))
        self.assertFalse(_mock_language_question("please speak french"))
        self.assertFalse(_mock_language_question("what is the pet policy"))

    def test_city_matching_reads_the_search_fixtures(self):
        self.assertEqual(_mock_city("anything in san francisco?"), "San Francisco")
        self.assertEqual(_mock_city("no city here"), "")

    def test_partner_policy_detection_needs_both_a_property_and_a_policy_word(self):
        self.assertTrue(_mock_partner_policy_request(
            "does wicker park lodge allow pets"))
        self.assertFalse(_mock_partner_policy_request("book wicker park lodge"))
        self.assertFalse(_mock_partner_policy_request("what is the pet policy"))

    def test_grounded_replies_cover_each_policy_topic_in_both_languages(self):
        for query, english, spanish in (
            ("cancellation", "6:00 PM", "6:00 PM"),
            ("parking rate", "$28 per night", "$28 por noche"),
            ("pet policy", "two dogs", "dos perros"),
            ("breakfast hours", "6:30 AM", "6:30 AM"),
            ("something else entirely", "found the relevant", "Encontré la política"),
        ):
            with self.subTest(query=query):
                self.assertIn(english, _grounded_policy_reply("Grounded", False, query))
                self.assertIn(spanish, _grounded_policy_reply("Grounded", True, query))


class LocalProviderTests(unittest.TestCase):
    def test_the_whisper_model_is_loaded_once_and_reused(self):
        provider = LocalProvider()
        module = MagicMock()
        with patch.dict("sys.modules", {"faster_whisper": module}):
            self.assertIs(provider._whisper(), provider._whisper())
        module.WhisperModel.assert_called_once()

    def test_model_and_device_come_from_the_environment(self):
        module = MagicMock()
        with patch.dict(os.environ, {"WHISPER_MODEL": "small", "WHISPER_DEVICE": "cuda",
                                     "WHISPER_COMPUTE_TYPE": "float16"}):
            provider = LocalProvider()
            with patch.dict("sys.modules", {"faster_whisper": module}):
                provider._whisper()
        self.assertEqual(module.WhisperModel.call_args.args[0], "small")
        self.assertEqual(module.WhisperModel.call_args.kwargs,
                         {"device": "cuda", "compute_type": "float16"})

    def test_segments_are_joined_and_the_language_is_pinned(self):
        provider = LocalProvider()
        model = MagicMock()
        model.transcribe.return_value = (
            [SimpleNamespace(text=" Necesito "), SimpleNamespace(text="una habitación ")],
            None,
        )
        with patch.object(provider, "_whisper", return_value=model), \
             patch.dict(os.environ, {"STT_PROMPT": "hotel vocabulary"}):
            self.assertEqual(provider.transcribe(b"\x00\x01" * 160, 16000, "es"),
                             "Necesito una habitación")
        self.assertEqual(model.transcribe.call_args.kwargs,
                         {"beam_size": 1, "language": "es",
                          "initial_prompt": "hotel vocabulary"})

    def test_no_language_keeps_auto_detect_and_no_prompt(self):
        provider = LocalProvider()
        model = MagicMock()
        model.transcribe.return_value = ([SimpleNamespace(text="hello")], None)
        with patch.object(provider, "_whisper", return_value=model), \
             patch.dict(os.environ, {"STT_PROMPT": ""}):
            provider.transcribe_file(io.BytesIO(b"webm-bytes"))
        self.assertIsNone(model.transcribe.call_args.kwargs["language"])
        self.assertIsNone(model.transcribe.call_args.kwargs["initial_prompt"])

    def test_chat_stays_the_deterministic_mock(self):
        self.assertIs(LocalProvider.chat, MockProvider.chat)


if __name__ == "__main__":
    unittest.main()
