"""Tests for the batched turn loop.

The loop's audio dependencies (`sounddevice`, `webrtcvad`) are imported lazily
so `--text` mode needs none of them; the capture tests inject stubs into
`sys.modules` for the same reason, and no test opens a microphone, a speaker, or
a network connection.
"""

from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

os.environ["PROVIDER"] = "mock"
os.environ.setdefault("TTS_BACKEND", "print")

import voice_loop
from providers import MockProvider
from telemetry import TurnTrace
from voice_loop import main, play_wav_bytes, record_utterance, run, speak


class _ScriptedProvider(MockProvider):
    """MockProvider that records what it was asked to speak."""

    def __init__(self, transcripts: list[str] | None = None):
        super().__init__()
        self.spoken: list[str] = []
        self.transcripts = list(transcripts or [])
        self.transcribe_calls: list[tuple] = []

    def synthesize(self, text: str) -> bytes | None:
        self.spoken.append(text)
        return None

    def transcribe(self, pcm_int16: bytes, sample_rate: int = 16000, **kwargs) -> str:
        self.transcribe_calls.append((pcm_int16, sample_rate, kwargs))
        return self.transcripts.pop(0) if self.transcripts else "Goodbye"


def _run_text_mode(turns: list[str], provider=None):
    """Drive the loop in --text mode over a scripted caller, returning stdout."""
    provider = provider or _ScriptedProvider()
    buffer = io.StringIO()
    with patch("voice_loop.make_provider", return_value=provider), \
         patch("builtins.input", side_effect=turns), \
         redirect_stdout(buffer):
        run(text_mode=True)
    return provider, buffer.getvalue()


class SpeakTests(unittest.TestCase):
    def test_provider_handled_playback_needs_no_local_player(self):
        provider = _ScriptedProvider()
        with patch("voice_loop.play_wav_bytes") as play, redirect_stdout(io.StringIO()):
            speak(provider, "Good afternoon.")
        play.assert_not_called()
        self.assertEqual(provider.spoken, ["Good afternoon."])

    def test_returned_audio_is_played_locally(self):
        provider = SimpleNamespace(synthesize=lambda text: b"RIFFwav")
        with patch("voice_loop.play_wav_bytes") as play, redirect_stdout(io.StringIO()):
            speak(provider, "Good afternoon.")
        play.assert_called_once_with(b"RIFFwav")

    def test_wav_bytes_are_handed_to_the_configured_player(self):
        with patch.dict(os.environ, {"AUDIO_PLAYER_CMD": "aplay"}), \
             patch("subprocess.run") as run_command:
            play_wav_bytes(b"RIFFwav")
        command = run_command.call_args.args[0]
        self.assertEqual(command[0], "aplay")
        self.assertTrue(command[1].endswith(".wav"))


class TextModeLoopTests(unittest.TestCase):
    def test_the_call_opens_with_a_greeting_before_any_caller_turn(self):
        provider, printed = _run_text_mode(["Goodbye"])
        self.assertEqual(provider.spoken[0],
                         "Thanks for calling Concierge AI reservations. How can I help?")
        self.assertIn("Call started.", printed)
        self.assertIn(f"Provider: mock | LLM: {provider.llm_model}", printed)

    def test_a_hangup_ends_the_call_with_a_sip_bye(self):
        _, printed = _run_text_mode(["Goodbye"])
        self.assertIn("[call ended: SIP BYE]", printed)

    def test_a_transfer_ends_the_call_with_a_sip_refer(self):
        _, printed = _run_text_mode(["Can I speak to a person?"])
        self.assertIn("SIP REFER to front-desk", printed)

    def test_blank_turns_are_skipped_without_calling_the_model(self):
        provider, printed = _run_text_mode(["", "   ", "Goodbye"])
        self.assertEqual(len(provider.spoken), 2)  # greeting plus one reply
        self.assertIn("[call ended: SIP BYE]", printed)

    def test_a_hung_up_caller_ends_the_loop_cleanly(self):
        for interruption in (EOFError, KeyboardInterrupt):
            with self.subTest(interruption=interruption):
                provider = _ScriptedProvider()
                buffer = io.StringIO()
                with patch("voice_loop.make_provider", return_value=provider), \
                     patch("builtins.input", side_effect=interruption), \
                     redirect_stdout(buffer):
                    run(text_mode=True)
                self.assertIn("[caller hung up: SIP BYE]", buffer.getvalue())

    def test_each_turn_prints_telemetry_and_is_written_once(self):
        with patch("voice_loop.write_trace") as write:
            _, printed = _run_text_mode(["What is the pet policy?", "Goodbye"])
        self.assertEqual(write.call_count, 2)
        self.assertIn("turn telemetry", printed)
        payload = write.call_args.args[0]
        self.assertEqual(payload["attributes"]["action"], "hangup")
        self.assertIn("input.text", [event["name"] for event in payload["events"]])

    def test_retrieval_sources_are_attached_to_the_turn(self):
        with patch("voice_loop.write_trace") as write:
            _run_text_mode(["What is the cancellation policy?", "Goodbye"])
        payload = write.call_args_list[0].args[0]
        self.assertEqual(payload["attributes"]["sources"],
                         ["hotel_policies.md#Cancellation"])

    def test_turns_share_one_session_id(self):
        with patch("voice_loop.write_trace") as write:
            _run_text_mode(["What is the pet policy?", "Goodbye"])
        sessions = {c.args[0]["sessionId"] for c in write.call_args_list}
        self.assertEqual(len(sessions), 1)
        self.assertTrue(sessions.pop().startswith("cli-"))


class TtsLabelTests(unittest.TestCase):
    def _label(self, **attributes) -> dict:
        provider = _ScriptedProvider()
        for key, value in attributes.items():
            setattr(provider, key, value)
        with patch("voice_loop.write_trace") as write:
            _run_text_mode(["Goodbye"], provider=provider)
        payload = write.call_args.args[0]
        return next(event["attributes"] for event in payload["events"]
                    if event["name"] == "tts.started")

    def test_cloud_tts_is_labelled_with_the_model(self):
        self.assertEqual(self._label(tts_backend="provider", tts_model="tts-1"),
                         {"model": "tts-1", "backend": "provider"})

    def test_system_tts_is_labelled_with_the_command_it_runs(self):
        with patch.dict(os.environ, {"SYSTEM_TTS_CMD": "espeak"}):
            self.assertEqual(self._label(tts_backend="system")["model"], "system:espeak")

    def test_a_silent_backend_is_labelled_by_name_since_no_command_runs(self):
        self.assertEqual(self._label(tts_backend="print")["model"], "print")

    def test_a_provider_without_tts_attributes_is_still_reportable(self):
        provider = SimpleNamespace(
            name="bare", llm_model="bare-llm", synthesize=lambda text: None,
            chat=MockProvider().chat)
        with patch("voice_loop.write_trace") as write:
            _run_text_mode(["Goodbye"], provider=provider)
        started = next(event["attributes"] for event in write.call_args.args[0]["events"]
                       if event["name"] == "tts.started")
        self.assertEqual(started, {"model": "unknown", "backend": "unknown"})


class MicModeLoopTests(unittest.TestCase):
    def _run_mic_mode(self, provider, pcm=b"\x00\x01" * 480):
        buffer = io.StringIO()
        with patch("voice_loop.make_provider", return_value=provider), \
             patch("voice_loop.record_utterance", return_value=pcm), \
             redirect_stdout(buffer):
            run(text_mode=False)
        return buffer.getvalue()

    def test_the_transcript_is_echoed_and_answered(self):
        provider = _ScriptedProvider(["What is the pet policy?", "Goodbye"])
        printed = self._run_mic_mode(provider)
        self.assertIn("you> What is the pet policy?", printed)
        self.assertIn("two dogs", provider.spoken[1])

    def test_capture_and_stt_are_timed_as_separate_stages(self):
        provider = _ScriptedProvider(["Goodbye"])
        with patch("voice_loop.write_trace") as write:
            self._run_mic_mode(provider)
        timings = write.call_args.args[0]["timings"]
        self.assertIn("capture", timings)
        self.assertIn("stt", timings)
        self.assertEqual(provider.transcribe_calls[0][1], voice_loop.SAMPLE_RATE)

    def test_on_device_stt_is_pinned_to_the_session_language(self):
        """Auto-detect is unreliable on short utterances, so the local decoder
        gets the language the router is already tracking."""
        provider = _ScriptedProvider(["Habla español", "Adiós"])
        provider.name = "local"
        self._run_mic_mode(provider)
        self.assertEqual([kwargs for _, _, kwargs in provider.transcribe_calls],
                         [{"language": "en"}, {"language": "es"}])

    def test_cloud_stt_is_not_sent_a_language(self):
        provider = _ScriptedProvider(["Goodbye"])
        self._run_mic_mode(provider)
        self.assertEqual(provider.transcribe_calls[0][2], {})


class RecordUtteranceTests(unittest.TestCase):
    def _capture(self, speech_flags, frames=None):
        """Run capture against a stubbed VAD and input stream."""
        frame_bytes = int(voice_loop.SAMPLE_RATE * 30 / 1000) * 2
        sounddevice = MagicMock()
        stream = sounddevice.RawInputStream.return_value.__enter__.return_value
        stream.read.side_effect = frames or [
            (b"\x01" * frame_bytes, False) for _ in speech_flags]
        webrtcvad = MagicMock()
        webrtcvad.Vad.return_value.is_speech.side_effect = speech_flags
        trace = TurnTrace()
        with patch.dict("sys.modules", {"sounddevice": sounddevice,
                                        "webrtcvad": webrtcvad}), \
             redirect_stdout(io.StringIO()):
            pcm = record_utterance(trace)
        return pcm, trace, sounddevice, webrtcvad

    def test_capture_stops_after_the_configured_trailing_silence(self):
        silence_frames = voice_loop.ENDPOINT_SILENCE_MS // 30
        pcm, trace, _, webrtcvad = self._capture([True] * 3 + [False] * silence_frames)
        frame_bytes = int(voice_loop.SAMPLE_RATE * 30 / 1000) * 2
        self.assertEqual(len(pcm), (3 + silence_frames) * frame_bytes)
        self.assertEqual([event["name"] for event in trace.events],
                         ["vad.listening", "vad.speech_started", "vad.endpoint_detected"])
        webrtcvad.Vad.assert_called_once_with(voice_loop.VAD_AGGRESSIVENESS)

    def test_silence_before_speech_is_discarded_rather_than_recorded(self):
        silence_frames = voice_loop.ENDPOINT_SILENCE_MS // 30
        pcm, trace, _, _ = self._capture(
            [False] * 5 + [True] + [False] * silence_frames)
        frame_bytes = int(voice_loop.SAMPLE_RATE * 30 / 1000) * 2
        self.assertEqual(len(pcm), (1 + silence_frames) * frame_bytes)
        self.assertEqual(trace.events[1]["name"], "vad.speech_started")

    def test_a_pause_shorter_than_the_endpoint_does_not_end_the_turn(self):
        silence_frames = voice_loop.ENDPOINT_SILENCE_MS // 30
        speech = [True] + [False] * (silence_frames - 1) + [True] + [False] * silence_frames
        pcm, _, _, _ = self._capture(speech)
        frame_bytes = int(voice_loop.SAMPLE_RATE * 30 / 1000) * 2
        self.assertEqual(len(pcm), len(speech) * frame_bytes)

    def test_a_short_tail_frame_is_skipped_without_reaching_the_vad(self):
        frame_bytes = int(voice_loop.SAMPLE_RATE * 30 / 1000) * 2
        silence_frames = voice_loop.ENDPOINT_SILENCE_MS // 30
        frames = [(b"\x01" * 10, False)] + [
            (b"\x01" * frame_bytes, False) for _ in range(1 + silence_frames)]
        pcm, _, _, webrtcvad = self._capture([True] + [False] * silence_frames,
                                             frames=frames)
        self.assertEqual(webrtcvad.Vad.return_value.is_speech.call_count,
                         1 + silence_frames)
        self.assertEqual(len(pcm), (1 + silence_frames) * frame_bytes)

    def test_the_stream_is_opened_as_16_bit_mono_at_the_configured_rate(self):
        silence_frames = voice_loop.ENDPOINT_SILENCE_MS // 30
        _, _, sounddevice, _ = self._capture([True] + [False] * silence_frames)
        opened = sounddevice.RawInputStream.call_args.kwargs
        self.assertEqual(opened["samplerate"], voice_loop.SAMPLE_RATE)
        self.assertEqual(opened["channels"], 1)
        self.assertEqual(opened["dtype"], "int16")


class MainTests(unittest.TestCase):
    def test_text_flag_selects_the_keyboard_path(self):
        with patch("voice_loop.run") as loop, patch("sys.argv", ["voice_loop.py", "--text"]):
            main()
        self.assertEqual(loop.call_args, call(text_mode=True))

    def test_no_flag_selects_the_microphone_path(self):
        with patch("voice_loop.run") as loop, patch("sys.argv", ["voice_loop.py"]):
            main()
        self.assertEqual(loop.call_args, call(text_mode=False))


if __name__ == "__main__":
    unittest.main()
