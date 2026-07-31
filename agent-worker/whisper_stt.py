"""
whisper_stt.py  -  local, offline STT for the worker via faster-whisper.

A non-streaming livekit.agents.stt.STT plugin. faster-whisper (CTranslate2) runs
Whisper entirely on-device  -  $0, no key, no network  -  so the whole cascade
still works when a provider account has no credit. It is the same engine
../pipeline/providers.py LocalProvider uses for the batched loop.

Because it is non-streaming, agent_worker.py wraps it with the SDK's
stt.StreamAdapter + Silero VAD so utterances are endpointed and handed to
_recognize_impl() as complete clips.

Latency note: this is real CPU inference and is noticeably slower than cloud
STT. Tune with WHISPER_MODEL (tiny/base/small), WHISPER_DEVICE, and
WHISPER_COMPUTE_TYPE; a GPU (WHISPER_DEVICE=cuda, float16) is strongly
recommended for real-time use. Keep a multilingual model  -  tiny.en/base.en are
English-only and break Concierge AI's Spanish route.
"""

from __future__ import annotations

import asyncio
import io
import os
import wave

from livekit.agents import stt, utils
from livekit.agents.types import NOT_GIVEN, APIConnectOptions


class STT(stt.STT):
    """faster-whisper as a non-streaming livekit-agents STT plugin."""

    def __init__(self) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._model_name = os.getenv("WHISPER_MODEL", "base")
        self._model = None

    def _load(self):
        """Load once, on first use  -  it costs seconds and RAM."""
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                self._model_name,
                device=os.getenv("WHISPER_DEVICE", "cpu"),
                compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
            )
        return self._model

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: str | None = NOT_GIVEN,
        conn_options: APIConnectOptions = None,
    ) -> stt.SpeechEvent:
        frame = utils.audio.combine_frames(buffer)
        wav = io.BytesIO()
        with wave.open(wav, "wb") as w:
            w.setnchannels(frame.num_channels)
            w.setsampwidth(2)  # 16-bit
            w.setframerate(frame.sample_rate)
            w.writeframes(frame.data)
        wav.seek(0)

        # CTranslate2 inference is blocking; keep it off the event loop or it
        # stalls VAD, barge-in, and every other session task.
        text = await asyncio.to_thread(self._transcribe, wav, language)

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(text=text, language=language or "en")],
        )

    def _transcribe(self, wav: io.BytesIO, language: str | None) -> str:
        segments, _ = self._load().transcribe(
            wav,
            beam_size=1,  # greedy: lowest latency, adequate for short turns
            language=language if isinstance(language, str) else None,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
