# Concierge Agent Worker

The room-native LiveKit agent for Concierge AI — the boundary the top-level `README.md`
describes as not yet crossed.

## What changes

`livekit/talk_server.py` keeps Caller and Concierge AI as real room participants, but
audio travels *around* the room: the browser records a finished utterance, POSTs
it to `/voice-agent`, and gets a WAV back. LiveKit sits beside the pipeline.

This worker joins the room as a participant, subscribes to the caller's audio
track, and publishes a TTS track.

| | `pipeline/voice_loop.py` | `agent-worker/agent_worker.py` |
|---|---|---|
| Transport | HTTP request/response | LiveKit room tracks |
| STT | one clip per turn | streaming |
| Turn detection | WebRTC VAD + fixed silence | Silero VAD + semantic turn model |
| Barge-in | stops browser playback | cancels in-flight LLM and TTS |
| First-token latency | not measurable | `ttft` / `ttfb` per turn |

`pipeline/voice_loop.py` stays as the teaching baseline. Run both and compare.

## Shared brain

The prompt, tools, router, and retrieval are imported from `../pipeline` —
`agent.py`, `router.py`, `knowledge.py`. The six `function_tool`s are thin
wrappers over the same `run_tool()` the batched loop calls, so the business
logic exists in exactly one place.

Three Concierge AI behaviours needed porting rather than copying:

**Language guard.** `set_language` cannot change session state unless the
caller's own words named the target language (`explicit_language_request`). The
model proposes; the guard decides. `¡Gracias!` never flips the call.

**Forced retrieval.** The batched loop pins `tool_choice` on the first model
call. `AgentSession` drives the LLM itself and exposes no per-turn
`tool_choice`, so `on_user_turn_completed` injects the same directive when
`required_tool_for()` fires.

**Grounding sources.** `search_hotel_knowledge` results are published on the
`concierge.sources` data topic for a UI to render.

## Data topics

Some answers cannot be spoken. The worker publishes those to the caller's screen
while the voice channel stays speakable:

| Topic | Payload |
|---|---|
| `concierge.sources` | policy sections backing the spoken answer |
| `concierge.properties` | hotel cards — name, price, rating, photo, coordinates |
| `concierge.weather` | day-by-day forecast for a destination |

Publishing is best-effort and swallows failures: console mode has no room, and a
display concern must never break a tool call.

## Setup

```bash
cd FDE/Assignment_2_voice_agent/agent-worker
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

Configuration is read from `../pipeline/.env` — no separate file.

## Run

Terminal voice chat, no LiveKit server or frontend needed:

```bash
python agent_worker.py console
```

In the browser, three terminals. The LiveKit server:

```bash
cd ../livekit && ./start_local_server.sh
```

The worker:

```bash
python agent_worker.py dev
```

The caller UI, then open <http://localhost:5180>:

```bash
python token_server.py
```

`token_server.py` runs **no agent code**. It mints a caller-only token and
serves `web/`; every turn happens between the browser and the worker over room
tracks. `web/caller.js` has no VAD, no endpointing, no STT call, and no agent
request — compare it with `../livekit/web/talk.js`, which does all four.

## Tests

```bash
python -m unittest -v test_worker.py
```

Offline — no key, no network, no LiveKit server. These cover the seams
`../evals/` cannot reach: it drives the *batched* agent against the mock, where
tool choice is rule-based, so prompt edits that pass it have still broken the
worker. Each test here corresponds to a regression that actually shipped:

- the prompt naming a tool the worker never registered
- a partner hotel's policy answered from our own document
- dates resolved to a year in the past
- a control action described in words instead of called

## Options

| Variable | Default | Notes |
|---|---|---|
| `WORKER_ARCHITECTURE` | `cascade` | `realtime` for speech-to-speech |
| `WORKER_REALTIME_MODEL` | `gpt-realtime` | `realtime` only |
| `WORKER_REALTIME_VOICE` | `marin` | `realtime` only |
| `WORKER_LLM_MODEL` | `gpt-4o-mini` | `cascade` only |
| `WORKER_STT` | `openai` | `local` for offline faster-whisper, $0 |
| `WORKER_STT_MODEL` | `gpt-live-transcribe` | Must stream; falls back to `gpt-4o-transcribe` |
| `WORKER_STT_TIMEOUT` | `10` | Seconds of audio with no transcript before it is logged |
| `WORKER_STALL_SECONDS` | `15` | Seconds without progress before the watchdog logs `[stall]` |
| `WORKER_TTS_MODEL` | `tts-1` | `gpt-4o-mini-tts` needs that model enabled |
| `WORKER_TTS_VOICE` | `alloy` | |
| `WHISPER_MODEL` | `base` | `WORKER_STT=local` only; keep multilingual |

The transcriber has to **stream**. Barge-in is gated on the interim transcript,
so a batch model — one that returns only final transcripts — leaves that gate
permanently unsatisfied and the agent cannot be interrupted at all. `_stt()`
builds a `FallbackAdapter` over `gpt-live-transcribe` (streaming, and the only
family that takes all eleven languages at once) and `gpt-4o-transcribe`
(streaming via `use_realtime`, one language at a time, retuned by
`set_language`), so a project without access to the first fails over to the
second mid-call rather than going deaf.

## Two architectures

`WORKER_ARCHITECTURE` picks the voice pipeline shape, and both run the identical
`ConciergeAgent`:

- `cascade` (default) — Silero VAD → STT → LLM → TTS, separate stages.
- `realtime` — one speech-to-speech model listens and speaks directly, doing its
  own turn detection. No separate VAD/STT/TTS is built.

`bench/` runs both on the same audio and scores them head to head — see
`bench/README.md`. That is Module 6 Concepts 3–5.

## Known gaps

**Do not run the old UI against the worker.** `../livekit/web` (port 5173) runs
its own batched pipeline and joins as both Caller and Concierge AI. Point it at a
running worker and two agents answer the same call. Use `web/` on port 5180
instead — the two frontends are alternatives, not layers.

**Cloud turn detector needs LiveKit Cloud.** Without those credentials the SDK
logs a 401 and falls back to a local turn-detection model. That fallback works;
the warning is expected on a self-hosted dev server.

**Session state is per-process.** A restart drops language state and history.
Production needs persistent session storage, distributed cancellation, and SIP
dispatch — the extensions the top-level `README.md` lists.
