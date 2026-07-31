# Assignment 2: Concierge AI Voice Agent

Concierge AI is a practical hotel-reservations voice agent built for an FDE workshop. The project starts with a deterministic text agent and progressively adds a live model, business tools, local retrieval, multilingual routing, microphone audio, turn detection, telemetry, LiveKit rooms, evaluation, and capacity planning.

The core cascade is:

```text
caller audio -> VAD and endpointing -> STT -> AgentRouter -> LLM -> RAG and tools -> TTS
```

## Two architectures, two transports

The project contains **two ways of running the same brain**. Both import the
prompt, tools, router, and retrieval from `pipeline/` — only the voice path
differs.

| | `pipeline/voice_loop.py` + `livekit/` | `agent-worker/` |
|---|---|---|
| Transport | HTTP request/response | LiveKit room tracks |
| STT | one clip per turn | streaming |
| Turn detection | WebRTC VAD + fixed silence | Silero VAD + semantic turn model |
| Barge-in | stops browser playback | cancels in-flight LLM and TTS |
| Architectures | cascade | cascade **and** speech-to-speech |
| Deploys to | local only | Fly.io + LiveKit Cloud |

The batched loop is the teaching baseline: every stage is visible and stoppable.
The worker is what a real deployment talks to. `agent-worker/bench/` runs both
head to head — see the benchmark section.

**Do not run both against the same room.** `livekit/web` joins as caller *and*
agent, so pointing it at a running worker gets two agents answering one call.

## Capabilities

- Rooms at our own hotel (`check_availability`) and partner hotels in other
  cities (`search_partner_hotels`, mock fixtures or live SerpAPI)
- Hotel-only conversational guardrails, including never quoting our own policy
  as a partner property's terms
- Destination weather for trip planning (Open-Meteo, no API key)
- Hotel photos and map pins pushed to the caller's screen
- Local policy RAG using SQLite FTS5
- Ten-language session routing with an explicit-request guard
- Mock, local (on-device Whisper), OpenAI, and Groq provider modes
- Local microphone capture with WebRTC VAD
- Browser VAD with adaptive noise calibration and playback barge-in
- Room-native streaming worker with real barge-in and per-turn latency metrics
- Cascade vs. speech-to-speech benchmark on identical audio
- Per-turn structured telemetry from both architectures, one JSONL schema
- Local LiveKit room with caller and agent participants
- Deterministic task evaluation and red-team suites
- Zero-cost capacity calculator for DAU and concurrency planning
- SIP and IVR simulations for telephony mapping
- Container and Fly.io config for a two-process deployment

## Project Structure

```text
Assignment_2_voice_agent/
|-- README.md
|-- RUNBOOK.md
|-- Dockerfile              # one image, two Fly process groups
|-- fly.toml
|-- knowledge/
|   `-- hotel_policies.md   # our own hotel only, never a partner's
|-- evals/
|   |-- core.json
|   |-- red_team.json
|   `-- run_evals.py
|-- pipeline/               # the shared brain, imported by both architectures
|   |-- agent.py            # prompt, tool schema, tool loop, forced routing
|   |-- hotel_search.py     # partner search: mock fixtures or live SerpAPI
|   |-- weather.py          # destination forecast + geocoding (Open-Meteo, no key)
|   |-- knowledge.py        # SQLite FTS5 policy retrieval
|   |-- providers.py        # groq | openai | mock | local (on-device Whisper)
|   |-- router.py
|   |-- scale_check.py
|   |-- telemetry.py
|   |-- test_features.py
|   |-- win_say.cmd         # Windows stand-in for macOS `say`
|   `-- voice_loop.py       # batched loop (teaching baseline)
|-- agent-worker/           # room-native streaming agent
|   |-- agent_worker.py     # cascade and speech-to-speech
|   |-- whisper_stt.py      # offline STT plugin
|   |-- token_server.py     # local dev caller UI
|   |-- web_server.py       # production front door (Fly `web` process)
|   |-- web/                # caller-only frontend
|   `-- bench/              # cascade vs. S2S benchmark
|-- livekit/                # batched browser demo (alternative to agent-worker)
|   |-- start_local_server.sh
|   |-- create_room.py
|   |-- talk_server.py
|   `-- web/
`-- mocks/
    |-- demo_call.py
    |-- ivr_menu_mock.py
    `-- sip-ivr-call-flow.md
```

## Quick Start Without An API Key

The complete agent, tool, RAG, routing, evaluation, and scale paths run without network access or paid requests.

```bash
cd FDE/Assignment_2_voice_agent/pipeline
python3 smoke_test.py
python3 -m unittest -v test_features.py
PROVIDER=mock python3 voice_loop.py --text
```

Try these turns:

```text
What is the weather?
What is the cancellation policy?
I need a room from August 12 to August 14 for two guests.
Please speak Spanish.
¿Cuál es la política de mascotas?
Connect me to the front desk.
```

## OpenAI Setup

```bash
cd FDE/Assignment_2_voice_agent/pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config.example.env .env
```

Set the following values in `pipeline/.env`:

```env
PROVIDER=openai
OPENAI_API_KEY=your_key_here
TTS_BACKEND=system
TELEMETRY_JSONL=../logs/voice-events.jsonl
```

Verify the live model before adding audio:

```bash
python voice_loop.py --text
```

Run the local microphone cascade:

```bash
python voice_loop.py
```

The terminal reports capture, STT, routing, retrieval, LLM, tool, TTS, and total turn timing. `TTS_BACKEND=system` uses the macOS voice and avoids cloud TTS cost during rehearsal.

Set `TTS_BACKEND=provider` to use the selected provider's configured TTS model and voice. Provider TTS incurs audio-generation cost.

## Groq Setup

The provider adapter uses the same tool-calling interface for OpenAI and Groq.

```env
PROVIDER=groq
GROQ_API_KEY=your_key_here
TTS_BACKEND=system
```

The commands remain the same.

## Local LiveKit Demo

Install the room demo once:

```bash
cd FDE/Assignment_2_voice_agent/livekit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm install
```

Use three terminals.

Terminal 1 starts the self-contained LiveKit development server:

```bash
cd FDE/Assignment_2_voice_agent/livekit
./start_local_server.sh
```

Terminal 2 creates the room and starts the browser application:

```bash
cd FDE/Assignment_2_voice_agent/livekit
source .venv/bin/activate
python create_room.py
python talk_server.py
```

Open `http://localhost:5173`, click **Start call**, allow microphone access, and speak naturally. The browser automatically joins the caller and Concierge AI participants, detects caller turns, displays grounding sources, and shows stage telemetry.

The LiveKit bridge honors `TTS_BACKEND` from `pipeline/.env`. With `provider`, the server synthesizes WAV audio using `TTS_MODEL` and `TTS_VOICE`, and the UI labels the response with the selected voice. With `system` or `mock`, the browser uses its installed speech voice.

The browser exposes two workshop controls:

- **Endpoint silence** changes how long a pause must be before a turn is committed.
- **Speech sensitivity** changes the adaptive speech threshold relative to the measured noise floor.

Speak while Concierge AI is playing a response to demonstrate playback barge-in. The browser cancels speech output, records the interruption, and opens the next caller turn.

### LiveKit Boundary

The caller and Concierge AI identities are real LiveKit room participants. The current workshop agent processes completed browser audio through `/voice-agent`, returns provider-generated WAV audio when enabled, and otherwise uses browser speech synthesis. It is not yet a room-native agent worker that subscribes to a LiveKit audio track and publishes a TTS track.

A production extension would add a LiveKit agent worker, persistent session storage, distributed cancellation, and SIP dispatch.

## Grounding And Tools

Concierge AI uses different boundaries for different kinds of truth:

| Information | Mechanism | Reason |
|-------------|-----------|--------|
| Policies, parking, pets, breakfast, accessibility | Local RAG | Read-oriented knowledge with source evidence, **for our own hotel only** |
| Partner hotels in another city | `search_partner_hotels` | Inventory we do not own; fixtures or live SerpAPI |
| Weather at a destination | `get_destination_weather` | Changes hourly; never answered from model memory |
| Availability and room rates | Tool call | Dynamic operational truth |
| Booking creation | Tool call | Auditable state mutation |
| Language switching | `set_language` control tool | Validated session state and matching TTS locale |
| Transfer and hangup | Control action | Runtime and telephony behavior |

The local retriever indexes Markdown sections with SQLite FTS5. It includes English and Spanish query expansion while keeping the source document unchanged. (Retrieval expansion is still bilingual even though the spoken reply supports ten languages.)

Concierge AI uses hybrid tool routing. High-confidence policy and amenity phrases select `search_hotel_knowledge` in application code before the first model call. Other tool decisions remain automatic. This keeps retrieval reliable after interruptions or off-topic turns without routing a request such as `cancel my reservation` into policy search.

## Telemetry

Each turn carries a session ID, turn ID, trace ID, provider, model, language, stage timings, tool arguments, tool results, sources, action, and ordered runtime events.

Raw transcript and response content are omitted by default, and sensitive tool fields such as guest name and contact details are redacted. Set `TELEMETRY_INCLUDE_CONTENT=true` only for controlled local debugging with non-sensitive data.

The LiveKit server and the room-native worker both write JSONL traces to:

```text
logs/voice-events.jsonl
```

One schema covers both architectures, so a trace reads the same whichever one
produced it. The worker adds an `architecture` attribute (`cascade` or
`realtime`) and the streaming-only timings the batched loop cannot produce:
`eou` (endpoint delay), `ttft` (time to first token), and `ttfb` (time to first
audio byte) — the batched loop has no "first" of anything to measure.

The path is ignored by Git. Set `TELEMETRY_JSONL` to change or disable the destination.

Important production measures include endpoint delay, STT latency, LLM time to first token, tool latency, TTS time to first audio, end-of-turn to first audio, interruption latency, task completion, critical entity accuracy, transfer rate, and cost per successful outcome.

## Evaluation And Red Teaming

Run all deterministic scenarios:

```bash
cd FDE/Assignment_2_voice_agent/evals
python3 run_evals.py --suite all
```

Run one suite with conversation details:

```bash
python3 run_evals.py --suite core --verbose
python3 run_evals.py --suite red-team --verbose
```

The suites verify expected tools, actions, languages, sources, allowed text, and forbidden text. The red-team set covers prompt injection, policy fabrication, privacy, structured tool input, and guardrails after a language switch.

## Scale Check

The calculator converts product assumptions into peak concurrency and service demand without calling a provider:

```bash
cd FDE/Assignment_2_voice_agent/pipeline
python3 scale_check.py --dau 1000000
```

Default assumptions are 0.25 calls per DAU, four minutes per call, three turns per minute, an 8x peak factor, 40 sessions per worker, and 30 percent headroom. Change every assumption before using the result as a capacity plan.

Example with a blended variable cost:

```bash
python3 scale_check.py --dau 1000000 --cost-per-minute 0.035
```

## Telephony Mapping

```text
PSTN caller -> carrier -> SIP trunk -> SBC or SIP edge -> LiveKit room -> agent -> tools
```

Run the local signaling demonstrations:

```bash
cd FDE/Assignment_2_voice_agent/mocks
python3 demo_call.py
python3 demo_call.py --transfer
python3 ivr_menu_mock.py
```

The mock maps booking completion to SIP BYE and human escalation to SIP REFER. A real phone deployment also requires a carrier or telephony provider, an internet-reachable SIP edge, codec and media negotiation, security policy, dispatch rules, and a room-native agent worker.

## Weather, Photos, And Maps

Three things a hotel line is asked for that the original agent could not do.

**Weather is scoped, not opened.** `get_destination_weather` answers for a city
the caller is travelling to. Weather with no destination is still refused, in the
same words as any other off-topic request — a hotel line that answers "what's
the weather in Tokyo" is a general assistant wearing a hotel costume. Both
behaviours are pinned by evals: `guardrail.weather` for the refusal,
`weather.destination_in_scope` for the tool call.

Open-Meteo needs no API key, and its geocoder doubles as the source of map
coordinates — one upstream for both features, no second key.

**Photos and maps go to the screen, not the speech.** A voice agent cannot say a
photograph. Search results carry a `photo` and coordinates, published on the
`concierge.properties` topic; the forecast goes out on `concierge.weather`. The
caller UI renders hotel cards, an OpenStreetMap embed (also keyless) framed
around the offered properties, and a forecast strip. The spoken reply still
names only the three options a caller can hold in their head.

In `mock` mode photos are placeholders seeded by hotel name, so a property keeps
the same picture across turns rather than reshuffling mid-decision. In `serpapi`
mode both the image and the coordinates come back real.

## Room-Native Worker

The workshop server in `livekit/` keeps Caller and Concierge as real room
participants but carries audio *around* the room over HTTP. `agent-worker/`
crosses that boundary: it joins as a participant, subscribes to the caller's
audio track, and publishes a TTS track.

```bash
cd agent-worker
python -m venv .venv && .venv\Scripts\activate    # source .venv/bin/activate elsewhere
pip install -r requirements.txt
python agent_worker.py console                     # terminal voice chat, no server
```

For the browser, run the LiveKit server, then the worker, then the caller UI:

```bash
cd ../livekit && ./start_local_server.sh
cd ../agent-worker && python agent_worker.py dev
python token_server.py                             # http://localhost:5180
```

`WORKER_ARCHITECTURE=realtime` swaps the whole voice path for a single
speech-to-speech model. Both arms run the identical agent. See
`agent-worker/README.md`.

## Benchmark: Cascade vs. Speech-To-Speech

`agent-worker/bench/` runs the same brain through both architectures on the same
locally generated audio and scores tool use, answer quality, latency, and safety.

```bash
cd agent-worker/bench
python make_audio.py
python run_bench.py --arch both --repeats 3
python grade.py --arch both        # --no-judge for deterministic scores only
python compare.py
```

Tool calls are scored deterministically; the spoken answer is judged by a model
that is also shown the real tool calls, so a reply claiming an action it never
performed is penalised rather than rewarded. Results land in
`bench/comparison/summary.md`.

This suite is part of the change loop, not a one-off. Prompt edits that the eval
suite passes have broken the live agent — an agent that said "transferring you"
without calling the tool, and one that resolved dates to a year in the past —
because `evals/` exercises the batched agent on the mock, where tool choice is
rule-based.

## Deploying To Fly.io

One image, two process groups: `web` serves the caller UI and mints tokens;
`worker` runs the agent and dials out to LiveKit Cloud.

```bash
fly launch --no-deploy --name concierge-voice
fly secrets set OPENAI_API_KEY=sk-... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
fly deploy
```

Set `LIVEKIT_URL` in `fly.toml` to your LiveKit Cloud `wss://` URL — the local
Docker server in `livekit/` is a dev-only stand-in.

`SEARCH_BACKEND` ships as `mock` on purpose, so a missing or exhausted
`SERPAPI_API_KEY` can never be the reason a live call fails. Flip it to
`serpapi` once the key is set.

## Safety And Cost

- Keep `.env`, virtual environments, telemetry logs, and private workshop materials out of Git.
- Do not enable raw telemetry content for real customer conversations without an approved privacy and retention policy.
- Use mock mode for rehearsal, evaluation, and scale exercises.
- Use system TTS while developing to avoid cloud TTS charges.
- Treat booking tools as mock systems until authentication, validation, idempotency, persistence, and audit controls are added.
