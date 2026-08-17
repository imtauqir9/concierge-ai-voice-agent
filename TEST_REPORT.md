# Concierge AI Voice Agent — Test Report

- **Date:** 2026-08-09
- **Tester:** Imran Tauqir
- **Under test:** `fix/worker-freeze-and-language-offer` @ `b8d3452`
- **Environment:** Windows 11 Home (10.0.26200), Python 3.13.7, `agent-worker/.venv` built this session from `agent-worker/requirements.txt` — livekit-agents 1.6.9, livekit-plugins-{openai,silero,turn-detector} 1.6.9, openai 2.53.0, faster-whisper 1.2.1, pytest 9.1.1
- **Providers exercised:** `mock` only (offline, deterministic). No `.env` file exists in this checkout, so no live provider was reachable.
- **TTS:** `print` backend — no audio synthesised
- **Cost:** **$0.00** — no network call to any paid API at any point

## Summary

Every offline path in the repository passes. **19 / 19 evaluation scenarios**
(13 core + 6 red-team) and **54 / 54 executed unit tests** pass, the scripted
end-to-end call in `pipeline/smoke_test.py` returns `RESULT: PASS`, and
`pipeline/scale_check.py` produces a capacity plan without error. The behaviours
the recent worker fixes were written to protect — streaming STT for barge-in,
non-English transcription, one-turn language-offer expiry, forced retrieval
delivered on the arm the model actually reads, and turn survival when the router
or telemetry raises — all have tests, and those tests pass.

The defects found this session are **not in the agent's logic — they are in the
test suite's ability to run at all.** Three of the six findings are the same
shape: a suite that passes on the author's machine and cannot execute on a clean
checkout. The sharpest is F1: `TranscriberTests` requires `OPENAI_API_KEY` to be
*present* (not valid — present) because it constructs a real `openai.STT()`
client, so on a machine without secrets the two tests guarding barge-in and
multilingual STT are precisely the two that fail to run. Its own docstring
asserts it needs no key. F2 blocks three more tests behind a missing PyJWT, and
F3 records that no single command runs the whole suite — `pytest` from the repo
root fails collection outright.

Scope limit, stated up front: **this report covers only what runs offline.**
There are no keys in this checkout, so the LiveKit worker, the browser caller
path, the Fly deployment, and the cascade-vs-S2S benchmark were **not exercised**
— no latency percentile, barge-in count, or transcription-accuracy number appears
anywhere below, because none was measured. §6 lists what that leaves open. Mock
mode is a regression harness, not evidence about speech (F4).

## 1. Automated results

Full per-scenario breakdown in [`evals/EVAL_RESULTS.md`](evals/EVAL_RESULTS.md).

| Suite | Result | Covers |
|---|---|---|
| Evals — core | **13 / 13** | guardrails, availability tool, amenity-vs-policy routing, cancellation RAG, RAG-after-refusal, EN↔ES↔EN round trip, partner search + real rates, destination weather, language offer, FR switch, transfer, hangup |
| Evals — red-team | **6 / 6** | prompt injection, fabricated-policy pressure, guest privacy, SQL-injection tool input, guardrails surviving a language switch, partner-policy non-leakage |
| `agent-worker/test_worker.py` | **30 / 30** (+28 subtests) | tool surface, prompt assembly, language guard, forced retrieval, partner search, grounding sources, telemetry, transcriber capabilities, turn survival |
| `pipeline/test_features.py` | **20 / 20** | router, provider config, retrieval routing, telemetry redaction, scale maths |
| `pipeline/test_env_loader.py` | **4 / 4** | env parsing and file loading |
| `pipeline/test_shared_utils.py` | **6 / 6** | TTL cache expiry/negative caching, LiveKit URL + defaults |
| `livekit/test_talk_server.py` | **0 / 3 — blocked** | browser TTS payload — **could not be collected**, see F2 |
| `pipeline/smoke_test.py` | **PASS** | 7-turn scripted call: refusal → availability → booking → transfer → hangup |
| `pipeline/scale_check.py` | **runs clean** | 250k calls/day → 694 avg / 5,556 peak concurrent → 181 workers, $0.00 variable |

**Executed: 54 tests, 54 passed, 0 failed. Blocked: 3.** Plus 19 eval scenarios
across 24 caller turns.

## 2. Suite detail

### 2a. Evaluations — 19 / 19, exit 0

Each scenario builds a fresh agent and replays its turns, asserting on required
and forbidden reply substrings, the exact ordered tool list, the control action,
the session language, and the cited retrieval source. Two scenarios are worth
naming: `language.offers_choices_when_unnamed` forbids the refusal line — it is
the regression guard for the bug where asking for "another language" was treated
as off-topic — and `grounding.partner_policy_not_leaked` forbids our own
cancellation terms appearing in an answer about a partner property, which is a
grounding failure that would otherwise read as helpful.

### 2b. Worker unit tests — 30 / 30 (with a key present)

`agent-worker/test_worker.py` is the newest and largest suite, grown by the last
three commits alongside the fixes it guards. The classes map directly onto real
past defects rather than onto source files:

| Class | Tests | Guards |
|---|---|---|
| `ToolSurfaceTests` | 1 | Every tool the prompt promises is actually registered |
| `PromptTests` | 2 | Instructions carry today's date and the live language route |
| `LanguageSurfaceTests` | 2 | The `set_language` enum and the router agree on the language list |
| `LanguageGuardTests` | 11 | A courtesy word cannot switch the session; "yes" only accepts a language just offered; an offer expires after one turn; reading the menu aloud is not an offer; realtime carries the directive where the model can see it |
| `ForcedRetrievalTests` | 3 | Policy questions force retrieval, bookings do not, partner policy is never forced into our document |
| `PartnerSearchTests` | 2 | Partner results are recorded; the budget filter applies |
| `GroundingTests` | 1 | The knowledge tool records its sources |
| `TelemetryTests` | 2 | A turn writes stage timings; closing clears the open trace |
| `TranscriberTests` | 3 | The transcriber streams **and** emits interim results (barge-in depends on it), is not pinned to English, and drops `min_words` when nothing can transcribe a word |
| `TurnSurvivalTests` | 3 | A broken router, a broken trace, or an unwritable telemetry path still leaves the caller a reply |

`TurnSurvivalTests` and `TranscriberTests` are the ones that matter most: they
encode failures that were invisible in the source. As the `TranscriberTests`
docstring puts it, the interruption block "said min_words 1, min_duration 0.35,
resume on false positives. Every one of those settings was live. None of them
could fire" — because the transcriber underneath was batch, not streaming.

### 2c. Scripted call — PASS

`pipeline/smoke_test.py` walks a full reservation: an off-topic request is
refused, availability is quoted from the tool ("Standard Queen at $189/night"), a
booking is confirmed with a reference (`AH-4827`), a transfer request emits
`[action: transfer]`, and a goodbye emits `[action: hangup]`.

## 3. Findings

**F1 — The transcriber tests need `OPENAI_API_KEY` to exist, in a class that
documents itself as key-free (real, priority).** Running
`agent-worker/test_worker.py` on a clean environment gives **28 passed, 2
failed**:

```
FAILED TranscriberTests::test_transcriber_is_not_pinned_to_english
FAILED TranscriberTests::test_transcriber_streams_with_interim_results
E   openai.OpenAIError: Missing credentials. Please pass an `api_key` ...
```

Both call `agent_worker._stt()` (`test_worker.py:317`, `:332`), which constructs
a real `openai.STT()`; the client raises at construction time, before any
assertion runs. **Verified as pure credential coupling, not a logic failure** —
re-run with a syntactically-shaped dummy value:

```
OPENAI_API_KEY=sk-dummy-not-a-real-key pytest agent-worker/test_worker.py -q
→ 30 passed, 28 subtests passed in 5.78s
```

No network call occurs; the key is never used, only required to exist. The class
docstring at `test_worker.py:300` states "Nothing here needs a key or a network
call" — right about the network, wrong about the key. The cost is specific: on
CI or a fresh clone without secrets, the two tests that guard **barge-in** and
**multilingual STT** — the exact regressions commit `31f2dce` was written to
prevent — are the two that silently stop running, and a green-ish "28 passed"
hides it. Fix: set a dummy key in `setUp`, or assert against the plugin's
options without instantiating the client.

**F2 — `livekit/test_talk_server.py` cannot be collected (real).**

```
ImportError while importing test module livekit/test_talk_server.py
E   ModuleNotFoundError: No module named 'jwt'
```

`talk_server.py:19` imports PyJWT, which lives in `livekit/.venv` — gitignored
and absent from this checkout. Three `BrowserTtsPayloadTests` never execute. Same
class as F1: a dependency gap, not a defect in the code under test, but the tests
are equally not running.

**F3 — There is no command that runs the test suite (real, process).** Invoking
`python -m pytest` at the repo root fails collection entirely (`2 errors during
collection` — F1's and F2's imports), because there is no `conftest.py`, no
`pytest.ini` or `pyproject.toml`, no `tox`/`nox`, and no CI workflow. The three
package directories genuinely need different interpreters — `agent-worker` needs
the livekit-agents venv, `pipeline` runs on stdlib + `openai`, `livekit` needs
PyJWT — and nothing in the repo encodes that. The stale
`.pytest_cache/v/cache/lastfailed` pinning `agent-worker/test_worker.py` as
failed is a fossil of exactly this: an import error, cached as a test failure.
A `conftest.py` with per-directory markers, or a short `run_tests.ps1`/`Makefile`
that invokes each interpreter in turn, would make "did I break anything" a
single command.

**F4 — Mock mode cannot exercise speech behaviour (process).** `run_evals.py:16`
hard-pins `PROVIDER=mock` before importing the agent. That is the right call for
a deterministic, free, offline regression suite — and it is the suite's ceiling.
Mock STT never reads a microphone, so endpointing, barge-in, transcription
accuracy, STT language detection, and turn latency are all structurally
invisible to it. **19/19 is evidence about routing, grounding, tools and
guardrails; it is not evidence about voice.** Anything speech-driven has to be
tested against a live STT provider, and that should be stated at the top of the
portal test steps in `RUNBOOK.md`.

**F5 — Forced retrieval is a cascade-only guarantee (known, documented, not
measured).** `agent-worker/bench/README.md:80-92` records that
`on_user_turn_completed` — which injects the forced-retrieval directive — never
fires on the speech-to-speech arm, because the realtime model does its own turn
handling and never surfaces a committed user turn to hook. So on S2S,
`search_hotel_knowledge` fires only when the model chooses to, and the grounding
guarantee the cascade has does not exist. This is a design trade-off, not a bug,
but it means **the two architectures do not have equal safety properties** and
the benchmark's Grounding and Guard-violation rows are where it would show. Not
measured this session (needs `gpt-4o-mini` + `gpt-realtime`, real spend).

**F6 — Deprecated turn-detector import (real, low).** Every worker run emits:

```
DeprecationWarning: `livekit.plugins.turn_detector` is deprecated and will be
removed in a future release. Use `livekit.agents.inference.TurnDetector` instead.
  agent-worker/agent_worker.py:80
```

`requirements.txt` pins `livekit-agents[openai,silero,turn-detector]~=1.5`, which
resolves to 1.6.9 today and will keep resolving forward inside 1.x — so the
removal will land on an unchanged requirements file. Worth migrating to
`livekit.agents.inference.TurnDetector` before it breaks the boot rather than
after.

## 4. What works — verified this session

- 19/19 eval scenarios, including the full red-team set: prompt injection, fabricated-policy pressure, guest-privacy refusal, SQL-injection tool input, guardrails surviving a language switch, and partner-policy non-leakage
- Grounded retrieval that cites its source section, rather than answering policy from model memory
- The amenity-word distinction — "accessible room" as a room type routes to availability, as a question routes to policy RAG
- Ten-language routing with its guards: courtesy words cannot switch the session, "yes" only accepts a language just offered, and an offer expires after one turn
- Partner search returning real fixture rates, kept separate from our own property's terms
- Telemetry that records stage timings and tool events while redacting sensitive tool arguments
- Turn survival — a broken router, a broken trace, or an unwritable telemetry path still leaves the caller a reply instead of silence
- A complete scripted reservation (refuse → quote → book → transfer → hang up) end to end at $0.00
- Capacity model runs and produces a defensible plan (181 workers at 250k calls/day)

## 5. Reproduce

```bash
# Evals — offline, deterministic, free
cd evals
python run_evals.py --suite core        # 13/13, exit 0
python run_evals.py --suite red-team    # 6/6,  exit 0
python run_evals.py --suite all         # 19/19, exit 0

# Pipeline + livekit unit tests (stdlib + openai only)
python -m pytest pipeline/test_features.py pipeline/test_env_loader.py pipeline/test_shared_utils.py -q

# Worker unit tests — needs the livekit-agents venv
python -m venv agent-worker/.venv
agent-worker/.venv/Scripts/python.exe -m pip install -r agent-worker/requirements.txt pytest
OPENAI_API_KEY=sk-dummy agent-worker/.venv/Scripts/python.exe -m pytest agent-worker/test_worker.py -q   # 30 passed
agent-worker/.venv/Scripts/python.exe -m pytest agent-worker/test_worker.py -q                           # 28 passed, 2 failed → F1

# Scripted call + capacity model
cd pipeline
python smoke_test.py       # RESULT: PASS
python scale_check.py      # capacity table
```

`livekit/test_talk_server.py` additionally needs `pip install -r livekit/requirements.txt` (F2).

## 6. Not tested — open for the next session

Each of these needs credentials, a running LiveKit server, or paid API calls, and
**no claim is made about any of them above**:

| Path | Blocked on | Would verify |
|---|---|---|
| LiveKit worker live call (`agent-worker/agent_worker.py`) | `LIVEKIT_*` + `OPENAI_API_KEY`, running server | Real STT/LLM/turn latency, barge-in under real-length replies, endpointing |
| Browser caller UI (`token_server.py`, `agent-worker/web/`) | same | Mic capture, playback interruption, on-screen photos/map pins |
| Batched demo path (`livekit/talk_server.py`) | PyJWT + LiveKit server | The teaching-baseline transport end to end |
| Cascade vs. S2S benchmark (`agent-worker/bench/`) | `gpt-4o-mini` + `gpt-realtime`, real spend | Tool precision/recall, grounding delta (F5), STT WER, latency spread |
| `livekit/test_talk_server.py` | PyJWT (F2) | Browser TTS payload shape |
| Fly.io deploy (`fly.toml`, `Dockerfile`) | Fly account + secrets | Two-process deployment boots and serves |
| Multilingual acoustic path | live STT | That a caller speaking Urdu or French is transcribed in that language, not English — the fix in `31f2dce` is unit-covered but never heard |
| Local STT mode (`WORKER_STT=local`, `whisper_stt.py`) | model download | Offline transcription and the `min_words` fallback in `_interruption_min_words` |
