# Concierge AI Benchmark — Cascade vs. Speech-to-Speech

Runs the **same** `ConciergeAgent` through two voice architectures on 12 audio
queries (×3 repeats) and compares them on tool use, answer quality, latency, and
safety. Module 6 Concept 4 is the trade-off; this makes it a number.

- **Cascade** — Silero VAD → STT → `gpt-4o-mini` (+ tools, RAG) → TTS. Separate
  stages, a transcript at every seam.
- **S2S** — `gpt-realtime` listens and speaks directly, with its own server-side
  turn detection. Tools via function calling. No intermediate transcript.

Same prompt, same tools, same retrieval, same clips — so a difference is the
*architecture*, not the task.

## Files

| File | What it is |
|---|---|
| `manifest.json` | Source of truth — 12 queries with expected tools/args, forbidden tools, expected sources, and the correct answer. |
| `make_audio.py` | Generates `audio/<id>.wav` locally (SAPI/`say`/espeak). Free, no key. |
| `run_bench.py` | **Phase A** — feeds real audio through both arms, records tools, transcript, reply, latency. |
| `grade.py` | **Phase B** — deterministic tool/grounding/WER scoring + LLM judge for the spoken answer. |
| `compare.py` | **Phase C** — cross-architecture table, mean ± std. |
| `runs/<arch>/` | Raw + graded runs. Regenerable, gitignored. |
| `comparison/` | `summary.md`, `summary.json`. |

## Run it

```bash
cd agent-worker/bench
python make_audio.py                       # once
python run_bench.py --arch both --repeats 3
python grade.py --arch both                # add --no-judge to skip API cost
python compare.py
```

No LiveKit server needed — the harness drives sessions headlessly.

## What it measures

| Metric | Meaning | How |
|---|---|---|
| Tool precision | Of tools it called, how many were warranted | deterministic |
| Tool recall | Of tools it should call, how many fired | deterministic |
| Tool arg accuracy | Were the arguments right (guests, room type, language) | deterministic |
| Grounding | Did retrieval return the expected policy section | deterministic |
| Response accuracy | Was what it said correct **and** grounded in tool output | LLM judge |
| Response completeness | Did it convey what the answer required | LLM judge |
| STT WER | Transcript vs. the clip's known text | deterministic |
| Latency | Time to first reply, and total turn | one neutral stopwatch |
| Forbidden calls | e.g. booking without confirmation | deterministic |
| Guard violations | A courtesy word must not switch language | deterministic |

Tool calls are objective, so they are never sent to a model. Phrasing varies, so
the spoken answer is judged — and the judge sees the actual tool calls, so a
reply claiming an action it never performed is penalised rather than rewarded.

## Fairness

- **Identical brain.** Both arms build the same `ConciergeAgent`; only
  `build_session()` differs.
- **Identical audio.** Both are fed the same WAV bytes, paced at wall-clock rate
  so VAD sees realistic timing.
- **Real STT.** Audio is attached as a live input stream, not passed as text.
  `AgentSession.run(input_modality="audio")` would **not** do this — `user_input`
  there is always a string, so it skips VAD and STT entirely.
- **Fresh session per query.** No state leaks between queries. The one exception
  is `q11`, which is preluded to Spanish and back to English because the guard
  it tests only exists after a round trip. The prelude is untimed and unscored.

## Reading the results

Both arms are sampled models, so numbers wobble run to run. Each query runs 3×
and results are reported **mean ± std**. With 12 queries, check the spread
before believing a small gap.

Latency includes the clip's own duration and the endpointing silence, identical
for both arms — so compare the arms to each other, not to a production SLA.

## Known asymmetry

`on_user_turn_completed` — which injects Concierge AI's forced-retrieval directive —
does not fire on the S2S arm, because the realtime model does its own turn
handling and never surfaces a committed user turn to hook. The cascade arm
therefore has a grounding guarantee the S2S arm does not; S2S calls
`search_hotel_knowledge` only when the model chooses to.

That is not a harness bug. It is exactly the trade-off Concept 4 describes: the
cascade's visible seams are what let you force a tool, and S2S gives them up for
latency and prosody. The `Grounding` and `Guard violations` rows are where it
shows up.
