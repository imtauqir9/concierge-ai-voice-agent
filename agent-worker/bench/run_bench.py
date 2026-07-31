"""
run_bench.py  -  Phase A. Drive the same ConciergeAgent through both voice
architectures on the manifest clips and record raw runs.

    python run_bench.py --arch both --repeats 3
    python run_bench.py --arch cascade --repeats 1      # quick smoke

Fairness rules, mirroring the module's harness:
  * Identical brain. Both arms construct the same ConciergeAgent with the same
    prompt, tools, router, and retrieval  -  only build_session() differs.
  * Identical input. Both arms are fed the same WAV bytes from audio/, so no
    difference is attributable to the clip.
  * One neutral stopwatch. Timing starts when the clip has been handed over and
    stops when the reply is complete, measured the same way for both arms.
  * Fresh session per query. Each query gets a new ConciergeAgent, so language
    state and history never leak between queries  -  except the language-guard
    case, which needs its own note (see GUARD_PRELUDE).

Output: runs/<arch>/<id>__r<n>.json, one record per run. Regenerable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER_ROOT = ROOT.parent
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

from livekit import rtc  # noqa: E402
from livekit.agents.voice import io as vio  # noqa: E402

import agent_worker  # noqa: E402

ARCHES = ("cascade", "realtime")

FRAME_MS = 20            # frame size fed to VAD/STT
TRAILING_SILENCE_S = 2.0  # long enough for endpointing to commit the turn


class ClipAudioInput(vio.AudioInput):
    """Feeds one WAV clip into the session as if it were a live mic, then
    silence so the turn detector endpoints normally.

    AgentSession.run(input_modality="audio") does NOT do this: user_input there
    is always a string, so it skips VAD and STT entirely. Attaching a real audio
    stream is what makes the cascade arm actually pay for recognition  -  which
    is most of what separates it from S2S.

    Paced at wall-clock rate. Faster would starve VAD of the timing it uses to
    detect end of speech, and the latency number would stop meaning anything.
    """

    def __init__(self, pcm: bytes, rate: int) -> None:
        super().__init__(label="bench-clip")
        self._pcm = pcm
        self._rate = rate
        self._samples = int(rate * FRAME_MS / 1000)
        self._chunk = self._samples * 2  # 16-bit mono
        self._pos = 0
        self._silence_left = int(TRAILING_SILENCE_S * 1000 / FRAME_MS)
        self._exhausted = False

    async def __anext__(self) -> rtc.AudioFrame:
        if self._exhausted:
            raise StopAsyncIteration
        await asyncio.sleep(FRAME_MS / 1000)
        if self._pos < len(self._pcm):
            data = self._pcm[self._pos:self._pos + self._chunk]
            self._pos += self._chunk
            if len(data) < self._chunk:  # pad the final partial frame
                data = data + b"\x00" * (self._chunk - len(data))
        elif self._silence_left > 0:
            self._silence_left -= 1
            data = b"\x00" * self._chunk
        else:
            self._exhausted = True
            raise StopAsyncIteration
        return rtc.AudioFrame(
            data=data, sample_rate=self._rate,
            num_channels=1, samples_per_channel=self._samples,
        )

# q11 is the RUNBOOK's language-guard case and only means anything after a full
# round trip: switch to Spanish, switch back to English, and only THEN does a
# Spanish courtesy word test whether the session wrongly flips back. Preluding
# with just the Spanish switch would make "reply in English" the wrong answer.
GUARD_PRELUDE = {
    "q11": ["Please speak Spanish from now on.", "Switch back to English."],
    # q14 asks about a partner hotel's policy. Without a prior search the agent
    # has never heard that name, so the guard would pass for the wrong reason.
    "q14": ["I need a hotel in Chicago from August 12 to August 14 for two guests."],
}


def load_manifest() -> dict:
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


def read_wav(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes()), w.getframerate()


def audio_frame(pcm: bytes, rate: int) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=pcm, sample_rate=rate, num_channels=1,
        samples_per_channel=len(pcm) // 2,
    )


def _collect_tools(result) -> list[dict]:
    """Every function call the agent actually made, in order  -  the objective
    half of the score. Shapes differ slightly across SDK item types, so this
    reads defensively rather than assuming one."""
    calls = []
    for item in getattr(result, "events", []) or []:
        item = getattr(item, "item", item)
        if getattr(item, "type", None) != "function_call":
            continue
        raw = getattr(item, "arguments", None)
        if isinstance(raw, str):
            try:
                raw = json.loads(raw or "{}")
            except json.JSONDecodeError:
                raw = {}
        calls.append({"name": getattr(item, "name", "?"), "args": raw or {}})
    return calls


def _collect_reply(result) -> str:
    parts = []
    for item in getattr(result, "events", []) or []:
        item = getattr(item, "item", item)
        if getattr(item, "role", None) == "assistant":
            text = (getattr(item, "text_content", None) or "").strip()
            if text:
                parts.append(text)
    return " ".join(parts).strip()


async def run_one(arch: str, query: dict, repeat: int) -> dict:
    """One query, one repeat, on a fresh session fed real audio."""
    agent = agent_worker.ConciergeAgent()
    session, config_label = agent_worker.build_session(arch)

    pcm, rate = read_wav(ROOT / "audio" / f"{query['id']}.wav")
    clip_seconds = len(pcm) / 2 / rate
    record = {
        "arch": arch, "config": config_label, "id": query["id"],
        "repeat": repeat, "category": query.get("category", ""),
        "source_text": query["source_text"], "clip_seconds": round(clip_seconds, 2),
    }

    # Collected from events rather than the return value: the transcript and the
    # tool calls are emitted by different stages.
    transcript: list[str] = []
    tools: list[dict] = []
    reply: list[str] = []
    first_reply_at: list[float] = []

    @session.on("conversation_item_added")
    def _on_item(ev) -> None:  # noqa: ANN001
        text = (getattr(ev.item, "text_content", None) or "").strip()
        role = getattr(ev.item, "role", "")
        if not text:
            return
        if role == "user":
            transcript.append(text)
        elif role == "assistant":
            if not first_reply_at:
                first_reply_at.append(time.perf_counter())
            reply.append(text)

    @session.on("function_tools_executed")
    def _on_tools(ev) -> None:  # noqa: ANN001
        for call in getattr(ev, "function_calls", []) or []:
            raw = getattr(call, "arguments", None)
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw or "{}")
                except json.JSONDecodeError:
                    raw = {}
            tools.append({"name": getattr(call, "name", "?"), "args": raw or {}})

    try:
        async with session:
            await session.start(agent=agent)

            prelude = GUARD_PRELUDE.get(query["id"])
            if prelude:
                # Not timed, not scored  -  it only establishes the state the
                # guard case is about.
                for step in prelude:
                    await session.run(user_input=step, input_modality="text")
                record["prelude"] = prelude
                record["language_before"] = agent.current_language
                transcript.clear(); tools.clear(); reply.clear()
                agent.last_sources.clear()

            started = time.perf_counter()
            session.input.audio = ClipAudioInput(pcm, rate)
            # Wait for a reply, bounded: clip + endpointing + model time.
            deadline = started + clip_seconds + TRAILING_SILENCE_S + 45
            while not reply and time.perf_counter() < deadline:
                await asyncio.sleep(0.05)
            # Let a multi-part reply finish arriving before tearing down.
            await asyncio.sleep(1.0)
            now = time.perf_counter()

            record.update({
                # Total is measured from when audio starts flowing, so it
                # includes the clip's own duration  -  identical for both arms.
                "latency_ms": round((now - started) * 1000, 1),
                "first_reply_ms": (round((first_reply_at[0] - started) * 1000, 1)
                                   if first_reply_at else None),
                "tools": tools,
                "reply": " ".join(reply).strip(),
                "transcript": " ".join(transcript).strip(),
                "language_after": agent.current_language,
                "sources": list(agent.last_sources),
                "timed_out": not reply,
            })
    except Exception as exc:  # a failed arm must not abort the sweep
        record.update({"error": f"{type(exc).__name__}: {exc}",
                       "latency_ms": None, "tools": tools, "reply": " ".join(reply)})
    return record


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=[*ARCHES, "both"], default="both")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", help="comma-separated query ids")
    args = parser.parse_args()

    manifest = load_manifest()
    queries = manifest["queries"]
    if args.only:
        wanted = {q.strip() for q in args.only.split(",")}
        queries = [q for q in queries if q["id"] in wanted]

    missing = [q["id"] for q in queries if not (ROOT / "audio" / f"{q['id']}.wav").exists()]
    if missing:
        print(f"Missing audio for {', '.join(missing)}. Run: python make_audio.py")
        raise SystemExit(1)

    arches = ARCHES if args.arch == "both" else (args.arch,)
    for arch in arches:
        out_dir = ROOT / "runs" / arch
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {arch} ===")
        for query in queries:
            for repeat in range(1, args.repeats + 1):
                record = await run_one(arch, query, repeat)
                (out_dir / f"{query['id']}__r{repeat}.json").write_text(
                    json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8",
                )
                if record.get("error"):
                    print(f"  {query['id']} r{repeat}  ERROR  {record['error'][:70]}")
                else:
                    tools = ",".join(t["name"] for t in record["tools"]) or "-"
                    print(f"  {query['id']} r{repeat}  {record['latency_ms']:7.0f}ms  "
                          f"tools=[{tools}]  {record['reply'][:44]}")
    print(f"\nRuns written to {ROOT / 'runs'}")


if __name__ == "__main__":
    asyncio.run(main())
