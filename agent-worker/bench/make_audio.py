"""
make_audio.py  -  generate one WAV per manifest query.

Both architectures must hear byte-identical audio or the comparison measures the
clips instead of the architecture. Synthesis is local (Windows SAPI, macOS `say`,
espeak elsewhere) so regenerating costs nothing and needs no API key.

    python make_audio.py            # only missing clips
    python make_audio.py --force    # regenerate all

Output: audio/<id>.wav, 16 kHz mono PCM16.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIO = ROOT / "audio"
TARGET_RATE = 16000


def _synth_windows(text: str, out: Path) -> None:
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f'$s.SetOutputToWaveFile("{out}"); $s.Speak([Console]::In.ReadToEnd()); $s.Dispose()'
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        input=text.encode("utf-8"), check=True, capture_output=True,
    )


def _synth_macos(text: str, out: Path) -> None:
    subprocess.run(["say", "-o", str(out), "--data-format=LEI16@16000", text], check=True)


def _synth_linux(text: str, out: Path) -> None:
    subprocess.run(["espeak", "-w", str(out), text], check=True)


def synth(text: str, out: Path) -> None:
    system = platform.system()
    if system == "Windows":
        _synth_windows(text, out)
    elif system == "Darwin":
        _synth_macos(text, out)
    else:
        _synth_linux(text, out)


def to_16k_mono(path: Path) -> None:
    """Normalize to 16 kHz mono PCM16  -  what the STT stage expects, and what
    keeps the two arms comparable. Uses audioop when the platform voice differs."""
    with wave.open(str(path), "rb") as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    if params.nchannels == 1 and params.framerate == TARGET_RATE and params.sampwidth == 2:
        return
    try:
        import audioop  # removed in 3.13 stdlib; provided by audioop-lts
    except ImportError:
        print(f"  ! {path.name}: {params.framerate} Hz / {params.nchannels}ch "
              f"(install audioop-lts to normalize)", file=sys.stderr)
        return
    if params.sampwidth != 2:
        frames = audioop.lin2lin(frames, params.sampwidth, 2)
    if params.nchannels == 2:
        frames = audioop.tomono(frames, 2, 0.5, 0.5)
    if params.framerate != TARGET_RATE:
        frames, _ = audioop.ratecv(frames, 2, 1, params.framerate, TARGET_RATE, None)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_RATE)
        w.writeframes(frames)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="regenerate existing clips")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    AUDIO.mkdir(exist_ok=True)
    made = skipped = 0
    for query in manifest["queries"]:
        out = AUDIO / f"{query['id']}.wav"
        if out.exists() and not args.force:
            skipped += 1
            continue
        synth(query["source_text"], out)
        to_16k_mono(out)
        with wave.open(str(out), "rb") as w:
            seconds = w.getnframes() / w.getframerate()
        print(f"  {query['id']}  {seconds:4.1f}s  {query['source_text'][:52]}")
        made += 1
    print(f"\n{made} generated, {skipped} already present -> {AUDIO}")


if __name__ == "__main__":
    main()
