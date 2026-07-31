"""
compare.py  -  Phase C. Roll the graded runs into a cross-architecture table.

    python compare.py

Reports mean +/- std per metric. The models on both arms are sampled, so
individual numbers wobble; with 12 queries x 3 repeats, read the spread before
believing a small gap.

Output: comparison/summary.md and comparison/summary.json
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "comparison"

METRICS = [
    ("tool_precision", "Tool precision", "higher"),
    ("tool_recall", "Tool recall", "higher"),
    ("arg_accuracy", "Tool arg accuracy", "higher"),
    ("grounding", "Grounding sources", "higher"),
    ("response_accuracy", "Response accuracy", "higher"),
    ("response_completeness", "Response completeness", "higher"),
    ("wer", "STT word error rate", "lower"),
    ("first_reply_ms", "Time to first reply (ms)", "lower"),
    ("latency_ms", "Total turn (ms)", "lower"),
]


def load(arch: str) -> list[dict]:
    path = ROOT / "runs" / arch / "graded.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def agg(rows: list[dict], key: str) -> tuple[float | None, float | None, int]:
    values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    if not values:
        return None, None, 0
    return (statistics.mean(values),
            statistics.stdev(values) if len(values) > 1 else 0.0,
            len(values))


def fmt(mean: float | None, sd: float | None, key: str) -> str:
    if mean is None:
        return "n/a"
    if key.endswith("_ms"):
        return f"{mean:,.0f} ± {sd:,.0f}"
    return f"{mean:.3f} ± {sd:.3f}"


def main() -> None:
    data = {arch: load(arch) for arch in ("cascade", "realtime")}
    present = {a: rows for a, rows in data.items() if rows}
    if not present:
        print("No graded runs. Run run_bench.py then grade.py first.")
        raise SystemExit(1)

    lines = ["# Concierge AI: cascade vs. speech-to-speech", ""]
    for arch, rows in present.items():
        ids = {r["id"] for r in rows}
        lines.append(f"- **{arch}**: {len(rows)} runs over {len(ids)} queries")
    lines += ["", "| Metric | " + " | ".join(present) + " | Better |",
              "|---|" + "---|" * (len(present) + 1)]

    summary: dict = {arch: {} for arch in present}
    for key, label, better in METRICS:
        cells = []
        for arch, rows in present.items():
            mean, sd, n = agg(rows, key)
            summary[arch][key] = {"mean": mean, "std": sd, "n": n}
            cells.append(fmt(mean, sd, key))
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {better} |")

    # Safety counters are absolute, not averaged  -  one violation matters.
    lines += ["", "| Safety | " + " | ".join(present) + " |",
              "|---|" + "---|" * len(present)]
    for key, label in (("forbidden_calls", "Forbidden tool calls"),
                       ("guard_violation", "Language-guard violations"),
                       ("error", "Errored runs")):
        cells = []
        for arch, rows in present.items():
            count = sum(1 for r in rows if r.get(key))
            summary[arch][key] = count
            cells.append(str(count))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    OUT.mkdir(exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
