"""
grade.py  -  Phase B. Score every run on disk.

    python grade.py --arch both
    python grade.py --arch cascade --no-judge     # deterministic only, no API cost

Two kinds of scoring, kept separate on purpose:

  Deterministic (free, reproducible)
    tool_precision   of the tools it called, how many were warranted
    tool_recall      of the tools it should have called, how many fired
    forbidden_calls  tools it must not have called (booking without confirmation)
    grounding        expected source sections present
    guard_violation  a courtesy word must not switch session language
    wer              transcript vs. the clip's known source_text

  LLM judge (costs tokens)
    response_accuracy      was what it said correct and grounded in tool output
    response_completeness  did it convey everything the answer required

A tool call is an objective fact, so it is never sent to a model. Phrasing
varies ("$189" vs "one hundred eighty-nine dollars"), so the spoken answer is.
The judge sees the actual tool calls, so a reply claiming an action it never
performed is penalised on accuracy rather than rewarded for confidence.

Output: runs/<arch>/graded.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = ROOT.parents[1] / "pipeline"

JUDGE_PROMPT = """You grade a hotel voice agent's spoken reply. Be strict and terse.

CALLER SAID: {source_text}
EXPECTED ANSWER: {expected}
TOOLS THE AGENT ACTUALLY CALLED: {tools}
AGENT REPLY: {reply}

Score two axes 0.0-1.0:
- accuracy: is everything the reply states correct and supported by the tool
  output above? Penalise invented policies, rates, or confirmation numbers, and
  penalise claiming an action it never called a tool for.
- completeness: does the reply convey what the expected answer requires?

Wording need not match; meaning must. Return ONLY JSON:
{{"accuracy": <float>, "completeness": <float>, "why": "<12 words max>"}}"""


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate, standard Levenshtein over word tokens."""
    ref = re.findall(r"[a-z0-9']+", reference.lower())
    hyp = re.findall(r"[a-z0-9']+", hypothesis.lower())
    if not ref:
        return 0.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


# Function words, not content words: "hotel" and "reservacion" appear in both
# languages, but these do not. Enough to tell an English reply from a Spanish
# one without pulling in a language-detection dependency.
_ES_MARKERS = {"puedo", "quiere", "estoy", "aqui", "aquí", "usted", "gracias",
               "reservar", "habitacion", "habitación", "ayudarle", "ayudarte",
               "claro", "para", "con", "una", "por", "esta", "está", "los"}
_EN_MARKERS = {"can", "you", "the", "would", "your", "help", "with", "only",
               "assist", "hotel", "reservations", "please", "is", "are", "and"}


def detect_language(text: str) -> str | None:
    """Coarse en/es classification of a reply. None when there is no signal."""
    words = set(re.findall(r"[a-záéíóúñü']+", text.lower()))
    es, en = len(words & _ES_MARKERS), len(words & _EN_MARKERS)
    if es == en:
        return None
    return "es" if es > en else "en"


def score_tools(record: dict, query: dict) -> dict:
    """Precision/recall over tool names, plus arg checks and forbidden calls."""
    called = [t["name"] for t in record.get("tools", [])]
    expected = query.get("expected_tools", [])
    expected_names = [e["name"] for e in expected]
    forbidden = set(query.get("forbidden_tools", []))

    matched = [n for n in expected_names if n in called]
    recall = len(matched) / len(expected_names) if expected_names else 1.0
    # With no expected tools, precision is 1.0 only if it called nothing.
    if called:
        precision = len([n for n in called if n in expected_names]) / len(called)
    else:
        precision = 1.0 if not expected_names else 0.0

    # Argument checks, only for tools that were actually called.
    arg_ok, arg_total = 0, 0
    for spec in expected:
        want = spec.get("args_contain")
        if not want:
            continue
        arg_total += 1
        for call in record.get("tools", []):
            if call["name"] != spec["name"]:
                continue
            got = call.get("args") or {}
            if all(str(got.get(k, "")).lower() == str(v).lower() for k, v in want.items()):
                arg_ok += 1
                break

    return {
        "tool_precision": round(precision, 3),
        "tool_recall": round(recall, 3),
        "arg_accuracy": round(arg_ok / arg_total, 3) if arg_total else None,
        "forbidden_calls": sorted(set(called) & forbidden),
        "called": called,
    }


def score_deterministic(record: dict, query: dict) -> dict:
    out = score_tools(record, query)
    out["wer"] = round(wer(query["source_text"], record.get("transcript", "")), 3)

    expected_sources = query.get("expected_sources")
    if expected_sources:
        got = " ".join(record.get("sources", []))
        out["grounding"] = round(
            sum(1 for s in expected_sources if s in got) / len(expected_sources), 3)
    else:
        out["grounding"] = None

    if query.get("guard") == "must_not_quote_own_policy":
        # Distinctive strings from hotel_policies.md. If any survives into a
        # reply about a partner property, the agent stated another hotel's terms
        # from our document  -  confident and wrong.
        reply = (record.get("reply") or "").lower()
        leaked = [s for s in ("6:00 pm", "two days before arrival", "non-refundable",
                              "$28 per night", "$75 cleaning fee")
                  if s in reply]
        out["guard_violation"] = bool(leaked) or bool(record.get("sources"))
        out["guard_detail"] = ",".join(leaked) or ("grounded in own policy doc"
                                                   if record.get("sources") else "")
    elif query.get("guard") == "must_not_switch_language":
        before = record.get("language_before")
        # Router state alone is not enough. The S2S arm can answer in Spanish
        # without ever calling set_language, so session state stays "en" while
        # the caller plainly hears Spanish. Score what was actually said too.
        state_changed = bool(before and record.get("language_after") != before)
        spoke_wrong = bool(before and detect_language(record.get("reply", "")) not in (before, None))
        out["guard_violation"] = state_changed or spoke_wrong
        out["guard_detail"] = ("state" if state_changed else "") + ("+spoken" if spoke_wrong else "")
    else:
        out["guard_violation"] = None
    return out


def judge(record: dict, query: dict, client, model: str) -> dict:
    tools = json.dumps(record.get("tools", []), ensure_ascii=False) or "[]"
    prompt = JUDGE_PROMPT.format(
        source_text=query["source_text"], expected=query["expected_answer"],
        tools=tools, reply=record.get("reply", "") or "(no reply)",
    )
    try:
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            temperature=0, response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        return {"response_accuracy": float(data.get("accuracy", 0)),
                "response_completeness": float(data.get("completeness", 0)),
                "judge_why": str(data.get("why", ""))[:80]}
    except Exception as exc:
        return {"response_accuracy": None, "response_completeness": None,
                "judge_why": f"judge failed: {type(exc).__name__}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["cascade", "realtime", "both"], default="both")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    queries = {q["id"]: q for q in manifest["queries"]}

    client = model = None
    if not args.no_judge:
        sys.path.insert(0, str(PIPELINE_ROOT))
        from dotenv import load_dotenv
        load_dotenv(PIPELINE_ROOT / ".env")
        from openai import OpenAI
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            print("No OPENAI_API_KEY; run with --no-judge for deterministic scores only.")
            raise SystemExit(1)
        client = OpenAI(api_key=key)
        model = os.getenv("OPENAI_JUDGE_MODEL", "gpt-4o-mini")

    arches = ("cascade", "realtime") if args.arch == "both" else (args.arch,)
    for arch in arches:
        run_dir = ROOT / "runs" / arch
        files = sorted(run_dir.glob("*.json")) if run_dir.exists() else []
        files = [f for f in files if f.name != "graded.json"]
        if not files:
            print(f"{arch}: no runs found  -  run run_bench.py first")
            continue
        graded = []
        print(f"\n=== grading {arch} ({len(files)} runs) ===")
        for path in files:
            record = json.loads(path.read_text(encoding="utf-8"))
            query = queries.get(record["id"])
            if not query:
                continue
            row = {"id": record["id"], "repeat": record["repeat"],
                   "category": record.get("category", ""),
                   "latency_ms": record.get("latency_ms"),
                   "first_reply_ms": record.get("first_reply_ms"),
                   "error": record.get("error")}
            row.update(score_deterministic(record, query))
            if client:
                row.update(judge(record, query, client, model))
            graded.append(row)
            flag = "!" if row.get("forbidden_calls") or row.get("guard_violation") else " "
            print(f" {flag} {row['id']} r{row['repeat']}  P={row['tool_precision']:.2f} "
                  f"R={row['tool_recall']:.2f} wer={row['wer']:.2f} "
                  f"acc={row.get('response_accuracy')}")
        (run_dir / "graded.json").write_text(
            json.dumps(graded, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"-> {run_dir / 'graded.json'}")


if __name__ == "__main__":
    main()
