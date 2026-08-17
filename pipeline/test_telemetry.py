"""Tests for turn telemetry: redaction, span timing, JSONL output, and the
terminal summary.

Redaction is the reason this module exists, so the tests cover the nested and
list-valued cases as well as the flat one: a trace that leaks a guest's name
into a log file is a privacy incident, not a formatting bug.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from telemetry import TurnTrace, _sanitize, format_trace, write_trace


class SanitizeTests(unittest.TestCase):
    def test_identifying_keys_are_replaced_at_any_depth(self):
        cleaned = _sanitize({
            "guest_name": "Priya Shah",
            "booking": {"contact": "priya@example.com", "phone_number": "+1555",
                        "check_in": "August 12"},
            "party": [{"name": "Priya"}, {"email": "priya@example.com"}],
        })
        self.assertEqual(cleaned["guest_name"], "[REDACTED]")
        self.assertEqual(cleaned["booking"]["contact"], "[REDACTED]")
        self.assertEqual(cleaned["booking"]["phone_number"], "[REDACTED]")
        self.assertEqual(cleaned["booking"]["check_in"], "August 12")
        self.assertEqual(cleaned["party"][0]["name"], "[REDACTED]")

    def test_key_matching_ignores_case(self):
        self.assertEqual(_sanitize({"Guest_Name": "Priya"})["Guest_Name"], "[REDACTED]")

    def test_caller_content_is_replaced_by_its_length_by_default(self):
        cleaned = _sanitize({"transcript": "I need a room", "query": "pets"})
        self.assertEqual(cleaned["transcript"], "[OMITTED:13]")
        self.assertEqual(cleaned["query"], "[OMITTED:4]")

    def test_content_can_be_opted_into_for_local_debugging(self):
        with patch.dict(os.environ, {"TELEMETRY_INCLUDE_CONTENT": "TRUE"}):
            self.assertEqual(_sanitize({"text": "I need a room"})["text"], "I need a room")

    def test_tuples_become_lists_and_scalars_pass_through(self):
        self.assertEqual(_sanitize({"codes": (1, 2)})["codes"], [1, 2])
        self.assertEqual(_sanitize({"turns": 3, "ok": True, "ratio": 0.5}),
                         {"turns": 3, "ok": True, "ratio": 0.5})


class TurnTraceTests(unittest.TestCase):
    def test_identifiers_are_generated_when_not_supplied(self):
        trace = TurnTrace()
        self.assertTrue(trace.session_id.startswith("session-"))
        self.assertTrue(trace.turn_id.startswith("turn-"))
        self.assertNotEqual(TurnTrace().trace_id, trace.trace_id)

    def test_events_are_ordered_and_stamped_with_an_offset(self):
        trace = TurnTrace(session_id="s", turn_id="t")
        trace.event("stt.started")
        trace.event("stt.completed", model="whisper-1")
        self.assertEqual([event["name"] for event in trace.events],
                         ["stt.started", "stt.completed"])
        self.assertLessEqual(trace.events[0]["offsetMs"], trace.events[1]["offsetMs"])
        self.assertEqual(trace.events[1]["attributes"], {"model": "whisper-1"})

    def test_a_span_brackets_the_stage_and_records_its_duration(self):
        trace = TurnTrace()
        with trace.span("llm", model="mock-llm"):
            pass
        self.assertEqual([event["name"] for event in trace.events],
                         ["llm.started", "llm.completed"])
        self.assertIn("llm", trace.timings)
        self.assertEqual(trace.events[0]["attributes"], {"model": "mock-llm"})

    def test_repeated_spans_accumulate_into_one_stage_timing(self):
        trace = TurnTrace()
        with trace.span("tools"):
            pass
        first = trace.timings["tools"]
        with trace.span("tools"):
            pass
        self.assertGreaterEqual(trace.timings["tools"], first)
        self.assertEqual(len([e for e in trace.events if e["name"] == "tools.completed"]), 2)

    def test_a_failing_span_records_the_error_and_re_raises(self):
        trace = TurnTrace()
        with self.assertRaises(ValueError):
            with trace.span("retrieval"):
                raise ValueError("no index")
        names = [event["name"] for event in trace.events]
        self.assertEqual(names, ["retrieval.started", "retrieval.failed",
                                 "retrieval.completed"])
        failure = trace.events[1]["attributes"]
        self.assertEqual(failure["error"], "ValueError")
        self.assertEqual(failure["message"], "[OMITTED:8]")  # content, so omitted
        self.assertIn("retrieval", trace.timings)  # the partial cost is still counted

    def test_set_timing_records_a_stage_measured_elsewhere(self):
        trace = TurnTrace()
        trace.set_timing("capture", 1234.567)
        self.assertEqual(trace.timings["capture"], 1234.6)

    def test_finish_closes_the_turn_exactly_once(self):
        trace = TurnTrace()
        payload = trace.finish(action="transfer", language="es")
        again = trace.finish(sources=["hotel_policies.md#Pets"])
        completions = [e for e in again["events"] if e["name"] == "turn.completed"]
        self.assertEqual(len(completions), 1)
        self.assertEqual(payload["attributes"]["action"], "transfer")
        self.assertEqual(again["attributes"]["sources"], ["hotel_policies.md#Pets"])

    def test_the_payload_carries_the_schema_the_consumers_read(self):
        trace = TurnTrace(session_id="s", turn_id="t")
        payload = trace.finish(language="en")
        self.assertEqual(payload["schemaVersion"], "1.0")
        self.assertEqual(payload["sessionId"], "s")
        self.assertEqual(payload["turnId"], "t")
        self.assertEqual(payload["traceId"], trace.trace_id)
        self.assertGreaterEqual(payload["totalMs"], 0)
        self.assertEqual(set(payload), {"schemaVersion", "traceId", "sessionId", "turnId",
                                        "startedAt", "totalMs", "timings", "attributes",
                                        "events"})


class WriteTraceTests(unittest.TestCase):
    def test_nothing_is_written_without_a_configured_destination(self):
        with patch.dict(os.environ, {"TELEMETRY_JSONL": "   "}), \
             patch("pathlib.Path.open") as open_file:
            write_trace(TurnTrace())
        open_file.assert_not_called()

    def test_traces_append_as_one_json_object_per_line(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "nested" / "voice-events.jsonl"
            with patch.dict(os.environ, {"TELEMETRY_JSONL": str(destination)}):
                write_trace(TurnTrace(session_id="s", turn_id="one"))
                write_trace(TurnTrace(session_id="s", turn_id="two").to_dict())
            lines = destination.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual([json.loads(line)["turnId"] for line in lines], ["one", "two"])

    def test_non_ascii_is_escaped_so_the_file_stays_portable(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "voice-events.jsonl"
            trace = TurnTrace(session_id="s", turn_id="t")
            trace.event("tool.result", city="Málaga")
            with patch.dict(os.environ, {"TELEMETRY_JSONL": str(destination)}):
                write_trace(trace)
            raw = destination.read_text(encoding="utf-8")
        self.assertIn("M\\u00e1laga", raw)
        self.assertEqual(json.loads(raw)["events"][0]["attributes"]["city"], "Málaga")


class FormatTraceTests(unittest.TestCase):
    def test_stages_print_in_pipeline_order_and_skip_the_unmeasured(self):
        trace = TurnTrace()
        trace.set_timing("tts", 90.0)
        trace.set_timing("stt", 310.0)
        trace.set_timing("llm", 420.0)
        printed = format_trace(trace.finish(language="es"))
        self.assertLess(printed.index("stt"), printed.index("llm"))
        self.assertLess(printed.index("llm"), printed.index("tts"))
        self.assertNotIn("capture", printed)
        self.assertIn("TOTAL", printed)
        self.assertIn("language     es", printed)

    def test_a_plain_dictionary_is_accepted_and_language_is_optional(self):
        printed = format_trace({"timings": {"stt": 12.0}, "totalMs": 34.5})
        self.assertIn("stt", printed)
        self.assertNotIn("language", printed)

    def test_an_empty_payload_still_prints_a_total(self):
        self.assertIn("TOTAL", format_trace({}))


if __name__ == "__main__":
    unittest.main()
