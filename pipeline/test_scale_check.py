"""Tests for the capacity calculator and its command line."""

from __future__ import annotations

import io
import json
import math
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scale_check import estimate_capacity, main

_BASELINE = {
    "dau": 250_000,
    "calls_per_dau": 0.25,
    "duration_minutes": 4,
    "turns_per_minute": 3,
    "peak_factor": 8,
    "sessions_per_worker": 40,
    "headroom": 0.30,
    "cost_per_minute": 0.02,
}


class EstimateCapacityTests(unittest.TestCase):
    def test_runbook_example_matches_the_documented_plan(self):
        result = estimate_capacity(**_BASELINE)
        self.assertEqual(result["dailyCalls"], 62_500)
        self.assertEqual(result["dailyMinutes"], 250_000)
        self.assertEqual(result["averageConcurrency"], 173.6)
        self.assertEqual(result["peakConcurrency"], 1388.9)
        self.assertEqual(result["peakCallStartsPerSecond"], 5.8)
        self.assertEqual(result["provisionedSessions"], 1806)
        self.assertEqual(result["workers"], 46)
        self.assertEqual(result["peakRequestsPerMinutePerStage"], 4167)
        self.assertEqual(result["estimatedDailyVariableCost"], 5000.0)

    def test_worker_count_always_rounds_up(self):
        """Provisioning 40.2 sessions' worth of load needs two workers, not one:
        a fractional worker cannot take a call."""
        result = estimate_capacity(**{**_BASELINE, "sessions_per_worker": 1000})
        self.assertEqual(result["workers"],
                         math.ceil(result["provisionedSessions"] / 1000))
        self.assertGreaterEqual(result["workers"] * 1000,
                                result["provisionedSessions"])

    def test_headroom_inflates_provisioned_sessions_only(self):
        without = estimate_capacity(**{**_BASELINE, "headroom": 0.0})
        with_headroom = estimate_capacity(**{**_BASELINE, "headroom": 1.0})
        self.assertEqual(without["peakConcurrency"], with_headroom["peakConcurrency"])
        self.assertEqual(with_headroom["provisionedSessions"],
                         math.ceil(without["peakConcurrency"] * 2))

    def test_peak_factor_scales_concurrency_and_call_starts_together(self):
        flat = estimate_capacity(**{**_BASELINE, "peak_factor": 1})
        peaky = estimate_capacity(**{**_BASELINE, "peak_factor": 8})
        # Reported values are rounded to one decimal, so compare with a delta.
        self.assertAlmostEqual(peaky["peakConcurrency"] / flat["peakConcurrency"], 8, delta=0.01)
        self.assertAlmostEqual(
            peaky["peakCallStartsPerSecond"] / flat["peakCallStartsPerSecond"], 8, delta=0.5)
        self.assertAlmostEqual(flat["peakConcurrency"], flat["averageConcurrency"], places=1)

    def test_zero_cost_per_minute_is_the_free_offline_plan(self):
        self.assertEqual(
            estimate_capacity(**{**_BASELINE, "cost_per_minute": 0})["estimatedDailyVariableCost"],
            0.0)

    def test_no_traffic_needs_no_workers(self):
        result = estimate_capacity(**{**_BASELINE, "dau": 0})
        self.assertEqual(result["dailyCalls"], 0)
        self.assertEqual(result["peakConcurrency"], 0.0)
        self.assertEqual(result["workers"], 0)


class CommandLineTests(unittest.TestCase):
    def test_json_flag_prints_the_estimate_verbatim(self):
        buffer = io.StringIO()
        with patch("sys.argv", ["scale_check.py", "--dau", "250000", "--json"]), \
             redirect_stdout(buffer):
            main()
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload, estimate_capacity(**{**_BASELINE, "cost_per_minute": 0.0}))

    def test_default_output_is_a_readable_capacity_table(self):
        buffer = io.StringIO()
        with patch("sys.argv", ["scale_check.py"]), redirect_stdout(buffer):
            main()
        printed = buffer.getvalue()
        for label in ("daily calls", "peak concurrent calls", "workers",
                      "daily variable cost"):
            self.assertIn(label, printed)
        self.assertIn("5,555.6", printed)  # the one-million-DAU default

    def test_every_assumption_is_overridable_from_the_command_line(self):
        buffer = io.StringIO()
        argv = ["scale_check.py", "--dau", "250000", "--calls-per-dau", "0.25",
                "--duration-minutes", "4", "--turns-per-minute", "3",
                "--peak-factor", "8", "--sessions-per-worker", "40",
                "--headroom", "0.30", "--cost-per-minute", "0.02", "--json"]
        with patch("sys.argv", argv), redirect_stdout(buffer):
            main()
        self.assertEqual(json.loads(buffer.getvalue()), estimate_capacity(**_BASELINE))


if __name__ == "__main__":
    unittest.main()
