"""Regression tests for the shared utilities the entry points now depend on."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import livekit_config
from ttl_cache import MISSING, TTLCache


class TTLCacheTests(unittest.TestCase):
    def test_value_is_returned_before_expiry_and_dropped_after(self):
        cache = TTLCache(ttl_seconds=60)
        cache.set("paris", {"latitude": 48.85})
        self.assertEqual(cache.get("paris"), {"latitude": 48.85})

        cache.ttl_seconds = 0
        self.assertIsNone(cache.get("paris"))

    def test_cached_none_is_distinguishable_from_a_miss(self):
        """geocode() caches failed lookups, so None must survive a round trip."""
        cache = TTLCache(ttl_seconds=60)
        cache.set("nowhere", None)
        self.assertIsNone(cache.get("nowhere", MISSING))
        self.assertIs(cache.get("elsewhere", MISSING), MISSING)

    def test_get_or_call_produces_once(self):
        cache = TTLCache(ttl_seconds=60)
        calls = []

        def produce():
            calls.append(1)
            return "value"

        self.assertEqual(cache.get_or_call("k", produce), "value")
        self.assertEqual(cache.get_or_call("k", produce), "value")
        self.assertEqual(len(calls), 1)


class LiveKitConfigTests(unittest.TestCase):
    def test_http_urls_become_websocket_urls(self):
        cases = {
            "http://localhost:7880": "ws://localhost:7880",
            "https://demo.livekit.cloud": "wss://demo.livekit.cloud",
            "wss://demo.livekit.cloud": "wss://demo.livekit.cloud",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw), patch.dict(os.environ, {"LIVEKIT_URL": raw}):
                self.assertEqual(livekit_config.websocket_url(), expected)

    def test_missing_settings_fall_back_to_local_defaults(self):
        with patch.dict(os.environ, {"LIVEKIT_ROOM": ""}):
            self.assertEqual(livekit_config.room(), "concierge-demo-room")

    def test_real_secret_is_not_treated_as_the_dev_secret(self):
        with patch.dict(os.environ, {"LIVEKIT_API_SECRET": "a-real-production-secret"}):
            self.assertFalse(livekit_config.using_dev_secret())


if __name__ == "__main__":
    unittest.main()
