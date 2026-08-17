"""Offline tests for the Open-Meteo weather tool.

Every upstream call is stubbed: these tests must never touch the network. The
module imports `httpx` lazily inside each request, so a stub module is injected
into `sys.modules` instead of patching the real client - the offline paths of
this repo do not install an HTTP client at all, and these tests must still run
there. The module-level caches are cleared per test, otherwise one test's stub
answer would satisfy the next test's lookup.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

os.environ["PROVIDER"] = "mock"

import weather
from weather import _condition, destination_weather, geocode


def _response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(json=lambda: payload, raise_for_status=lambda: None)


@contextmanager
def stub_httpx(**get_kwargs):
    """Patch in an `httpx` stand-in and yield its `get` mock.

    Reads like `stub_httpx()` at the call site, but works whether or not
    an HTTP client is installed.
    """
    module = MagicMock()
    module.get = MagicMock(**get_kwargs)
    with patch.dict("sys.modules", {"httpx": module}):
        yield module.get


_SF_GEO = {"results": [{"name": "San Francisco", "country_code": "US",
                        "latitude": 37.77, "longitude": -122.42}]}


class ConditionTests(unittest.TestCase):
    def test_known_codes_become_spoken_phrases(self):
        self.assertEqual(_condition(0), "clear")
        self.assertEqual(_condition(65), "heavy rain")
        self.assertEqual(_condition("95"), "thunderstorms")

    def test_unknown_or_missing_code_falls_back_to_mixed(self):
        for code in (7, None, "sunny", object()):
            with self.subTest(code=code):
                self.assertEqual(_condition(code), "mixed")


class GeocodeTests(unittest.TestCase):
    def setUp(self):
        weather._GEO_CACHE.clear()

    def test_blank_city_never_calls_upstream(self):
        with stub_httpx() as get:
            self.assertIsNone(geocode(""))
            self.assertIsNone(geocode("   "))
        get.assert_not_called()

    def test_first_result_is_normalized_and_cached(self):
        with stub_httpx(return_value=_response(_SF_GEO)) as get:
            found = geocode("San Francisco")
            self.assertEqual(found, {"name": "San Francisco", "country": "US",
                                     "latitude": 37.77, "longitude": -122.42})
            # Case and whitespace collapse to the same cache key.
            self.assertEqual(geocode("  san   francisco "), found)
        self.assertEqual(get.call_count, 1)

    def test_empty_result_list_is_a_cached_miss(self):
        with stub_httpx(return_value=_response({"results": []})) as get:
            self.assertIsNone(geocode("Atlantis"))
            self.assertIsNone(geocode("Atlantis"))
        self.assertEqual(get.call_count, 1)

    def test_transport_failure_never_becomes_an_invented_location(self):
        with stub_httpx(side_effect=RuntimeError("boom")):
            self.assertIsNone(geocode("San Francisco"))

    def test_expired_cache_entry_is_refetched(self):
        with stub_httpx(return_value=_response(_SF_GEO)) as get:
            geocode("San Francisco")
            stamp, value = weather._GEO_CACHE["san francisco"]
            weather._GEO_CACHE["san francisco"] = (stamp - weather._CACHE_TTL - 1, value)
            geocode("San Francisco")
        self.assertEqual(get.call_count, 2)


class DestinationWeatherTests(unittest.TestCase):
    def setUp(self):
        weather._GEO_CACHE.clear()
        weather._WX_CACHE.clear()

    def test_missing_destination_asks_the_caller(self):
        with stub_httpx() as get:
            reply = destination_weather("  ")
        get.assert_not_called()
        self.assertIn("which destination", reply["result"])

    def test_unresolvable_city_asks_for_confirmation(self):
        with patch("weather.geocode", return_value=None):
            reply = destination_weather("Atlantis")
        self.assertIn("could not find a place called Atlantis", reply["result"])

    def test_geocode_hit_without_coordinates_is_treated_as_a_miss(self):
        with patch("weather.geocode", return_value={"name": "Nowhere", "latitude": None}):
            reply = destination_weather("Nowhere")
        self.assertIn("could not find", reply["result"])

    def test_forecast_outage_keeps_the_booking_moving(self):
        with patch("weather.geocode", return_value={"name": "San Francisco", "country": "US",
                                                    "latitude": 37.77, "longitude": -122.42}), \
             stub_httpx(side_effect=TimeoutError("slow")):
            reply = destination_weather("San Francisco")
        self.assertIn("forecast service is unavailable", reply["result"])
        self.assertIn("TimeoutError", reply["result"])
        self.assertIn("Continue with the booking", reply["result"])

    def test_empty_daily_block_is_reported_rather_than_guessed(self):
        with patch("weather.geocode", return_value={"name": "San Francisco", "country": "US",
                                                    "latitude": 37.77, "longitude": -122.42}), \
             stub_httpx(return_value=_response({"daily": {}})):
            reply = destination_weather("San Francisco")
        self.assertEqual(reply["result"], "No forecast was returned for San Francisco.")

    def test_spoken_summary_leads_with_today_and_names_the_wettest_day(self):
        daily = {"daily": {
            "time": ["2026-08-17", "2026-08-18", "2026-08-19"],
            "temperature_2m_max": [72.4, 70.0, 68.2],
            "temperature_2m_min": [58.6, 57.1, 55.0],
            "precipitation_probability_max": [10, 80, 25],
            "weather_code": [2, 61, 3],
        }}
        with patch("weather.geocode", return_value={"name": "San Francisco", "country": "US",
                                                    "latitude": 37.77, "longitude": -122.42}), \
             stub_httpx(return_value=_response(daily)):
            reply = destination_weather("San Francisco", days=3)

        self.assertIn("San Francisco, US", reply["result"])
        self.assertIn("partly cloudy, around 72 degrees and down to 59", reply["result"])
        self.assertIn("80 percent chance of precipitation on 2026-08-18", reply["result"])
        self.assertEqual(reply["location"], "San Francisco, US")
        self.assertEqual(len(reply["days"]), 3)
        self.assertEqual(reply["days"][1]["condition"], "rainy")
        self.assertEqual(reply["days"][0]["high"], 72.4)

    def test_dry_week_omits_the_precipitation_sentence(self):
        daily = {"daily": {
            "time": ["2026-08-17", "2026-08-18"],
            "temperature_2m_max": [80.0, 81.0],
            "temperature_2m_min": [60.0, 61.0],
            "precipitation_probability_max": [5, 20],
            "weather_code": [0, 1],
        }}
        with patch("weather.geocode", return_value={"name": "Phoenix", "country": "",
                                                    "latitude": 33.4, "longitude": -112.0}), \
             stub_httpx(return_value=_response(daily)):
            reply = destination_weather("Phoenix")
        self.assertNotIn("precipitation", reply["result"])
        self.assertEqual(reply["location"], "Phoenix")  # no country suffix

    def test_celsius_units_are_spoken_explicitly(self):
        daily = {"daily": {
            "time": ["2026-08-17"],
            "temperature_2m_max": [22.0],
            "temperature_2m_min": [14.0],
            "precipitation_probability_max": [],
            "weather_code": [3],
        }}
        with patch.dict(os.environ, {"WEATHER_UNITS": "celsius"}), \
             patch("weather.geocode", return_value={"name": "Paris", "country": "FR",
                                                    "latitude": 48.85, "longitude": 2.35}), \
             stub_httpx(return_value=_response(daily)):
            reply = destination_weather("Paris", days=1)
        self.assertIn("around 22 degrees Celsius and down to 14", reply["result"])

    def test_short_daily_arrays_do_not_raise(self):
        """Upstream can return fewer values than dates; missing entries are None
        rather than an IndexError mid-call."""
        daily = {"daily": {
            "time": ["2026-08-17", "2026-08-18"],
            "temperature_2m_max": [70.0],
            "temperature_2m_min": [50.0],
            "precipitation_probability_max": [0],
            "weather_code": [0],
        }}
        with patch("weather.geocode", return_value={"name": "Denver", "country": "US",
                                                    "latitude": 39.7, "longitude": -105.0}), \
             stub_httpx(return_value=_response(daily)):
            reply = destination_weather("Denver", days=2)
        self.assertEqual(reply["days"][1],
                         {"date": "2026-08-18", "high": None, "low": None,
                          "precipitation": None, "condition": "mixed"})

    def test_day_count_is_clamped_to_the_supported_window(self):
        place = {"name": "Tokyo", "country": "JP", "latitude": 35.7, "longitude": 139.7}
        daily = {"daily": {"time": ["2026-08-17"], "temperature_2m_max": [88.0],
                           "temperature_2m_min": [74.0],
                           "precipitation_probability_max": [0], "weather_code": [0]}}
        # 0 and None are falsy, so both take the three-day default; -5 clamps up.
        for requested, expected in ((0, 3), (None, 3), (99, 7), (-5, 1)):
            with self.subTest(requested=requested):
                weather._WX_CACHE.clear()
                with patch("weather.geocode", return_value=place), \
                     stub_httpx(return_value=_response(daily)) as get:
                    destination_weather("Tokyo", days=requested)
                self.assertEqual(get.call_args.kwargs["params"]["forecast_days"], expected)

    def test_forecast_is_cached_per_coordinate_and_day_count(self):
        place = {"name": "Tokyo", "country": "JP", "latitude": 35.7, "longitude": 139.7}
        daily = {"daily": {"time": ["2026-08-17"], "temperature_2m_max": [88.0],
                           "temperature_2m_min": [74.0],
                           "precipitation_probability_max": [0], "weather_code": [0]}}
        with patch("weather.geocode", return_value=place), \
             stub_httpx(return_value=_response(daily)) as get:
            destination_weather("Tokyo", days=2)
            destination_weather("Tokyo", days=2)
            self.assertEqual(get.call_count, 1)
            destination_weather("Tokyo", days=3)
            self.assertEqual(get.call_count, 2)


if __name__ == "__main__":
    unittest.main()
