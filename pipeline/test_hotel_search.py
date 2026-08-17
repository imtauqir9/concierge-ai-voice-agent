"""Offline tests for partner hotel search: fixtures, filters, spoken shape, and
the live SerpAPI adaptor.

The live backend is exercised without a network client: `hotel_search` imports
`httpx` lazily, so a stub module is injected into `sys.modules`. `_decorate`
calls the weather geocoder, which is patched everywhere so no test can reach
Open-Meteo either.
"""

from __future__ import annotations

import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ["PROVIDER"] = "mock"

import hotel_search
from hotel_search import (
    _backend,
    _decorate,
    _generated_search,
    _mock_search,
    _normalize_serpapi,
    _photo_for,
    _serpapi_search,
    search_hotels,
)

_PLACE = {"name": "San Francisco", "country": "US",
          "latitude": 37.77, "longitude": -122.42}


def _response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(json=lambda: payload, raise_for_status=lambda: None)


@contextmanager
def stub_httpx(**get_kwargs):
    """Patch in an `httpx` stand-in and yield its `get` mock."""
    module = MagicMock()
    module.get = MagicMock(**get_kwargs)
    with patch.dict("sys.modules", {"httpx": module}):
        yield module.get


@contextmanager
def stub_geocode(place=_PLACE):
    with patch("weather.geocode", return_value=place) as geocode:
        yield geocode


class BackendSelectionTests(unittest.TestCase):
    def test_backend_defaults_to_mock_and_is_case_insensitive(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SEARCH_BACKEND", None)
            self.assertEqual(_backend(), "mock")
        with patch.dict(os.environ, {"SEARCH_BACKEND": "SerpAPI"}):
            self.assertEqual(_backend(), "serpapi")


class FixtureTests(unittest.TestCase):
    def setUp(self):
        hotel_search._CACHE.clear()

    def test_curated_city_keeps_its_exact_names_and_prices(self):
        """Evals and the benchmark assert on these, so they must not be
        generated."""
        with stub_geocode():
            found = _mock_search("San Francisco")
        self.assertEqual([p["name"] for p in found][:2],
                         ["Harborview Union Square", "The Presidio Garden Inn"])
        self.assertEqual(found[0]["price"], 219)

    def test_curated_lookup_matches_on_a_substring_either_way(self):
        with stub_geocode():
            self.assertTrue(_mock_search("downtown chicago"))
            self.assertTrue(_mock_search("new"))

    def test_fixtures_are_copied_so_decoration_cannot_mutate_them(self):
        with stub_geocode():
            _mock_search("Chicago")
        for room in hotel_search._MOCK_PROPERTIES["chicago"]:
            self.assertNotIn("photo", room)
            self.assertNotIn("latitude", room)

    def test_uncovered_city_is_generated_rather_than_empty(self):
        with stub_geocode():
            found = _mock_search("Austin")
        self.assertEqual(len(found), len(hotel_search._GENERATED_TEMPLATES))
        self.assertIn("Austin Grand Hotel", [p["name"] for p in found])

    def test_blank_city_falls_through_to_the_first_curated_city(self):
        """An empty key is a substring of every curated city, so the lookup
        matches the first fixture rather than returning nothing. Callers only
        reach here through `search_hotels`, which rejects a blank city first."""
        with stub_geocode():
            found = _mock_search("   ")
        self.assertEqual(found[0]["name"], "Harborview Union Square")

    def test_generated_results_are_stable_across_calls(self):
        self.assertEqual(_generated_search("austin"), _generated_search("Austin"))
        self.assertNotEqual([p["price"] for p in _generated_search("austin")],
                            [p["price"] for p in _generated_search("boise")])

    def test_generated_results_carry_plausible_fields(self):
        for room in _generated_search("austin"):
            with self.subTest(name=room["name"]):
                self.assertGreater(room["price"], 0)
                self.assertLessEqual(room["rating"], 4.7)
                self.assertGreater(room["rating"], 3.0)
                self.assertIn(room["area"], {"City Centre", "Old Town"})

    def test_photo_seed_is_stable_per_property_name(self):
        self.assertEqual(_photo_for("Nob Hill Grand"), _photo_for("Nob Hill Grand"))
        self.assertNotEqual(_photo_for("Nob Hill Grand"), _photo_for("Loop Riverside Hotel"))
        self.assertTrue(_photo_for("Nob Hill Grand").startswith("https://picsum.photos/seed/"))


class DecorationTests(unittest.TestCase):
    def test_pins_are_nudged_apart_so_they_do_not_stack(self):
        properties = [{"name": "A"}, {"name": "B"}, {"name": "C"}]
        with stub_geocode():
            decorated = _decorate(properties, "san francisco")
        latitudes = [p["latitude"] for p in decorated]
        self.assertEqual(len(set(latitudes)), 3)
        self.assertEqual(decorated[2]["latitude"], 37.77)  # index 2 sits on the city
        self.assertTrue(all("photo" in p for p in decorated))

    def test_existing_photo_and_coordinates_are_left_alone(self):
        properties = [{"name": "A", "photo": "real.jpg", "latitude": 1.0, "longitude": 2.0}]
        with stub_geocode():
            decorated = _decorate(properties, "san francisco")
        self.assertEqual(decorated[0]["photo"], "real.jpg")
        self.assertEqual(decorated[0]["latitude"], 1.0)

    def test_failed_geocode_still_yields_renderable_cards(self):
        with stub_geocode(place=None):
            decorated = _decorate([{"name": "A"}], "atlantis")
        self.assertIn("photo", decorated[0])
        self.assertNotIn("latitude", decorated[0])


class SerpApiTests(unittest.TestCase):
    def test_missing_key_is_a_clear_configuration_error(self):
        with patch.dict(os.environ, {}, clear=False), stub_httpx():
            os.environ.pop("SERPAPI_API_KEY", None)
            with self.assertRaises(RuntimeError) as caught:
                _serpapi_search("San Francisco", "2026-08-12", "2026-08-14", 2)
        self.assertIn("SERPAPI_API_KEY", str(caught.exception))

    def test_query_parameters_are_sent_in_the_provider_dialect(self):
        payload = {"properties": [{"name": "Live Hotel",
                                   "rate_per_night": {"extracted_lowest": 210}}]}
        with patch.dict(os.environ, {"SERPAPI_API_KEY": "test-key",
                                     "SEARCH_CURRENCY": "EUR"}), \
             stub_httpx(return_value=_response(payload)) as get:
            found = _serpapi_search("San Francisco", "2026-08-12", "2026-08-14", 0)
        params = get.call_args.kwargs["params"]
        self.assertEqual(params["engine"], "google_hotels")
        self.assertEqual(params["check_in_date"], "2026-08-12")
        self.assertEqual(params["currency"], "EUR")
        self.assertEqual(params["adults"], 1)  # zero guests is still one adult
        self.assertEqual(found[0]["name"], "Live Hotel")

    def test_transient_failure_is_retried_then_reported(self):
        with patch.dict(os.environ, {"SERPAPI_API_KEY": "test-key"}), \
             patch("time.sleep") as sleep, \
             stub_httpx(side_effect=TimeoutError("slow")) as get:
            with self.assertRaises(RuntimeError) as caught:
                _serpapi_search("San Francisco", "2026-08-12", "2026-08-14", 2)
        self.assertEqual(get.call_count, hotel_search._MAX_RETRIES + 1)
        self.assertEqual(sleep.call_count, hotel_search._MAX_RETRIES)
        self.assertIn("TimeoutError", str(caught.exception))

    def test_a_retry_that_succeeds_returns_results(self):
        payload = {"properties": [{"name": "Live Hotel",
                                   "rate_per_night": {"extracted_lowest": 210}}]}
        with patch.dict(os.environ, {"SERPAPI_API_KEY": "test-key"}), \
             patch("time.sleep"), \
             stub_httpx(side_effect=[TimeoutError("slow"), _response(payload)]):
            found = _serpapi_search("San Francisco", "2026-08-12", "2026-08-14", 2)
        self.assertEqual(len(found), 1)

    def test_properties_without_a_nightly_rate_are_dropped(self):
        """A rate is the point of the answer, so a property without one is not
        worth speaking."""
        payload = {"properties": [
            {"name": "No Rate Inn"},
            {"name": "Rate Missing", "rate_per_night": {}},
            {"name": "Priced Hotel", "rate_per_night": {"extracted_lowest": 199.6},
             "overall_rating": 4.2, "hotel_class": 4,
             "nearby_places": [{"name": "Union Square"}],
             "images": [{"thumbnail": "thumb.jpg"}],
             "gps_coordinates": {"latitude": 37.7, "longitude": -122.4}},
        ]}
        normalized = _normalize_serpapi(payload)
        self.assertEqual([p["name"] for p in normalized], ["Priced Hotel"])
        self.assertEqual(normalized[0], {
            "name": "Priced Hotel", "price": 199, "rating": 4.2, "stars": 4,
            "area": "Union Square", "photo": "thumb.jpg",
            "latitude": 37.7, "longitude": -122.4,
        })

    def test_sparse_payload_is_read_defensively(self):
        payload = {"properties": [{"rate_per_night": {"extracted_lowest": 120}}]}
        normalized = _normalize_serpapi(payload)
        self.assertEqual(normalized[0]["name"], "Unnamed property")
        self.assertIsNone(normalized[0]["area"])
        self.assertIsNone(normalized[0]["photo"])
        self.assertIsNone(normalized[0]["latitude"])

    def test_missing_properties_key_yields_no_results(self):
        self.assertEqual(_normalize_serpapi({}), [])
        self.assertEqual(_normalize_serpapi({"properties": None}), [])


class SearchHotelsTests(unittest.TestCase):
    def setUp(self):
        hotel_search._CACHE.clear()

    def test_missing_city_asks_the_caller(self):
        self.assertIn("which city", search_hotels("  ", "2026-08-12", "2026-08-14")["result"])

    def test_spoken_reply_names_two_cheapest_and_defers_the_rest_to_screen(self):
        with stub_geocode():
            reply = search_hotels("San Francisco", "2026-08-12", "2026-08-14")
        self.assertIn("Market Street Suites at $149", reply["result"])
        self.assertIn("The Presidio Garden Inn at $178", reply["result"])
        self.assertNotIn("Nob Hill Grand", reply["result"])
        self.assertIn("I have 2 more on your screen.", reply["result"])
        self.assertEqual([p["price"] for p in reply["properties"]], [149, 178, 219, 342])

    def test_short_shortlist_omits_the_screen_sentence(self):
        with stub_geocode():
            reply = search_hotels("San Francisco", "2026-08-12", "2026-08-14", max_price=180)
        self.assertNotIn("on your screen", reply["result"])
        self.assertEqual(len(reply["properties"]), 2)

    def test_filters_apply_to_price_and_rating(self):
        with stub_geocode():
            reply = search_hotels("Chicago", "2026-08-12", "2026-08-14",
                                  max_price=200, min_rating=4.2)
        self.assertEqual([p["name"] for p in reply["properties"]], ["Loop Riverside Hotel"])

    def test_impossible_filters_quote_the_lowest_rate_instead_of_nothing(self):
        with stub_geocode():
            reply = search_hotels("Chicago", "2026-08-12", "2026-08-14", max_price=50)
        self.assertIn("lowest nightly rate is $131", reply["result"])
        self.assertEqual(reply["properties"], [])

    def test_empty_backend_result_suggests_other_dates_or_a_nearby_city(self):
        with patch("hotel_search._mock_search", return_value=[]):
            reply = search_hotels("Atlantis", "2026-08-12", "2026-08-14")
        self.assertIn("No bookable properties", reply["result"])
        self.assertIn("different dates", reply["result"])

    def test_backend_failure_offers_a_transfer_rather_than_an_invented_hotel(self):
        with patch.dict(os.environ, {"SEARCH_BACKEND": "serpapi"}), \
             patch("hotel_search._serpapi_search",
                   side_effect=RuntimeError("hotel search failed: TimeoutError")):
            reply = search_hotels("San Francisco", "2026-08-12", "2026-08-14")
        self.assertIn("Hotel search is unavailable", reply["result"])
        self.assertIn("transfer", reply["result"])
        self.assertNotIn("properties", reply)

    def test_identical_parameters_hit_the_cache(self):
        with stub_geocode(), patch("hotel_search._mock_search",
                                   wraps=hotel_search._mock_search) as search:
            search_hotels("San Francisco", "2026-08-12", "2026-08-14")
            search_hotels("san francisco", "2026-08-12", "2026-08-14")
            self.assertEqual(search.call_count, 1)
            search_hotels("San Francisco", "2026-08-13", "2026-08-14")
            self.assertEqual(search.call_count, 2)

    def test_expired_cache_entry_is_refetched(self):
        with stub_geocode(), patch("hotel_search._mock_search",
                                   wraps=hotel_search._mock_search) as search:
            search_hotels("San Francisco", "2026-08-12", "2026-08-14")
            (key, (stamp, value)), = hotel_search._CACHE.items()
            hotel_search._CACHE[key] = (stamp - hotel_search._CACHE_TTL - 1, value)
            search_hotels("San Francisco", "2026-08-12", "2026-08-14")
            self.assertEqual(search.call_count, 2)

    def test_the_cache_is_keyed_per_backend(self):
        """Switching SEARCH_BACKEND mid-process must not serve mock fixtures as
        live results, or the reverse."""
        with stub_geocode():
            search_hotels("San Francisco", "2026-08-12", "2026-08-14")
        with patch.dict(os.environ, {"SEARCH_BACKEND": "serpapi"}), \
             patch("hotel_search._serpapi_search", return_value=[
                 {"name": "Live Hotel", "price": 210, "rating": 4.0}]) as live:
            reply = search_hotels("San Francisco", "2026-08-12", "2026-08-14")
        live.assert_called_once()
        self.assertEqual([p["name"] for p in reply["properties"]], ["Live Hotel"])


if __name__ == "__main__":
    unittest.main()
