"""
hotel_search.py  -  multi-property hotel search.

Concierge AI started as a single-property agent: check_availability read a five-room
dict for one hotel. This adds search across many properties in a city, which is
a different product  -  see SEARCH_BACKEND below for how the two coexist.

    SEARCH_BACKEND=mock     (default) deterministic fixtures, no key, no network.
                            Keeps the eval suite offline and free.
    SEARCH_BACKEND=serpapi  live Google Hotels results via serpapi.com.
                            Needs SERPAPI_API_KEY.

Voice matters here. A live search is 1-3 seconds against a caller who hears
silence, so results are cached by exact parameters for SEARCH_CACHE_TTL seconds
and trimmed to the few fields a spoken answer can actually use. Reading a list
of twenty hotels aloud is useless; three with a price and a rating is an answer.

Booking is deliberately NOT here. Reading inventory is safe; writing a
reservation against a real property needs idempotency, persistence, and
payment handling that a workshop mock must not pretend to have.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)

_CACHE: dict[tuple, tuple[float, list[dict]]] = {}
_CACHE_TTL = float(os.getenv("SEARCH_CACHE_TTL", "600"))
_MAX_RETRIES = 2
# How many properties the *spoken* reply carries. Two, not three: a caller
# cannot hold a list in their head, and every extra option is several more
# seconds of speech they have to sit through before they can answer. The screen
# shows the full set, so nothing is lost by saying less.
_SPOKEN_LIMIT = 2


def _backend() -> str:
    return os.getenv("SEARCH_BACKEND", "mock").lower()


# --- deterministic fixtures -------------------------------------------------
# Enough variation to exercise sorting, filtering, and "no results", without a
# network. Prices are per night in USD.

_MOCK_PROPERTIES = {
    "san francisco": [
        {"name": "Harborview Union Square", "price": 219, "rating": 4.5, "stars": 4,
         "area": "Union Square"},
        {"name": "The Presidio Garden Inn", "price": 178, "rating": 4.2, "stars": 3,
         "area": "Marina"},
        {"name": "Market Street Suites", "price": 149, "rating": 3.9, "stars": 3,
         "area": "SoMa"},
        {"name": "Nob Hill Grand", "price": 342, "rating": 4.7, "stars": 5,
         "area": "Nob Hill"},
    ],
    "new york": [
        {"name": "Bryant Park Court", "price": 289, "rating": 4.4, "stars": 4,
         "area": "Midtown"},
        {"name": "The Bowery Rooms", "price": 199, "rating": 4.1, "stars": 3,
         "area": "Lower East Side"},
        {"name": "Central Park North Hotel", "price": 165, "rating": 3.8, "stars": 3,
         "area": "Harlem"},
        {"name": "Hudson Yards Tower", "price": 415, "rating": 4.8, "stars": 5,
         "area": "Hudson Yards"},
    ],
    "chicago": [
        {"name": "Loop Riverside Hotel", "price": 172, "rating": 4.3, "stars": 4,
         "area": "The Loop"},
        {"name": "Wicker Park Lodge", "price": 131, "rating": 4.0, "stars": 3,
         "area": "Wicker Park"},
        {"name": "Magnificent Mile Plaza", "price": 258, "rating": 4.6, "stars": 5,
         "area": "Near North Side"},
    ],
}


# Any city the curated fixtures do not cover gets a generated set instead of an
# empty one. A demo that answers "no hotels in Austin" looks broken, when the
# real limit is that mock has no Austin. Names and prices are derived from a
# hash of the city, so results are stable across calls, cache lookups, and runs.
_GENERATED_TEMPLATES = (
    ("{city} Grand Hotel", 4, 4.4),
    ("The {city} Courtyard", 3, 4.1),
    ("{city} Riverside Inn", 3, 3.9),
    ("Hotel {city} Central", 4, 4.5),
    ("{city} Park Suites", 5, 4.7),
)


def _generated_search(city: str) -> list[dict]:
    import hashlib
    seed = int(hashlib.sha256(city.lower().encode("utf-8")).hexdigest()[:8], 16)
    name = city.strip().title()
    out = []
    for i, (template, stars, rating) in enumerate(_GENERATED_TEMPLATES):
        spread = (seed >> (i * 3)) % 90          # deterministic per city + slot
        out.append({
            "name": template.format(city=name),
            "price": 119 + spread + stars * 22,
            "rating": round(rating - ((seed >> (i * 5)) % 4) * 0.1, 1),
            "stars": stars,
            "area": "City Centre" if i % 2 == 0 else "Old Town",
        })
    return out


def _photo_for(name: str) -> str:
    """A stable placeholder photo per property.

    Mock inventory has no real photographs. Seeding by name keeps the same
    property showing the same picture across turns, so the UI does not reshuffle
    while a caller is choosing. Live results carry real images instead.
    """
    import hashlib
    seed = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    return f"https://picsum.photos/seed/{seed}/480/300"


def _decorate(properties: list[dict], city: str) -> list[dict]:
    """Attach a photo and map coordinates so the caller UI can render a card.

    Coordinates come from the same Open-Meteo geocoder the weather tool uses  -
    one upstream, no extra key. Properties are nudged apart slightly so several
    pins in one city do not stack into a single dot.
    """
    from weather import geocode
    place = geocode(city)
    for i, p in enumerate(properties):
        p.setdefault("photo", _photo_for(p["name"]))
        if place and place.get("latitude") is not None and "latitude" not in p:
            p["latitude"] = round(place["latitude"] + (i - 2) * 0.008, 6)
            p["longitude"] = round(place["longitude"] + (i - 2) * 0.011, 6)
    return properties


def _mock_search(city: str) -> list[dict]:
    key = " ".join((city or "").lower().split())
    for known, rooms in _MOCK_PROPERTIES.items():
        if known in key or key in known:
            return _decorate([dict(r) for r in rooms], key)
    # Curated cities keep their exact names and prices  -  evals and the
    # benchmark assert on them. Everything else is generated.
    return _decorate(_generated_search(key), key) if key else []


# --- live backend -----------------------------------------------------------

def _serpapi_search(city: str, check_in: str, check_out: str, guests: int) -> list[dict]:
    """One GET to serpapi.com google_hotels, normalized to our shape."""
    import httpx  # lazy: the mock path needs no HTTP client

    key = os.getenv("SERPAPI_API_KEY")
    if not key:
        raise RuntimeError("Set SERPAPI_API_KEY in .env (SEARCH_BACKEND=serpapi)")

    params = {
        "engine": "google_hotels", "q": city, "check_in_date": check_in,
        "check_out_date": check_out, "adults": max(1, int(guests or 1)),
        "currency": os.getenv("SEARCH_CURRENCY", "USD"),
        "hl": "en", "api_key": key,
    }
    last: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            resp = httpx.get("https://serpapi.com/search.json", params=params, timeout=20.0)
            resp.raise_for_status()
            return _normalize_serpapi(resp.json())
        except Exception as exc:
            last = exc
            # Each attempt is logged: retries that eventually succeed are
            # otherwise invisible, and they are the signal that the upstream is
            # degrading before it starts failing outright.
            logger.warning("serpapi attempt %d/%d failed: %s: %s",
                           attempt + 1, _MAX_RETRIES + 1, type(exc).__name__, exc)
            if attempt < _MAX_RETRIES:
                time.sleep(0.6 * (attempt + 1))
    # Only the exception type reaches the message: this string is handed to the
    # model and read aloud, and the exception text can contain the query URL
    # with the API key in it. The full detail is in the log above.
    raise RuntimeError(f"hotel search failed: {type(last).__name__}") from last


def _normalize_serpapi(payload: dict) -> list[dict]:
    """SerpAPI shapes vary by property type; read defensively and drop anything
    without a usable nightly price, since a rate is the point of the answer."""
    out: list[dict] = []
    for item in (payload.get("properties") or []):
        rate = (item.get("rate_per_night") or {}).get("extracted_lowest")
        if rate is None:
            continue
        gps = item.get("gps_coordinates") or {}
        images = item.get("images") or []
        out.append({
            "name": item.get("name") or "Unnamed property",
            "price": int(rate),
            "rating": item.get("overall_rating"),
            "stars": item.get("hotel_class"),
            "area": (item.get("nearby_places") or [{}])[0].get("name"),
            # Real photo and real coordinates when the provider supplies them.
            "photo": (images[0] or {}).get("thumbnail") if images else None,
            "latitude": gps.get("latitude"),
            "longitude": gps.get("longitude"),
        })
    return out


# --- public tool ------------------------------------------------------------

def search_hotels(
    city: str,
    check_in: str,
    check_out: str,
    guests: int = 2,
    max_price: int | None = None,
    min_rating: float | None = None,
) -> dict[str, Any]:
    """Search bookable properties in a city. Returns {"result": <spoken text>,
    "properties": [...]} so the model gets prose and a UI can read structure."""
    city = (city or "").strip()
    if not city:
        return {"result": "Ask the caller which city they want to stay in."}

    cache_key = (_backend(), city.lower(), check_in, check_out, int(guests or 1))
    hit = _CACHE.get(cache_key)
    if hit and (time.time() - hit[0]) < _CACHE_TTL:
        found = hit[1]
    else:
        try:
            found = (_serpapi_search(city, check_in, check_out, guests)
                     if _backend() == "serpapi" else _mock_search(city))
        except Exception as exc:
            # A failed lookup must not become an invented hotel. Anything, not
            # just the RuntimeError raised by the live backend: an unexpected
            # error here used to escape the tool and lose the whole turn, so the
            # caller heard silence instead of an offer to transfer.
            logger.warning("hotel search failed for %r via %s: %s: %s",
                           city, _backend(), type(exc).__name__, exc)
            detail = exc if isinstance(exc, RuntimeError) else type(exc).__name__
            return {"result": f"Hotel search is unavailable right now ({detail}). "
                              "Offer to transfer the caller to a booking agent."}
        _CACHE[cache_key] = (time.time(), found)

    if not found:
        return {"result": f"No bookable properties were returned for {city} on those dates. "
                          "Ask whether they want different dates or a nearby city."}

    shortlist = [p for p in found
                 if (max_price is None or p["price"] <= max_price)
                 and (min_rating is None or (p.get("rating") or 0) >= min_rating)]
    if not shortlist:
        cheapest = min(p["price"] for p in found)
        return {"result": f"Nothing in {city} matches those filters; the lowest nightly rate "
                          f"is ${cheapest}. Ask whether they want to raise the budget.",
                "properties": []}

    shortlist.sort(key=lambda p: p["price"])
    spoken = shortlist[:_SPOKEN_LIMIT]
    # Ratings are on screen; saying them aloud doubles the length of a sentence
    # the caller is waiting to answer.
    parts = [f"{p['name']} at ${p['price']}" for p in spoken]
    more = len(shortlist) - len(spoken)
    tail = f" I have {more} more on your screen." if more > 0 else ""

    return {
        "result": f"In {city} I have {' and '.join(parts)} a night.{tail} "
                  "Which sounds good?",
        "properties": shortlist,
    }
