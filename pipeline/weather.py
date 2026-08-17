"""
weather.py  -  destination weather and geocoding via Open-Meteo.

No API key and no signup: Open-Meteo is free for non-commercial use, which keeps
the offline-first promise of this project intact.

Two jobs, one upstream:
    geocode(city)          -> latitude/longitude, also used to place hotels on a map
    destination_weather()  -> a short spoken forecast for a destination

Scope matters more than capability here. The agent's guardrails refuse weather
as a general topic, and that is deliberate: a hotel line that answers "what's
the weather in Tokyo" is a general assistant wearing a hotel costume. What this
adds is *trip* weather  -  the forecast for a city the caller is booking  -  so
the tool requires a destination and the prompt only permits it in that context.

Results are cached for WEATHER_CACHE_TTL seconds. A forecast does not change
between two turns of a phone call, and a caller hearing silence is expensive.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)

_GEO_CACHE: dict[str, tuple[float, dict | None]] = {}
_WX_CACHE: dict[tuple, tuple[float, dict]] = {}
_CACHE_TTL = float(os.getenv("WEATHER_CACHE_TTL", "1800"))
_TIMEOUT = 12.0

# WMO weather codes, collapsed to phrases a voice agent can say without sounding
# like a printout. The full table is far more granular than speech needs.
_CONDITIONS = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy",
    51: "drizzly", 53: "drizzly", 55: "drizzly",
    61: "rainy", 63: "rainy", 65: "heavy rain",
    66: "freezing rain", 67: "freezing rain",
    71: "snowy", 73: "snowy", 75: "heavy snow", 77: "snowy",
    80: "rain showers", 81: "rain showers", 82: "heavy showers",
    85: "snow showers", 86: "snow showers",
    95: "thunderstorms", 96: "thunderstorms", 99: "thunderstorms",
}


def _condition(code: Any) -> str:
    try:
        return _CONDITIONS.get(int(code), "mixed")
    except (TypeError, ValueError):
        return "mixed"


def geocode(city: str) -> dict | None:
    """Resolve a city name to coordinates. Returns None when it cannot be found.

    Shared with the hotel search so a property can be placed on a map without a
    second provider or a second key.
    """
    key = " ".join((city or "").lower().split())
    if not key:
        return None
    hit = _GEO_CACHE.get(key)
    if hit and (time.time() - hit[0]) < _CACHE_TTL:
        return hit[1]

    try:
        import httpx  # lazy: nothing else in the offline path needs an HTTP client
        resp = httpx.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": city, "count": 1, "language": "en"},
                         timeout=_TIMEOUT)
        resp.raise_for_status()
        results = resp.json().get("results") or []
        found = None
        if results:
            r = results[0]
            found = {"name": r.get("name", city), "country": r.get("country_code", ""),
                     "latitude": r.get("latitude"), "longitude": r.get("longitude")}
    except Exception as exc:
        # A lookup failure must never become an invented location, and it must
        # not be cached either: caching it turns one timeout into a whole
        # WEATHER_CACHE_TTL of "I could not find that city" for a city that
        # exists. The import is inside the guard because httpx is optional  -
        # the offline mock path reaches this through hotel_search._decorate.
        logger.warning("geocode failed for %r: %s: %s", city, type(exc).__name__, exc)
        return None
    _GEO_CACHE[key] = (time.time(), found)
    return found


def destination_weather(city: str, days: int = 3) -> dict[str, Any]:
    """Short forecast for a destination. Returns {"result": <spoken text>, ...}."""
    city = (city or "").strip()
    if not city:
        return {"result": "Ask the caller which destination they want the forecast for."}

    days = max(1, min(int(days or 3), 7))
    place = geocode(city)
    if not place or place.get("latitude") is None:
        return {"result": f"I could not find a place called {city}. Ask the caller to "
                          "confirm the destination."}

    cache_key = (place["latitude"], place["longitude"], days)
    hit = _WX_CACHE.get(cache_key)
    if hit and (time.time() - hit[0]) < _CACHE_TTL:
        daily = hit[1]
    else:
        try:
            import httpx
            resp = httpx.get("https://api.open-meteo.com/v1/forecast", params={
                "latitude": place["latitude"], "longitude": place["longitude"],
                "daily": "temperature_2m_max,temperature_2m_min,"
                         "precipitation_probability_max,weather_code",
                "temperature_unit": os.getenv("WEATHER_UNITS", "fahrenheit"),
                "forecast_days": days, "timezone": "auto",
            }, timeout=_TIMEOUT)
            resp.raise_for_status()
            daily = resp.json().get("daily") or {}
        except Exception as exc:
            # Detail to the log, a speakable summary to the model: the exception
            # text can carry the request URL, and this string is read aloud.
            logger.warning("forecast failed for %r: %s: %s", city, type(exc).__name__, exc)
            return {"result": f"The forecast service is unavailable right now "
                              f"({type(exc).__name__}). Continue with the booking."}
        _WX_CACHE[cache_key] = (time.time(), daily)

    times = daily.get("time") or []
    unit = "F" if os.getenv("WEATHER_UNITS", "fahrenheit") == "fahrenheit" else "C"
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    rain = daily.get("precipitation_probability_max") or []
    codes = daily.get("weather_code") or []
    # Temperatures are indexed below, so a response missing them is a failed
    # lookup, not a forecast. Reading them anyway raised IndexError inside the
    # tool call, which the caller heard as the agent going silent.
    if not times or not highs or not lows or highs[0] is None or lows[0] is None:
        logger.warning("forecast for %r returned no usable daily temperatures", city)
        return {"result": f"No forecast was returned for {city}."}

    # One sentence, spoken-friendly. A day-by-day readout is unlistenable, so
    # lead with today and summarise the rest.
    first = (f"{_condition(codes[0] if codes else None)}, "
             f"around {round(highs[0])} degrees{'' if unit == 'F' else ' Celsius'}"
             f" and down to {round(lows[0])}")
    wettest = max(range(len(rain)), key=lambda i: rain[i] or 0) if rain else None
    tail = ""
    if wettest is not None and (rain[wettest] or 0) >= 40:
        tail = (f" There is a {round(rain[wettest])} percent chance of precipitation on "
                f"{times[wettest]}.")

    label = place["name"] + (f", {place['country']}" if place.get("country") else "")
    return {
        "result": f"The forecast for {label} on {times[0]} is {first}.{tail}",
        "location": label,
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "days": [
            {"date": times[i],
             "high": highs[i] if i < len(highs) else None,
             "low": lows[i] if i < len(lows) else None,
             "precipitation": rain[i] if i < len(rain) else None,
             "condition": _condition(codes[i] if i < len(codes) else None)}
            for i in range(len(times))
        ],
    }
