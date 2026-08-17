"""Tiny time-to-live cache for the upstream lookups a caller waits on.

weather.py and hotel_search.py each hand-rolled the same three lines  -  store
(timestamp, value), compare `time.time() - stored[0]` against a TTL, write the
timestamp back on a miss  -  once per cache. Wrapping it keeps the expiry rule
in one place and the tools readable.

Not thread-safe by design: a torn read costs one duplicate upstream call, and
the value itself is always a complete object.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Hashable

# Pass as `default` when None is a value worth caching  -  geocoding caches
# "this city does not exist" on purpose.
MISSING = object()


class TTLCache:
    """Cache values for `ttl_seconds`, keyed by anything hashable."""

    def __init__(self, ttl_seconds: float):
        self.ttl_seconds = ttl_seconds
        self._entries: dict[Hashable, tuple[float, Any]] = {}

    def get(self, key: Hashable, default: Any = None) -> Any:
        """The cached value, or `default` when absent or expired."""
        entry = self._entries.get(key)
        if entry is None:
            return default
        if (time.time() - entry[0]) >= self.ttl_seconds:
            self._entries.pop(key, None)
            return default
        return entry[1]

    def set(self, key: Hashable, value: Any) -> Any:
        self._entries[key] = (time.time(), value)
        return value

    def get_or_call(self, key: Hashable, produce: Callable[[], Any]) -> Any:
        """Return the cached value, otherwise call `produce` and cache it.

        `produce` may raise: nothing is cached then, so a transient upstream
        failure does not become the answer for the rest of the TTL.
        """
        cached = self.get(key, MISSING)
        if cached is not MISSING:
            return cached
        return self.set(key, produce())

    def clear(self) -> None:
        self._entries.clear()
