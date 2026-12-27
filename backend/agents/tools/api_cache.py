"""Simple in-memory TTL cache for expensive API results (catalog, NDVI stats)."""

import functools
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, TypeVar, cast

_log = logging.getLogger(__name__)

T = TypeVar("T")

_DEFAULT_MAX_ENTRIES = 256


class _TTLCache:
    def __init__(self, ttl_seconds: int, max_entries: int = _DEFAULT_MAX_ENTRIES) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max(1, max_entries)
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._lock = threading.Lock()

    def _make_key(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        raw = json.dumps({"a": args, "k": kwargs}, sort_keys=True, default=str)
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, key: str) -> tuple[bool, Any]:
        with self._lock:
            entry = self._store.get(key)
            if entry and time.monotonic() < entry[1]:
                self._store.move_to_end(key)
                return True, entry[0]
            self._store.pop(key, None)
            return False, None

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._store[key] = (value, time.monotonic() + self._ttl)
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)  # evict least-recently used

    def invalidate(self) -> None:
        with self._lock:
            self._store.clear()


def ttl_cached(
    ttl_seconds: int = 300,
    should_cache: Callable[[Any], bool] | None = None,
    max_entries: int = _DEFAULT_MAX_ENTRIES,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator: cache the return value of a function for ttl_seconds.

    should_cache: optional predicate on the result; when it returns False the result is
    returned but not stored (e.g. soft-fail error dicts, so a retry hits the API again).
    max_entries: LRU cap on the number of cached results.
    """
    cache = _TTLCache(ttl_seconds, max_entries)

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            key = cache._make_key(args, kwargs)
            hit, value = cache.get(key)
            if hit:
                _log.debug("Cache hit: %s", fn.__qualname__)
                return cast(T, value)
            result = fn(*args, **kwargs)
            if should_cache is None or should_cache(result):
                cache.set(key, result)
            return result

        wrapper.cache_clear = cache.invalidate  # type: ignore[attr-defined]
        return wrapper

    return decorator


def is_not_error_result(result: Any) -> bool:
    """should_cache predicate: skip dicts that carry an "error" key (soft-fail responses)."""
    return not (isinstance(result, dict) and "error" in result)
