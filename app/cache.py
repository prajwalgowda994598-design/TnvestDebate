"""
app/cache.py
------------
Small thread-safe in-memory TTL cache used to avoid re-fetching market data
for the same ticker within a short window (default 5 minutes).

Set DATA_CACHE_TTL_SEC=0 to disable.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional


class DataCache:
    def __init__(self, ttl_sec: float = 300, max_entries: int = 64) -> None:
        self._ttl = ttl_sec
        self._max = max_entries
        self._data: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        if self._ttl <= 0:
            return None
        k = key.upper()
        with self._lock:
            item = self._data.get(k)
            if item is None:
                return None
            ts, value = item
            if time.monotonic() - ts >= self._ttl:
                del self._data[k]
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        if self._ttl <= 0:
            return
        k = key.upper()
        with self._lock:
            if k not in self._data and len(self._data) >= self._max:
                oldest = min(self._data, key=lambda name: self._data[name][0])
                del self._data[oldest]
            self._data[k] = (time.monotonic(), value)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
