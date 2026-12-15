"""Non-intrusive phase timers and storage-pressure telemetry."""

from __future__ import annotations

import resource
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_SIZE_BINS = (
    ("<4KiB", 4 << 10),
    ("4-64KiB", 64 << 10),
    ("64KiB-1MiB", 1 << 20),
    ("1-16MiB", 16 << 20),
    (">=16MiB", 1 << 62),
)


class ExclusiveTimer:
    """Stack-based timer that attributes nested time to the innermost active bucket."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = defaultdict(float)
        self._stack: list[tuple[str | None, float]] = []

    def _now(self) -> float:
        return time.perf_counter()

    def _charge(self, now: float) -> None:
        if self._stack:
            key, started = self._stack[-1]
            if key is not None:
                self.totals[key] += max(0.0, now - started)

    @contextmanager
    def track(self, key: str) -> Iterator[None]:
        now = self._now()
        self._charge(now)
        self._stack.append((key, now))
        try:
            yield
        finally:
            done = self._now()
            top, started = self._stack.pop()
            if top is not None:
                self.totals[top] += max(0.0, done - started)
            if self._stack:
                parent_key, _ = self._stack[-1]
                self._stack[-1] = (parent_key, done)

    @contextmanager
    def pause(self) -> Iterator[None]:
        now = self._now()
        self._charge(now)
        self._stack.append((None, now))
        try:
            yield
        finally:
            done = self._now()
            self._stack.pop()
            if self._stack:
                parent_key, _ = self._stack[-1]
                self._stack[-1] = (parent_key, done)


def peak_rss_bytes() -> int:
    """Return max resident set size in bytes across macOS (bytes) and Linux (KiB)."""
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(val if sys.platform == "darwin" else val * 1024)


def size_histogram(records: list[Any]) -> dict[str, int]:
    out = {name: 0 for name, _ in _SIZE_BINS}
    for rec in records:
        sz = rec.size
        bucket = next(name for name, upper in _SIZE_BINS if sz < upper)
        out[bucket] += 1
    return out
